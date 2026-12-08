from typing import Tuple, List

import ldm_patched.modules.model_management as model_management
from ldm_patched.modules.model_patcher import ModelPatcher
from modules.config import path_inpaint
from modules.model_loader import load_file_from_url

import numpy as np
import supervision as sv
import torch
import warnings

# groundingdino-py is unmaintained and still imports the old timm.models.layers path
with warnings.catch_warnings():
    warnings.filterwarnings('ignore', message='Importing from timm.models.layers is deprecated', category=FutureWarning)
    from groundingdino.util.inference import Model
    from groundingdino.util.inference import load_model, preprocess_caption, get_phrases_from_posmap


def _patch_bert_warper_for_transformers_v5():
    """groundingdino-py wraps BertModel using helpers that transformers 5 removed
    (get_extended_attention_mask, invert_attention_mask, get_head_mask) and calls the
    embeddings / encoder with arguments that no longer exist. Replace the wrapper with an
    equivalent that only uses the parts GroundingDINO needs (text features, no cache)."""
    import transformers
    if int(transformers.__version__.split('.')[0]) < 5:
        return
    from groundingdino.models.GroundingDINO import bertwarper
    from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions

    def __init__(self, bert_model):
        torch.nn.Module.__init__(self)
        self.config = bert_model.config
        self.embeddings = bert_model.embeddings
        self.encoder = bert_model.encoder
        self.pooler = bert_model.pooler

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                head_mask=None, inputs_embeds=None, encoder_hidden_states=None, encoder_attention_mask=None,
                past_key_values=None, use_cache=None, output_attentions=None, output_hidden_states=None,
                return_dict=None):
        if input_ids is not None:
            batch_size, seq_length = input_ids.shape
            device = input_ids.device
        else:
            batch_size, seq_length = inputs_embeds.shape[:2]
            device = inputs_embeds.device
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_length), device=device)
        if token_type_ids is None:
            token_type_ids = torch.zeros((batch_size, seq_length), dtype=torch.long, device=device)

        embedding_output = self.embeddings(input_ids=input_ids, position_ids=position_ids,
                                           token_type_ids=token_type_ids, inputs_embeds=inputs_embeds)
        # GroundingDINO passes a 3D [batch, query, key] mask (text self-attention per phrase) or a 2D padding mask;
        # make it an additive 4D mask [batch, 1, query, key] as the attention layers expect.
        mask = attention_mask[:, None, :, :] if attention_mask.dim() == 3 else attention_mask[:, None, None, :]
        dtype = embedding_output.dtype
        mask = (1.0 - mask.to(dtype)) * torch.finfo(dtype).min

        encoder_outputs = self.encoder(embedding_output, attention_mask=mask)
        sequence_output = encoder_outputs[0]
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None
        return BaseModelOutputWithPoolingAndCrossAttentions(last_hidden_state=sequence_output,
                                                            pooler_output=pooled_output)

    bertwarper.BertModelWarper.__init__ = __init__
    bertwarper.BertModelWarper.forward = forward


_patch_bert_warper_for_transformers_v5()


class GroundingDinoModel(Model):
    def __init__(self):
        self.config_file = 'extras/GroundingDINO/config/GroundingDINO_SwinT_OGC.py'
        self.model = None
        self.load_device = torch.device('cpu')
        self.offload_device = torch.device('cpu')

    def predict_with_caption(self, *args, **kwargs):
        # groundingdino-py still uses torch.cuda.amp.autocast(enabled=False) internally (deprecated, harmless)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=r'.*torch\.cuda\.amp\.autocast.*', category=FutureWarning)
            return self._predict_with_caption(*args, **kwargs)

    @torch.no_grad()
    @torch.inference_mode()
    def _predict_with_caption(
            self,
            image: np.ndarray,
            caption: str,
            box_threshold: float = 0.35,
            text_threshold: float = 0.25
    ) -> Tuple[sv.Detections, torch.Tensor, torch.Tensor, List[str]]:
        if self.model is None:
            filename = load_file_from_url(
                url="https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth",
                file_name='groundingdino_swint_ogc.pth',
                model_dir=path_inpaint)
            model = load_model(model_config_path=self.config_file, model_checkpoint_path=filename)

            self.load_device = model_management.text_encoder_device()
            self.offload_device = model_management.text_encoder_offload_device()

            model.to(self.offload_device)

            self.model = ModelPatcher(model, load_device=self.load_device, offload_device=self.offload_device)

        model_management.load_model_gpu(self.model)

        processed_image = GroundingDinoModel.preprocess_image(image_bgr=image).to(self.load_device)
        boxes, logits, phrases = predict(
            model=self.model,
            image=processed_image,
            caption=caption,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=self.load_device)
        source_h, source_w, _ = image.shape
        detections = GroundingDinoModel.post_process_result(
            source_h=source_h,
            source_w=source_w,
            boxes=boxes,
            logits=logits)
        return detections, boxes, logits, phrases


def predict(
        model,
        image: torch.Tensor,
        caption: str,
        box_threshold: float,
        text_threshold: float,
        device: str = "cuda"
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    caption = preprocess_caption(caption=caption)

    # override to use model wrapped by patcher
    model = model.model.to(device)
    image = image.to(device)

    with torch.no_grad():
        outputs = model(image[None], captions=[caption])

    prediction_logits = outputs["pred_logits"].cpu().sigmoid()[0]  # prediction_logits.shape = (nq, 256)
    prediction_boxes = outputs["pred_boxes"].cpu()[0]  # prediction_boxes.shape = (nq, 4)

    mask = prediction_logits.max(dim=1)[0] > box_threshold
    logits = prediction_logits[mask]  # logits.shape = (n, 256)
    boxes = prediction_boxes[mask]  # boxes.shape = (n, 4)

    tokenizer = model.tokenizer
    tokenized = tokenizer(caption)

    phrases = [
        get_phrases_from_posmap(logit > text_threshold, tokenized, tokenizer).replace('.', '')
        for logit
        in logits
    ]

    return boxes, logits.max(dim=1)[0], phrases


default_groundingdino = GroundingDinoModel().predict_with_caption
