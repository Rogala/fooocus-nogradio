# https://github.com/comfyanonymous/ComfyUI/blob/master/nodes.py 

import os
from ldm_patched.pfn import model_loading
from ldm_patched.modules import model_management
import torch
import ldm_patched.modules.utils
import ldm_patched.utils.path_utils

class UpscaleModelLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "model_name": (ldm_patched.utils.path_utils.get_filename_list("upscale_models"), ),
                             }}
    RETURN_TYPES = ("UPSCALE_MODEL",)
    FUNCTION = "load_model"

    CATEGORY = "loaders"

    def load_model(self, model_name):
        model_path = ldm_patched.utils.path_utils.get_full_path("upscale_models", model_name)
        sd = ldm_patched.modules.utils.load_torch_file(model_path, safe_load=True)
        if "module.layers.0.residual_group.blocks.0.norm1.weight" in sd:
            sd = ldm_patched.modules.utils.state_dict_prefix_replace(sd, {"module.":""})
        out = model_loading.load_state_dict(sd).eval()
        return (out, )


class ImageUpscaleWithModel:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "upscale_model": ("UPSCALE_MODEL",),
                              "image": ("IMAGE",),
                              }}
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"

    CATEGORY = "image/upscaling"

    def upscale(self, upscale_model, image):
        device = model_management.get_torch_device()
        upscale_model.to(device)
        in_img = image.movedim(-1,-3).to(device)

        tile = 512
        overlap = 32
        # Pick the tile size beforehand: on Windows the NVIDIA driver silently spills into shared system memory
        # instead of raising OOM, which makes the upscale several times slower. Measured on a GT 1030 with the 4x
        # ESRGAN model in fp32: ~1000 bytes of activations per output pixel (a 512 tile: ~4.1 GB). Small tiles
        # cost almost nothing here. An OOM is still caught below.
        if device.type != 'cpu':
            dtype_size = next(upscale_model.parameters()).element_size()
            per_input_pixel = 1000 / 4 * dtype_size * upscale_model.scale ** 2   # ~1000 B per output pixel (fp32)
            def required(size):
                return size * size * per_input_pixel * 1.2

            # The tile size slightly changes the pixels (by up to 1/255), and the VAE turns that into a visibly
            # different Inpaint result. So the size should not depend on which models the previous image left in VRAM:
            # if the biggest tile this GPU can hold does not fit now, unload them first (they are loaded again when used).
            total_memory = model_management.get_total_memory(device)
            while tile > 128 and required(tile) > total_memory:
                tile //= 2
            if required(tile) > model_management.get_free_memory(device):
                model_management.free_memory(required(tile), device)
            free_memory = model_management.get_free_memory(device)
            while tile > 128 and required(tile) > free_memory:
                tile //= 2

        oom = True
        while oom:
            try:
                steps = in_img.shape[0] * ldm_patched.modules.utils.get_tiled_scale_steps(in_img.shape[3], in_img.shape[2], tile_x=tile, tile_y=tile, overlap=overlap)
                pbar = ldm_patched.modules.utils.ProgressBar(steps)
                s = ldm_patched.modules.utils.tiled_scale(in_img, lambda a: upscale_model(a), tile_x=tile, tile_y=tile, overlap=overlap, upscale_amount=upscale_model.scale, pbar=pbar)
                oom = False
            except model_management.OOM_EXCEPTION as e:
                tile //= 2
                if tile < 128:
                    raise e

        upscale_model.cpu()
        s = torch.clamp(s.movedim(-3,-1), min=0, max=1.0)
        return (s,)

NODE_CLASS_MAPPINGS = {
    "UpscaleModelLoader": UpscaleModelLoader,
    "ImageUpscaleWithModel": ImageUpscaleWithModel
}
