import torch
import copy
import inspect

import ldm_patched.modules.utils
import ldm_patched.modules.model_management

class ModelPatcher:
    def __init__(self, model, load_device, offload_device, size=0, current_device=None, weight_inplace_update=False):
        self.size = size
        self.model = model
        self.patches = {}
        self.backup = {}
        self.object_patches = {}
        self.object_patches_backup = {}
        self.model_options = {"transformer_options":{}}
        self.model_size()
        self.load_device = load_device
        self.offload_device = offload_device
        if current_device is None:
            self.current_device = self.offload_device
        else:
            self.current_device = current_device

        self.weight_inplace_update = weight_inplace_update

    def model_size(self):
        if self.size > 0:
            return self.size
        model_sd = self.model.state_dict()
        self.size = ldm_patched.modules.model_management.module_size(self.model)
        self.model_keys = set(model_sd.keys())
        return self.size

    def clone(self):
        n = ModelPatcher(self.model, self.load_device, self.offload_device, self.size, self.current_device, weight_inplace_update=self.weight_inplace_update)
        n.patches = {}
        for k in self.patches:
            n.patches[k] = self.patches[k][:]

        n.object_patches = self.object_patches.copy()
        n.model_options = copy.deepcopy(self.model_options)
        n.model_keys = self.model_keys
        return n

    def is_clone(self, other):
        if hasattr(other, 'model') and self.model is other.model:
            return True
        return False

    def memory_required(self, input_shape):
        return self.model.memory_required(input_shape=input_shape)

    def set_model_sampler_cfg_function(self, sampler_cfg_function, disable_cfg1_optimization=False):
        if len(inspect.signature(sampler_cfg_function).parameters) == 3:
            self.model_options["sampler_cfg_function"] = lambda args: sampler_cfg_function(args["cond"], args["uncond"], args["cond_scale"]) #Old way
        else:
            self.model_options["sampler_cfg_function"] = sampler_cfg_function
        if disable_cfg1_optimization:
            self.model_options["disable_cfg1_optimization"] = True

    def set_model_sampler_post_cfg_function(self, post_cfg_function, disable_cfg1_optimization=False):
        self.model_options["sampler_post_cfg_function"] = self.model_options.get("sampler_post_cfg_function", []) + [post_cfg_function]
        if disable_cfg1_optimization:
            self.model_options["disable_cfg1_optimization"] = True

    def set_model_unet_function_wrapper(self, unet_wrapper_function):
        self.model_options["model_function_wrapper"] = unet_wrapper_function

    def set_model_patch(self, patch, name):
        to = self.model_options["transformer_options"]
        if "patches" not in to:
            to["patches"] = {}
        to["patches"][name] = to["patches"].get(name, []) + [patch]

    def set_model_patch_replace(self, patch, name, block_name, number, transformer_index=None):
        to = self.model_options["transformer_options"]
        if "patches_replace" not in to:
            to["patches_replace"] = {}
        if name not in to["patches_replace"]:
            to["patches_replace"][name] = {}
        if transformer_index is not None:
            block = (block_name, number, transformer_index)
        else:
            block = (block_name, number)
        to["patches_replace"][name][block] = patch

    def set_model_attn1_patch(self, patch):
        self.set_model_patch(patch, "attn1_patch")

    def set_model_attn2_patch(self, patch):
        self.set_model_patch(patch, "attn2_patch")

    def set_model_attn1_replace(self, patch, block_name, number, transformer_index=None):
        self.set_model_patch_replace(patch, "attn1", block_name, number, transformer_index)

    def set_model_attn2_replace(self, patch, block_name, number, transformer_index=None):
        self.set_model_patch_replace(patch, "attn2", block_name, number, transformer_index)

    def set_model_attn1_output_patch(self, patch):
        self.set_model_patch(patch, "attn1_output_patch")

    def set_model_attn2_output_patch(self, patch):
        self.set_model_patch(patch, "attn2_output_patch")

    def set_model_input_block_patch(self, patch):
        self.set_model_patch(patch, "input_block_patch")

    def set_model_input_block_patch_after_skip(self, patch):
        self.set_model_patch(patch, "input_block_patch_after_skip")

    def set_model_output_block_patch(self, patch):
        self.set_model_patch(patch, "output_block_patch")

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj

    def model_patches_to(self, device):
        to = self.model_options["transformer_options"]
        if "patches" in to:
            patches = to["patches"]
            for name in patches:
                patch_list = patches[name]
                for i in range(len(patch_list)):
                    if hasattr(patch_list[i], "to"):
                        patch_list[i] = patch_list[i].to(device)
        if "patches_replace" in to:
            patches = to["patches_replace"]
            for name in patches:
                patch_list = patches[name]
                for k in patch_list:
                    if hasattr(patch_list[k], "to"):
                        patch_list[k] = patch_list[k].to(device)
        if "model_function_wrapper" in self.model_options:
            wrap_func = self.model_options["model_function_wrapper"]
            if hasattr(wrap_func, "to"):
                self.model_options["model_function_wrapper"] = wrap_func.to(device)

    def model_dtype(self):
        if hasattr(self.model, "get_dtype"):
            return self.model.get_dtype()

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        p = set()
        for k in patches:
            if k in self.model_keys:
                p.add(k)
                current_patches = self.patches.get(k, [])
                current_patches.append((strength_patch, patches[k], strength_model))
                self.patches[k] = current_patches

        return list(p)

    def get_key_patches(self, filter_prefix=None):
        ldm_patched.modules.model_management.unload_model_clones(self)
        model_sd = self.model_state_dict()
        p = {}
        for k in model_sd:
            if filter_prefix is not None:
                if not k.startswith(filter_prefix):
                    continue
            if k in self.patches:
                p[k] = [model_sd[k]] + self.patches[k]
            else:
                p[k] = (model_sd[k],)
        return p

    def model_state_dict(self, filter_prefix=None):
        sd = self.model.state_dict()
        keys = list(sd.keys())
        if filter_prefix is not None:
            for k in keys:
                if not k.startswith(filter_prefix):
                    sd.pop(k)
        return sd

    def patch_model(self, device_to=None, patch_weights=True, disk_backup=False):
        """disk_backup=True (CPU, little free RAM): weights that can be read back from the checkpoint file are patched
        in place, without a backup copy in RAM; unpatch_model() reads the originals back from the file."""
        for k in self.object_patches:
            old = getattr(self.model, k)
            if k not in self.object_patches_backup:
                self.object_patches_backup[k] = old
            setattr(self.model, k, self.object_patches[k])

        if patch_weights:
            model_sd = self.model_state_dict()
            sources = (getattr(self.model, 'weight_sources', None) or {}) if disk_backup else {}
            for key in self.patches:
                if key not in model_sd:
                    print("could not patch. key doesn't exist in model:", key)
                    continue

                if isinstance(self.backup.get(key), ldm_patched.modules.utils.FileSource):
                    continue   # baked in place already, with the same patches (adopt_baked_weights)

                weight = model_sd[key]

                source = sources.get(key)
                if (source is not None and key not in self.backup and weight.device.type == 'cpu'
                        and (device_to is None or torch.device(device_to).type == 'cpu')
                        and tuple(source.shape) == tuple(weight.shape)):
                    out_weight = self.calculate_weight(self.patches[key], weight.to(torch.float32, copy=True), key)
                    with torch.no_grad():
                        ldm_patched.modules.utils.get_attr(self.model, key).data.copy_(out_weight)
                    self.backup[key] = source
                    del out_weight
                    continue

                inplace_update = self.weight_inplace_update

                if key not in self.backup:
                    self.backup[key] = weight.to(device=self.offload_device, copy=inplace_update)

                if device_to is not None:
                    temp_weight = ldm_patched.modules.model_management.cast_to_device(weight, device_to, torch.float32, copy=True)
                else:
                    temp_weight = weight.to(torch.float32, copy=True)
                out_weight = self.calculate_weight(self.patches[key], temp_weight, key).to(weight.dtype)
                if inplace_update:
                    ldm_patched.modules.utils.copy_to_param(self.model, key, out_weight)
                else:
                    ldm_patched.modules.utils.set_attr(self.model, key, out_weight)
                del temp_weight

            if device_to is not None:
                self.model.to(device_to)
                self.current_device = device_to

        return self.model

    def _offloaded_module(self, key):
        """The layer of a weight key if it is a cast-weights layer whose weight is in RAM (low-VRAM mode), else None."""
        module_path, _, name = key.rpartition('.')
        if name != 'weight':
            return None
        try:
            module = self.model.get_submodule(module_path)
        except Exception:
            return None
        # every layer with ldm_patched_cast_weights is switched to cast mode in low-VRAM mode (model_management)
        if (hasattr(module, 'ldm_patched_cast_weights')
                and isinstance(getattr(module, 'weight', None), torch.Tensor) and module.weight.device.type == 'cpu'):
            return module
        return None

    def _patch_signature(self, key):
        # the patch tuples are kept alive by self.patches, so their ids are stable while this patcher exists
        return tuple((float(p[0]), id(p[1]), float(p[2])) for p in self.patches[key])

    def offloaded_bake_bytes(self):
        """RAM that baking the LoRAs of the layers in RAM would need now (cached baked weights are not counted)."""
        from ldm_patched.modules import async_offload
        cache = self.__dict__.get('_baked_cache', {})
        total = 0
        for key in self.patches:
            module = self._offloaded_module(key)
            if module is None or async_offload.lora_spec(self.patches[key]) is None:
                continue
            hit = cache.get(key)
            if hit is None or hit[0] != self._patch_signature(key):
                total += module.weight.nelement() * module.weight.element_size()
        return total

    def patch_weights_offloaded(self, lazy):
        """Weight patches in low-VRAM mode with async offload (see async_offload.py).

        lazy=True: plain LoRA patches of the layers in RAM are not baked but applied on the GPU while the layer runs
        (no second copy of the model in RAM; a bit more work for the GPU).
        lazy=False: they are baked into a copy of the weight that is kept in this patcher, so the next load with the
        same LoRAs needs no recomputation (more RAM, faster sampling).
        Layers on the GPU and other patch types are patched as usual.
        Returns (keys baked into kept copies, keys baked only for this load whose weights are in RAM)."""
        from ldm_patched.modules import async_offload
        model_sd = self.model_state_dict()
        self.lazy_lora_modules = []
        cache = self.__dict__.setdefault('_baked_cache', {})
        cached_keys, temporary_keys = [], []
        for key in self.patches:
            if key not in model_sd:
                print("could not patch. key doesn't exist in model:", key)
                continue
            weight = model_sd[key]
            module = self._offloaded_module(key)
            spec = async_offload.lora_spec(self.patches[key]) if module is not None else None
            if spec is not None and lazy:
                async_offload.attach_lora(module, spec)
                self.lazy_lora_modules.append(module)
                continue
            if key not in self.backup:
                self.backup[key] = weight.to(device=self.offload_device, copy=self.weight_inplace_update)
            out_weight = None
            if spec is not None:
                hit = cache.get(key)
                if hit is not None and hit[0] == self._patch_signature(key):
                    out_weight = hit[1]
            if out_weight is None:
                temp_weight = weight.to(torch.float32, copy=True)
                out_weight = self.calculate_weight(self.patches[key], temp_weight, key).to(weight.dtype)
                del temp_weight
                if spec is not None:
                    cache[key] = (self._patch_signature(key), out_weight)
            if self.weight_inplace_update:
                ldm_patched.modules.utils.copy_to_param(self.model, key, out_weight)
            else:
                ldm_patched.modules.utils.set_attr(self.model, key, out_weight)
            if spec is not None:
                cached_keys.append(key)
            elif weight.device.type == 'cpu':
                temporary_keys.append(key)
        return cached_keys, temporary_keys

    def refresh_baked_cache(self, keys):
        """After pinning: keep the pinned tensors (the weights now point into the pinned buffer) in the cache."""
        cache = self.__dict__.get('_baked_cache', {})
        for key in keys:
            if key in cache:
                cache[key] = (cache[key][0], ldm_patched.modules.utils.get_attr(self.model, key).data)

    def calculate_weight(self, patches, weight, key):
        for p in patches:
            alpha = p[0]
            v = p[1]
            strength_model = p[2]

            if strength_model != 1.0:
                weight *= strength_model

            if isinstance(v, list):
                v = (self.calculate_weight(v[1:], v[0].clone(), key), )

            if len(v) == 1:
                patch_type = "diff"
            elif len(v) == 2:
                patch_type = v[0]
                v = v[1]

            if patch_type == "diff":
                w1 = v[0]
                if alpha != 0.0:
                    if w1.shape != weight.shape:
                        print("WARNING SHAPE MISMATCH {} WEIGHT NOT MERGED {} != {}".format(key, w1.shape, weight.shape))
                    else:
                        weight += alpha * ldm_patched.modules.model_management.cast_to_device(w1, weight.device, weight.dtype)
            elif patch_type == "lora": #lora/locon
                mat1 = ldm_patched.modules.model_management.cast_to_device(v[0], weight.device, torch.float32)
                mat2 = ldm_patched.modules.model_management.cast_to_device(v[1], weight.device, torch.float32)
                if v[2] is not None:
                    alpha *= v[2] / mat2.shape[0]
                if v[3] is not None:
                    #locon mid weights, hopefully the math is fine because I didn't properly test it
                    mat3 = ldm_patched.modules.model_management.cast_to_device(v[3], weight.device, torch.float32)
                    final_shape = [mat2.shape[1], mat2.shape[0], mat3.shape[2], mat3.shape[3]]
                    mat2 = torch.mm(mat2.transpose(0, 1).flatten(start_dim=1), mat3.transpose(0, 1).flatten(start_dim=1)).reshape(final_shape).transpose(0, 1)
                try:
                    weight += (alpha * torch.mm(mat1.flatten(start_dim=1), mat2.flatten(start_dim=1))).reshape(weight.shape).type(weight.dtype)
                except Exception as e:
                    print("ERROR", key, e)
            elif patch_type == "lokr":
                w1 = v[0]
                w2 = v[1]
                w1_a = v[3]
                w1_b = v[4]
                w2_a = v[5]
                w2_b = v[6]
                t2 = v[7]
                dim = None

                if w1 is None:
                    dim = w1_b.shape[0]
                    w1 = torch.mm(ldm_patched.modules.model_management.cast_to_device(w1_a, weight.device, torch.float32),
                                  ldm_patched.modules.model_management.cast_to_device(w1_b, weight.device, torch.float32))
                else:
                    w1 = ldm_patched.modules.model_management.cast_to_device(w1, weight.device, torch.float32)

                if w2 is None:
                    dim = w2_b.shape[0]
                    if t2 is None:
                        w2 = torch.mm(ldm_patched.modules.model_management.cast_to_device(w2_a, weight.device, torch.float32),
                                      ldm_patched.modules.model_management.cast_to_device(w2_b, weight.device, torch.float32))
                    else:
                        w2 = torch.einsum('i j k l, j r, i p -> p r k l',
                                          ldm_patched.modules.model_management.cast_to_device(t2, weight.device, torch.float32),
                                          ldm_patched.modules.model_management.cast_to_device(w2_b, weight.device, torch.float32),
                                          ldm_patched.modules.model_management.cast_to_device(w2_a, weight.device, torch.float32))
                else:
                    w2 = ldm_patched.modules.model_management.cast_to_device(w2, weight.device, torch.float32)

                if len(w2.shape) == 4:
                    w1 = w1.unsqueeze(2).unsqueeze(2)
                if v[2] is not None and dim is not None:
                    alpha *= v[2] / dim

                try:
                    weight += alpha * torch.kron(w1, w2).reshape(weight.shape).type(weight.dtype)
                except Exception as e:
                    print("ERROR", key, e)
            elif patch_type == "loha":
                w1a = v[0]
                w1b = v[1]
                if v[2] is not None:
                    alpha *= v[2] / w1b.shape[0]
                w2a = v[3]
                w2b = v[4]
                if v[5] is not None: #cp decomposition
                    t1 = v[5]
                    t2 = v[6]
                    m1 = torch.einsum('i j k l, j r, i p -> p r k l',
                                      ldm_patched.modules.model_management.cast_to_device(t1, weight.device, torch.float32),
                                      ldm_patched.modules.model_management.cast_to_device(w1b, weight.device, torch.float32),
                                      ldm_patched.modules.model_management.cast_to_device(w1a, weight.device, torch.float32))

                    m2 = torch.einsum('i j k l, j r, i p -> p r k l',
                                      ldm_patched.modules.model_management.cast_to_device(t2, weight.device, torch.float32),
                                      ldm_patched.modules.model_management.cast_to_device(w2b, weight.device, torch.float32),
                                      ldm_patched.modules.model_management.cast_to_device(w2a, weight.device, torch.float32))
                else:
                    m1 = torch.mm(ldm_patched.modules.model_management.cast_to_device(w1a, weight.device, torch.float32),
                                  ldm_patched.modules.model_management.cast_to_device(w1b, weight.device, torch.float32))
                    m2 = torch.mm(ldm_patched.modules.model_management.cast_to_device(w2a, weight.device, torch.float32),
                                  ldm_patched.modules.model_management.cast_to_device(w2b, weight.device, torch.float32))

                try:
                    weight += (alpha * m1 * m2).reshape(weight.shape).type(weight.dtype)
                except Exception as e:
                    print("ERROR", key, e)
            elif patch_type == "glora":
                if v[4] is not None:
                    alpha *= v[4] / v[0].shape[0]

                a1 = ldm_patched.modules.model_management.cast_to_device(v[0].flatten(start_dim=1), weight.device, torch.float32)
                a2 = ldm_patched.modules.model_management.cast_to_device(v[1].flatten(start_dim=1), weight.device, torch.float32)
                b1 = ldm_patched.modules.model_management.cast_to_device(v[2].flatten(start_dim=1), weight.device, torch.float32)
                b2 = ldm_patched.modules.model_management.cast_to_device(v[3].flatten(start_dim=1), weight.device, torch.float32)

                weight += ((torch.mm(b2, b1) + torch.mm(torch.mm(weight.flatten(start_dim=1), a2), a1)) * alpha).reshape(weight.shape).type(weight.dtype)
            else:
                print("patch type not recognized", patch_type, key)

        return weight

    def unpatch_model(self, device_to=None):
        if getattr(self, 'lazy_lora_modules', None):
            from ldm_patched.modules import async_offload
            for m in self.lazy_lora_modules:
                async_offload.detach_lora(m)
            self.lazy_lora_modules = []

        FileSource = ldm_patched.modules.utils.FileSource
        from_file = [(k, b) for k, b in self.backup.items() if isinstance(b, FileSource)]
        error = None
        if from_file and not getattr(self.model, 'weights_damaged', False):
            # patched in place (patch_model(disk_backup=True)): read the originals back from the checkpoint
            try:
                with torch.no_grad():
                    for k, original in ldm_patched.modules.utils.read_file_sources(from_file):
                        ldm_patched.modules.utils.get_attr(self.model, k).data.copy_(original)
            except Exception as e:
                # some weights keep the LoRA: the model must never be used again (shared by all its clones);
                # modules/default_pipeline.py loads it again from disk
                self.model.weights_damaged = True
                error = e

        for k, backup in self.backup.items():
            if isinstance(backup, FileSource):
                continue
            if self.weight_inplace_update:
                ldm_patched.modules.utils.copy_to_param(self.model, k, backup)
            else:
                ldm_patched.modules.utils.set_attr(self.model, k, backup)

        self.backup = {}

        if device_to is not None:
            self.model.to(device_to)
            self.current_device = device_to

        keys = list(self.object_patches_backup.keys())
        for k in keys:
            setattr(self.model, k, self.object_patches_backup[k])

        self.object_patches_backup = {}

        if error is not None:
            raise error

    def adopt_baked_weights(self, other):
        """Before `other` (a loaded clone of the same model) is unloaded: take over the weights it baked in place
        (patch_model(disk_backup=True)) whose patches are the same here, so they are neither read back from the
        checkpoint nor baked again. Fooocus makes a new clone of the UNet for every task in several modes (Extreme
        Speed, Lightning, inpaint, ...), usually with the same LoRAs. Returns the number of weights taken over."""
        if other is self or other.model is not self.model:
            return 0
        FileSource = ldm_patched.modules.utils.FileSource
        taken = 0
        for key, backup in list(other.backup.items()):
            if (isinstance(backup, FileSource) and key not in self.backup
                    and _same_patches(self.patches.get(key), other.patches.get(key))):
                self.backup[key] = other.backup.pop(key)
                taken += 1
        return taken


def _same_patches(a, b):
    """Same patch list: the same patch tensors (by identity) with the same strengths, in the same order."""
    if not a or not b or len(a) != len(b):
        return False
    return all(p[1] is q[1] and float(p[0]) == float(q[0]) and float(p[2]) == float(q[2]) for p, q in zip(a, b))
