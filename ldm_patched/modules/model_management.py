import psutil
from enum import Enum
from ldm_patched.modules.args_parser import args
import ldm_patched.modules.utils
import torch
import sys

def _cgroup_memory():
    """(limit, used) bytes of the cgroup this process runs in when it has a memory limit (e.g. a Docker container
    started with --memory), else None. psutil reports the RAM of the whole machine, which the container may not use."""
    for limit_file, usage_file, stat_file, inactive_key in (
            ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory.stat', 'inactive_file'),
            ('/sys/fs/cgroup/memory/memory.limit_in_bytes', '/sys/fs/cgroup/memory/memory.usage_in_bytes',
             '/sys/fs/cgroup/memory/memory.stat', 'total_inactive_file')):
        try:
            with open(limit_file) as f:
                raw = f.read().strip()
            if raw == 'max':
                return None
            limit = int(raw)
            if limit >= 1 << 60:  # cgroup v1 without a limit
                return None
            with open(usage_file) as f:
                used = int(f.read())
        except (OSError, ValueError):
            continue
        try:  # page cache that can be dropped is not really used
            with open(stat_file) as f:
                for line in f:
                    key, value = line.split()
                    if key == inactive_key:
                        used -= int(value)
                        break
        except (OSError, ValueError):
            pass
        return limit, max(0, used)
    return None


def ram_total():
    """Total RAM this process may use, in bytes (the container limit if there is one)."""
    total = psutil.virtual_memory().total
    cgroup = _cgroup_memory()
    return min(total, cgroup[0]) if cgroup else total


def ram_available():
    """Free RAM this process may still use, in bytes (also within the container limit if there is one)."""
    available = psutil.virtual_memory().available
    cgroup = _cgroup_memory()
    return min(available, cgroup[0] - cgroup[1]) if cgroup else available


class VRAMState(Enum):
    DISABLED = 0    #No vram present: no need to move models to vram
    NO_VRAM = 1     #Very low vram: enable all the options to save vram
    LOW_VRAM = 2
    NORMAL_VRAM = 3
    HIGH_VRAM = 4
    SHARED = 5      #No dedicated vram: memory shared between CPU and GPU but models still need to be moved between both.

class CPUState(Enum):
    GPU = 0
    CPU = 1
    MPS = 2

# Determine VRAM State
vram_state = VRAMState.NORMAL_VRAM
set_vram_to = VRAMState.NORMAL_VRAM
cpu_state = CPUState.GPU

total_vram = 0

lowvram_available = True
xpu_available = False

if args.pytorch_deterministic:
    print("Using deterministic algorithms for pytorch")
    torch.use_deterministic_algorithms(True, warn_only=True)

directml_enabled = False
if args.directml is not None:
    try:
        import torch_directml
    except ImportError as e:
        raise RuntimeError('--directml needs the torch-directml package, which only supports older PyTorch / Python '
                           'versions. On new PyTorch use a CUDA (NVIDIA), ROCm (AMD) or XPU (Intel) build instead.') from e
    directml_enabled = True
    device_index = args.directml
    if device_index < 0:
        directml_device = torch_directml.device()
    else:
        directml_device = torch_directml.device(device_index)
    print("Using directml with device:", torch_directml.device_name(device_index))
    # torch_directml.disable_tiled_resources(True)
    lowvram_available = False #TODO: need to find a way to get free memory in directml before this can be enabled by default.

ipex_available = False
try:
    # PyTorch >= 2.5 supports Intel GPUs natively (torch.xpu); IPEX is only an optional extra
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        xpu_available = True
        try:
            import intel_extension_for_pytorch as ipex  # noqa: F401
            ipex_available = True
        except ImportError:
            pass
except Exception:
    pass

try:
    if torch.backends.mps.is_available():
        cpu_state = CPUState.MPS
        import torch.mps
except:
    pass

if not args.always_cpu and cpu_state == CPUState.GPU and not directml_enabled and not xpu_available \
        and not torch.cuda.is_available():
    print("No CUDA / XPU / DirectML device found - falling back to CPU (same as --always-cpu).")
    args.always_cpu = -1

if args.always_cpu:
    if args.always_cpu > 0:
        torch.set_num_threads(args.always_cpu)
    print(f"Running on {torch.get_num_threads()} CPU threads")
    cpu_state = CPUState.CPU

def is_intel_xpu():
    global cpu_state
    global xpu_available
    if cpu_state == CPUState.GPU:
        if xpu_available:
            return True
    return False

def get_torch_device():
    global directml_enabled
    global cpu_state
    if directml_enabled:
        global directml_device
        return directml_device
    if cpu_state == CPUState.MPS:
        return torch.device("mps")
    if cpu_state == CPUState.CPU:
        return torch.device("cpu")
    else:
        if is_intel_xpu():
            return torch.device("xpu")
        else:
            return torch.device(torch.cuda.current_device())

def get_total_memory(dev=None, torch_total_too=False):
    global directml_enabled
    if dev is None:
        dev = get_torch_device()

    if hasattr(dev, 'type') and (dev.type == 'cpu' or dev.type == 'mps'):
        mem_total = ram_total()
        mem_total_torch = mem_total
    else:
        if directml_enabled:
            mem_total = 1024 * 1024 * 1024 #TODO
            mem_total_torch = mem_total
        elif is_intel_xpu():
            stats = torch.xpu.memory_stats(dev)
            mem_reserved = stats['reserved_bytes.all.current']
            mem_total = torch.xpu.get_device_properties(dev).total_memory
            mem_total_torch = mem_reserved
        else:
            stats = torch.cuda.memory_stats(dev)
            mem_reserved = stats['reserved_bytes.all.current']
            _, mem_total_cuda = torch.cuda.mem_get_info(dev)
            mem_total_torch = mem_reserved
            mem_total = mem_total_cuda

    if torch_total_too:
        return (mem_total, mem_total_torch)
    else:
        return mem_total

total_vram = get_total_memory(get_torch_device()) / (1024 * 1024)
total_ram = ram_total() / (1024 * 1024)
print("Total VRAM {:0.0f} MB, total RAM {:0.0f} MB".format(total_vram, total_ram))
if not args.always_normal_vram and not args.always_cpu:
    if lowvram_available and total_vram <= 4096:
        print("Trying to enable lowvram mode because your GPU seems to have 4GB or less. If you don't want this use: --always-normal-vram")
        set_vram_to = VRAMState.LOW_VRAM

try:
    OOM_EXCEPTION = torch.cuda.OutOfMemoryError
except:
    OOM_EXCEPTION = Exception

XFORMERS_VERSION = ""
XFORMERS_ENABLED_VAE = True
if args.disable_xformers:
    XFORMERS_IS_AVAILABLE = False
else:
    try:
        import xformers
        import xformers.ops
        XFORMERS_IS_AVAILABLE = True
        try:
            XFORMERS_IS_AVAILABLE = xformers._has_cpp_library
        except:
            pass
        try:
            XFORMERS_VERSION = xformers.version.__version__
            print("xformers version:", XFORMERS_VERSION)
            if XFORMERS_VERSION.startswith("0.0.18"):
                print()
                print("WARNING: This version of xformers has a major bug where you will get black images when generating high resolution images.")
                print("Please downgrade or upgrade xformers to a different version.")
                print()
                XFORMERS_ENABLED_VAE = False
        except:
            pass
    except:
        XFORMERS_IS_AVAILABLE = False

def is_nvidia():
    global cpu_state
    if cpu_state == CPUState.GPU:
        if torch.version.cuda:
            return True
    return False

def is_amd():
    """AMD GPU through a ROCm build of PyTorch (shows up as a 'cuda' device)."""
    global cpu_state
    if cpu_state == CPUState.GPU:
        if getattr(torch.version, 'hip', None):
            return True
    return False

ENABLE_PYTORCH_ATTENTION = False
if args.attention_pytorch:
    ENABLE_PYTORCH_ATTENTION = True
    XFORMERS_IS_AVAILABLE = False

VAE_DTYPE = torch.float32

try:
    if is_nvidia():
        torch_version = torch.version.__version__
        if int(torch_version[0]) >= 2:
            if ENABLE_PYTORCH_ATTENTION == False and args.attention_split == False and args.attention_quad == False:
                ENABLE_PYTORCH_ATTENTION = True
            if torch.cuda.is_bf16_supported() and torch.cuda.get_device_properties(torch.cuda.current_device()).major >= 8:
                VAE_DTYPE = torch.bfloat16
    if is_intel_xpu() or is_amd():
        if args.attention_split == False and args.attention_quad == False:
            ENABLE_PYTORCH_ATTENTION = True
    # CPU: PyTorch SDPA is faster than sub-quadratic and needs less extra RAM per step. SDXL UNet step, fp32:
    # i5-12400 (6 threads) 1024x1024: 23.3 s vs 28.1 s, +0.6 GB vs +1.7 GB;
    # i3-12100 (4 threads) 1024x1024: 41.0 s vs 48.1 s, 512x512: 10.0 s vs 11.0 s.
    if cpu_state == CPUState.CPU and not directml_enabled:
        if args.attention_split == False and args.attention_quad == False:
            ENABLE_PYTORCH_ATTENTION = True
except:
    pass

if is_intel_xpu():
    VAE_DTYPE = torch.bfloat16

if args.vae_in_cpu:
    VAE_DTYPE = torch.float32

if args.vae_in_fp16:
    VAE_DTYPE = torch.float16
elif args.vae_in_bf16:
    VAE_DTYPE = torch.bfloat16
elif args.vae_in_fp32:
    VAE_DTYPE = torch.float32


if ENABLE_PYTORCH_ATTENTION:
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)


def _fp16_attention_is_slow():
    """True for consumer Pascal (GTX 10xx, GT 1030: compute capability 6.1) when this PyTorch build has no sm_61
    code, as the Linux cu126 wheel: the GPU then runs the sm_60 kernels, whose fp16 arithmetic consumer Pascal
    does at 1/64 rate (fp16 attention ~20x slower than in fp32). The Windows wheel has sm_61 code."""
    try:
        if not is_nvidia():
            return False
        return torch.cuda.get_device_capability(get_torch_device()) == (6, 1) \
            and 'sm_61' not in torch.cuda.get_arch_list()
    except Exception:
        return False


SDPA_FP16_IN_FP32 = ENABLE_PYTORCH_ATTENTION and _fp16_attention_is_slow()
if SDPA_FP16_IN_FP32:
    print("This PyTorch build has no sm_61 code for this GPU: fp16 attention is computed in fp32")


def scaled_dot_product_attention(q, k, v, attn_mask=None):
    """torch's scaled_dot_product_attention; fp16 inputs are computed in fp32 where fp16 is slow (see above).
    Same kernels and memory use as in fp16, apart from fp32 copies of q, k and v."""
    if SDPA_FP16_IN_FP32 and q.dtype == torch.float16:
        if attn_mask is not None and attn_mask.dtype == torch.float16:
            attn_mask = attn_mask.float()
        out = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=attn_mask,
                                                               dropout_p=0.0, is_causal=False)
        return out.half()
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)

if args.always_low_vram:
    set_vram_to = VRAMState.LOW_VRAM
    lowvram_available = True
elif args.always_no_vram:
    set_vram_to = VRAMState.NO_VRAM
elif args.always_high_vram or args.always_gpu:
    vram_state = VRAMState.HIGH_VRAM

FORCE_FP32 = False
FORCE_FP16 = False
if args.all_in_fp32:
    print("Forcing FP32, if this improves things please report it.")
    FORCE_FP32 = True

if args.all_in_fp16:
    print("Forcing FP16.")
    FORCE_FP16 = True

if lowvram_available:
    if set_vram_to in (VRAMState.LOW_VRAM, VRAMState.NO_VRAM):
        vram_state = set_vram_to


if cpu_state != CPUState.GPU:
    vram_state = VRAMState.DISABLED

if cpu_state == CPUState.MPS:
    vram_state = VRAMState.SHARED

print(f"Set vram state to: {vram_state.name}")

ALWAYS_VRAM_OFFLOAD = args.always_offload_from_vram

from ldm_patched.modules import async_offload
try:
    # pinned memory + prefetching of the next layers in low-VRAM mode (see async_offload.py)
    async_offload.enabled = is_nvidia() and not args.disable_async_offload
    async_offload.prefetch = not args.disable_layer_prefetch
except Exception:
    async_offload.enabled = False

if ALWAYS_VRAM_OFFLOAD:
    print("Always offload VRAM")

def get_torch_device_name(device):
    if hasattr(device, 'type'):
        if device.type == "cuda":
            try:
                allocator_backend = torch.cuda.get_allocator_backend()
            except:
                allocator_backend = ""
            return "{} {} : {}".format(device, torch.cuda.get_device_name(device), allocator_backend)
        else:
            return "{}".format(device.type)
    elif is_intel_xpu():
        return "{} {}".format(device, torch.xpu.get_device_name(device))
    else:
        return "CUDA {}: {}".format(device, torch.cuda.get_device_name(device))

try:
    print("Device:", get_torch_device_name(get_torch_device()))
except:
    print("Could not pick default device.")

print("VAE dtype:", VAE_DTYPE)

current_loaded_models = []

def module_size(module):
    module_mem = 0
    sd = module.state_dict()
    for k in sd:
        t = sd[k]
        module_mem += t.nelement() * t.element_size()
    return module_mem

class LoadedModel:
    def __init__(self, model):
        self.model = model
        self.model_accelerated = False
        self.device = model.load_device

    def model_memory(self):
        return self.model.model_size()

    def model_memory_required(self, device):
        if device == self.model.current_device:
            return 0
        else:
            return self.model_memory()

    def model_load(self, lowvram_model_memory=0):
        patch_model_to = None
        if lowvram_model_memory == 0:
            patch_model_to = self.device

        self.model.model_patches_to(self.device)
        self.model.model_patches_to(self.model.model_dtype())

        # low-VRAM mode with async offload (async_offload.py): the weights of the layers in RAM are patched after
        # it is known which layers stay in RAM - with LoRAs applied on the fly or baked into kept copies
        offload = lowvram_model_memory > 0 and async_offload.enabled and self.device.type == 'cuda'
        lazy_lora = False
        if offload:
            self._release_unused_pinned()   # first: the choice below depends on the free RAM
            lazy_lora = self._lora_on_the_fly()
            if lazy_lora:
                # the copy buffers also carry the LoRA matrices: keep VRAM free for them
                biggest = max((module_size(m) for m in self.model.model.modules()
                               if hasattr(m, "ldm_patched_cast_weights")), default=0)
                lowvram_model_memory = max(64 * 1024 * 1024,
                                           lowvram_model_memory - async_offload.SLOTS * int(biggest * 1.25))
        # on the CPU with little free RAM there is no room for a second copy of the patched weights (SDXL: +5 GB):
        # - weights from a .safetensors checkpoint: LoRAs are baked in place, the originals are read back from the
        #   file when the model is unloaded (full speed; a few seconds of disk reading per LoRA change)
        # - otherwise: LoRAs are applied while each layer runs (ops.cast_bias_weight; slower steps)
        cpu_low_ram = (lowvram_model_memory == 0 and self.device.type == 'cpu' and bool(self.model.patches)
                       and self._lora_on_the_fly())
        disk_backup = cpu_low_ram and bool(getattr(self.model.model, 'weight_sources', None))
        cpu_lazy_lora = cpu_low_ram and not disk_backup
        try:
            self.real_model = self.model.patch_model(device_to=patch_model_to,
                                                     patch_weights=not (offload or cpu_lazy_lora),
                                                     disk_backup=disk_backup)
        except Exception:
            self._unload_after_error()
            raise

        if lowvram_model_memory > 0:
            print("loading in lowvram mode", lowvram_model_memory/(1024 * 1024))
            mem_counter = 0
            for m in self.real_model.modules():
                if hasattr(m, "ldm_patched_cast_weights"):
                    m.prev_ldm_patched_cast_weights = m.ldm_patched_cast_weights
                    m.ldm_patched_cast_weights = True
                    module_mem = module_size(m)
                    if mem_counter + module_mem < lowvram_model_memory:
                        m.to(self.device)
                        mem_counter += module_mem
                elif hasattr(m, "weight"): #only modules with ldm_patched_cast_weights can be set to lowvram mode
                    m.to(self.device)
                    mem_counter += module_size(m)
                    print("lowvram: loaded module regularly", m)

            self.model_accelerated = True
            self.pinned = None
            self.lora_mode = ''
            if offload:
                self._patch_offloaded(lazy_lora)
        elif cpu_lazy_lora:
            for m in self.real_model.modules():
                if hasattr(m, "ldm_patched_cast_weights"):
                    m.prev_ldm_patched_cast_weights = m.ldm_patched_cast_weights
                    m.ldm_patched_cast_weights = True
            self.model_accelerated = True
            try:
                self.model.patch_weights_offloaded(lazy=True)
            except Exception:
                self._unload_after_error()
                raise
            count = len(getattr(self.model, 'lazy_lora_modules', []))
            if count:
                print(f'[Memory] {self.real_model.__class__.__name__}: LoRA applied on the fly to {count} layers '
                      f'(not enough free RAM for a patched copy, {ram_available() / 2 ** 20:.0f} MB free)')
        elif disk_backup:
            count = sum(isinstance(b, ldm_patched.modules.utils.FileSource) for b in self.model.backup.values())
            adopted = getattr(self, 'adopted', 0)
            kept = f', {adopted} of them kept from the previous task' if adopted else ''
            print(f'[Memory] {self.real_model.__class__.__name__}: LoRA baked in place into {count} layers{kept} '
                  f'(originals are read back from the checkpoint when unloaded, {ram_available() / 2 ** 20:.0f} MB free)')

        self._print_memory_summary(lowvram_model_memory)

        if is_intel_xpu() and ipex_available and not args.disable_ipex_hijack and hasattr(torch.xpu, 'optimize'):
            self.real_model = torch.xpu.optimize(self.real_model.eval(), inplace=True, auto_kernel_selection=True, graph_mode=True)

        return self.real_model

    def _lora_on_the_fly(self):
        """LoRAs of the layers in RAM are baked into copies that the patcher keeps (fast sampling; the next image with
        the same LoRAs starts at once) when that still leaves at least 8 GB (or 20 % of the RAM) free. Otherwise they
        are applied on the GPU while each layer runs, so the model is in RAM only once (e.g. 16 GB RAM)."""
        try:
            return ram_available() - self.model.offloaded_bake_bytes() < max(8 * 1024 ** 3, int(ram_total() * 0.2))
        except Exception:
            return True

    def _release_unused_pinned(self):
        """Free pinned buffers of this model that nothing uses any more (called while its weights are unpatched)."""
        in_use = list(self.model.model.parameters()) + list(self.model.model.buffers())
        for patches in self.model.patches.values():
            for _, up, down in async_offload.lora_spec(patches) or []:
                in_use += [up, down]
        async_offload.release_unused(self.model.model, in_use)

    def _patch_offloaded(self, lazy):
        """Patch the weights of the layers in RAM and pin them (see async_offload.py)."""
        total_ram = ram_total()
        try:
            cached_keys, temporary_keys = self.model.patch_weights_offloaded(lazy)
        except Exception:
            self._unload_after_error()
            raise
        offloaded = [m for m in self.real_model.modules() if hasattr(m, "ldm_patched_cast_weights")]
        get = ldm_patched.modules.utils.get_attr
        cached = [get(self.real_model, k) for k in cached_keys]
        temporary = [get(self.real_model, k) for k in temporary_keys]
        lora = [t for m in getattr(self.model, 'lazy_lora_modules', []) for t in m.__dict__['_lazy_lora_tensors']]
        special = {id(t) for t in cached + temporary + lora}
        base = [t for m in offloaded if getattr(m, 'weight', None) is not None
                for t in async_offload._transfer(m) if id(t) not in special]
        # keep at least 4 GB (or 15 % of the RAM) free for the rest of the system
        reserve = max(4 * 1024 ** 3, int(total_ram * 0.15))
        # unpatched weights: pinned for the life of the model
        async_offload.pin_tensors(base, reserve, owner=self.real_model)
        # LoRA matrices: in a buffer of their own, freed when other LoRAs are used (_release_unused_pinned)
        async_offload.pin_tensors(lora, reserve, owner=self.real_model)
        # baked LoRA weights: pinned as long as the patcher (with these LoRAs) exists
        async_offload.pin_tensors(cached, reserve, owner=self.model)
        self.model.refresh_baked_cache(cached_keys)
        # other patches of layers in RAM (e.g. inpaint): unpinned when the model is unloaded
        self.pinned = async_offload.pin_tensors(temporary, reserve)
        self.pinned_total = async_offload.pinned_bytes(offloaded)
        lazy_count = len(getattr(self.model, 'lazy_lora_modules', []))
        if lazy_count:
            self.lora_mode = f'LoRA applied on the fly to {lazy_count} layers (not enough free RAM for a patched copy)'
        elif cached_keys:
            self.lora_mode = f'LoRA baked into {len(cached_keys)} layers, kept for the next images'
        async_offload.prepare(offloaded)

    def _print_memory_summary(self, lowvram_model_memory):
        """One line that shows where the weights of a model are: in VRAM, or in RAM and moved layer by layer."""
        if self.device.type == 'cpu':
            return
        try:
            on_gpu = in_ram = 0
            for p in self.real_model.parameters():
                size = p.nelement() * p.element_size()
                if p.device.type == 'cpu':
                    in_ram += size
                else:
                    on_gpu += size
            name = self.real_model.__class__.__name__
            weight_dtype = next(self.real_model.parameters()).dtype
            compute = getattr(self.real_model, 'manual_cast_dtype', None) or weight_dtype
            mb = 1024 * 1024
            if lowvram_model_memory > 0:
                mode = 'lowvram, layers in RAM are moved to the GPU when used'
                if async_offload.enabled:
                    pinned = getattr(self, 'pinned_total', 0)
                    mode += (f', {pinned / mb:.0f} MB pinned' if pinned else ', not pinned') + (', next layers prefetched' if async_offload.prefetch else ', no prefetch')
                    if getattr(self, 'lora_mode', ''):
                        mode += ', ' + self.lora_mode
            else:
                mode = 'fully in VRAM'
            print(f'[Memory] {name}: {on_gpu / mb:.0f} MB in VRAM, {in_ram / mb:.0f} MB in RAM ({mode}); '
                  f'weights {str(weight_dtype).replace("torch.", "")}, compute {str(compute).replace("torch.", "")}')
        except Exception:
            pass

    def _unload_after_error(self):
        """Undo a failed model_load. The original exception is raised by the caller; a second error from the cleanup
        is only printed so that it does not hide the first one."""
        try:
            self.model_unload()
        except Exception as e:
            print(f'[Memory] Could not undo the failed load of the model: {e}')

    def model_unload(self):
        async_offload.reset()
        if self.model_accelerated:
            for m in self.real_model.modules():
                if hasattr(m, "prev_ldm_patched_cast_weights"):
                    m.ldm_patched_cast_weights = m.prev_ldm_patched_cast_weights
                    del m.prev_ldm_patched_cast_weights

            self.model_accelerated = False

        self.model.unpatch_model(self.model.offload_device)
        self.model.model_patches_to(self.model.offload_device)
        pinned = getattr(self, 'pinned', None)
        if pinned is not None:
            # after unpatching: the LoRA-patched weights in the pinned buffer are not used any more
            pinned.release()
            self.pinned = None

    def __eq__(self, other):
        return self.model is other.model

def minimum_inference_memory():
    return (1024 * 1024 * 1024)

def unload_model_clones(model, adopt_baked=False):
    """Unload the loaded clones of `model` (they share its weights). adopt_baked=True (only right before `model` is
    loaded on the CPU): weights that a clone baked in place with the same LoRAs stay baked (see adopt_baked_weights).
    Every clone is unloaded even if one fails; the first error is raised at the end."""
    to_unload = []
    for i in range(len(current_loaded_models)):
        if model.is_clone(current_loaded_models[i].model):
            to_unload = [i] + to_unload

    adopted = 0
    error = None
    for i in to_unload:
        print("unload clone", i)
        loaded = current_loaded_models.pop(i)
        if adopt_baked and model.load_device.type == 'cpu' and loaded.device.type == 'cpu':
            adopted += model.adopt_baked_weights(loaded.model)
        try:
            loaded.model_unload()
        except Exception as e:
            error = error or e
    if error is not None:
        raise error
    return adopted

def discard_models(models):
    """Unload models that will not be used again (e.g. another checkpoint was chosen), so that current_loaded_models
    does not keep them in RAM: free_memory() only does that for the GPU, never for models that run on the CPU."""
    for model in models:
        for i in range(len(current_loaded_models) - 1, -1, -1):
            loaded = current_loaded_models[i]
            if not model.is_clone(loaded.model):
                continue
            current_loaded_models.pop(i)
            if any(isinstance(b, ldm_patched.modules.utils.FileSource) for b in loaded.model.backup.values()):
                # LoRAs baked in place: do not read the originals back from the checkpoint just to throw them away
                loaded.model.model.weights_damaged = True
            loaded._unload_after_error()

def free_memory(memory_required, device, keep_loaded=[]):
    unloaded_model = False
    for i in range(len(current_loaded_models) -1, -1, -1):
        if not ALWAYS_VRAM_OFFLOAD:
            if get_free_memory(device) > memory_required:
                break
        shift_model = current_loaded_models[i]
        if shift_model.device == device:
            if shift_model not in keep_loaded:
                m = current_loaded_models.pop(i)
                m.model_unload()
                del m
                unloaded_model = True

    if unloaded_model:
        soft_empty_cache()
    else:
        if vram_state != VRAMState.HIGH_VRAM:
            mem_free_total, mem_free_torch = get_free_memory(device, torch_free_too=True)
            if mem_free_torch > mem_free_total * 0.25:
                soft_empty_cache()

def load_models_gpu(models, memory_required=0):
    global vram_state

    inference_memory = minimum_inference_memory()
    extra_mem = max(inference_memory, memory_required)

    models_to_load = []
    models_already_loaded = []
    for x in models:
        loaded_model = LoadedModel(x)

        if loaded_model in current_loaded_models:
            index = current_loaded_models.index(loaded_model)
            current_loaded_models.insert(0, current_loaded_models.pop(index))
            models_already_loaded.append(loaded_model)
        else:
            if hasattr(x, "model"):
                print(f"Requested to load {x.model.__class__.__name__}")
            models_to_load.append(loaded_model)

    if len(models_to_load) == 0:
        devs = set(map(lambda a: a.device, models_already_loaded))
        for d in devs:
            if d != torch.device("cpu"):
                free_memory(extra_mem, d, models_already_loaded)
        return

    print(f"Loading {len(models_to_load)} new model{'s' if len(models_to_load) > 1 else ''}")

    total_memory_required = {}
    for loaded_model in models_to_load:
        loaded_model.adopted = unload_model_clones(loaded_model.model, adopt_baked=True)
        total_memory_required[loaded_model.device] = total_memory_required.get(loaded_model.device, 0) + loaded_model.model_memory_required(loaded_model.device)

    try:
        # low VRAM: how much VRAM to keep free next to the weights. With the async offload and layer prefetch
        # (NVIDIA) also the memory the caller asked for (e.g. the cond+uncond batch), as fewer layers in VRAM cost
        # nothing there; elsewhere the layer copies are synchronous, so the old 1 GB is kept
        if async_offload.enabled and async_offload.prefetch:
            lowvram_reserve = inference_memory + memory_required
        else:
            lowvram_reserve = 1024 * 1024 * 1024
        _load_models(models_to_load, models_already_loaded, total_memory_required, extra_mem, inference_memory,
                     lowvram_reserve)
    except Exception:
        # weights taken over from an unloaded clone (adopt_baked_weights) are baked in place: a model that did not
        # get loaded (and so is not unloaded later) must give them back now
        for loaded_model in models_to_load:
            if loaded_model not in current_loaded_models and loaded_model.model.backup:
                loaded_model._unload_after_error()
        raise


def _load_models(models_to_load, models_already_loaded, total_memory_required, extra_mem, inference_memory,
                 lowvram_reserve):
    global vram_state
    for device in total_memory_required:
        if device != torch.device("cpu"):
            free_memory(total_memory_required[device] * 1.3 + extra_mem, device, models_already_loaded)

    for loaded_model in models_to_load:
        model = loaded_model.model
        torch_dev = model.load_device
        if is_device_cpu(torch_dev):
            vram_set_state = VRAMState.DISABLED
        else:
            vram_set_state = vram_state
        lowvram_model_memory = 0
        if lowvram_available and (vram_set_state == VRAMState.LOW_VRAM or vram_set_state == VRAMState.NORMAL_VRAM):
            model_size = loaded_model.model_memory_required(torch_dev)
            current_free_mem = get_free_memory(torch_dev)
            # low VRAM: keep lowvram_reserve free (see load_models_gpu). With only 1 GB kept free, SDXL at guidance > 1
            # runs out of VRAM on NVIDIA: the driver spills into shared RAM on Windows (up to ~1.6x slower), allocations
            # fail and get retried on Linux
            lowvram_model_memory = int(max(64 * (1024 * 1024), (current_free_mem - lowvram_reserve) / 1.3))
            if model_size > (current_free_mem - inference_memory): #only switch to lowvram if really necessary
                vram_set_state = VRAMState.LOW_VRAM
            else:
                lowvram_model_memory = 0

        if vram_set_state == VRAMState.NO_VRAM:
            lowvram_model_memory = 64 * 1024 * 1024

        cur_loaded_model = loaded_model.model_load(lowvram_model_memory)
        current_loaded_models.insert(0, loaded_model)
    return


def load_model_gpu(model):
    return load_models_gpu([model])

def cleanup_models():
    to_delete = []
    for i in range(len(current_loaded_models)):
        if sys.getrefcount(current_loaded_models[i].model) <= 2:
            to_delete = [i] + to_delete

    for i in to_delete:
        x = current_loaded_models.pop(i)
        x.model_unload()
        del x

def dtype_size(dtype):
    dtype_size = 4
    if dtype == torch.float16 or dtype == torch.bfloat16:
        dtype_size = 2
    elif dtype == torch.float32:
        dtype_size = 4
    else:
        try:
            dtype_size = dtype.itemsize
        except: #Old pytorch doesn't have .itemsize
            pass
    return dtype_size

def unet_offload_device():
    if vram_state == VRAMState.HIGH_VRAM:
        return get_torch_device()
    else:
        return torch.device("cpu")

def unet_inital_load_device(parameters, dtype):
    torch_dev = get_torch_device()
    if vram_state == VRAMState.HIGH_VRAM:
        return torch_dev

    cpu_dev = torch.device("cpu")
    if ALWAYS_VRAM_OFFLOAD:
        return cpu_dev

    model_size = dtype_size(dtype) * parameters

    mem_dev = get_free_memory(torch_dev)
    mem_cpu = get_free_memory(cpu_dev)
    if mem_dev > mem_cpu and model_size < mem_dev:
        return torch_dev
    else:
        return cpu_dev

def unet_dtype(device=None, model_params=0):
    if args.unet_in_bf16:
        return torch.bfloat16
    if args.unet_in_fp16:
        return torch.float16
    if args.unet_in_fp8_e4m3fn:
        return torch.float8_e4m3fn
    if args.unet_in_fp8_e5m2:
        return torch.float8_e5m2
    if cpu_mode() and not args.all_in_fp32:
        # On CPU keep the weights in bf16 (half the RAM of fp32, computed in fp32 layer by layer).
        # Same as --unet-in-bf16; use --all-in-fp32 to keep full precision.
        return torch.bfloat16
    if should_use_fp16(device=device, model_params=model_params):
        return torch.float16
    if fp16_storage_only(device):
        # Old NVIDIA cards (Maxwell / Pascal, e.g. GTX 9xx / 10xx, GT 1030) compute fp16 slowly, so they compute in
        # fp32 - but keeping the weights in fp16 halves RAM, VRAM and transfers (weights are cast layer by layer,
        # see unet_manual_cast). The same as ComfyUI does.
        return torch.float16
    return torch.float32

def fp16_storage_only(device=None):
    """True for NVIDIA GPUs that can store fp16 weights but should compute in fp32."""
    if FORCE_FP32 or args.all_in_fp32 or not is_nvidia():
        return False
    if device is not None and getattr(device, 'type', 'cuda') != 'cuda':
        return False
    try:
        return torch.cuda.get_device_properties(device if device is not None else get_torch_device()).major >= 5
    except Exception:
        return False

# None means no manual cast
def unet_manual_cast(weight_dtype, inference_device):
    if weight_dtype == torch.float32:
        return None

    fp16_supported = ldm_patched.modules.model_management.should_use_fp16(inference_device, prioritize_performance=False)
    if fp16_supported and weight_dtype == torch.float16:
        return None

    if fp16_supported:
        return torch.float16
    else:
        return torch.float32

def text_encoder_offload_device():
    if args.always_gpu:
        return get_torch_device()
    else:
        return torch.device("cpu")

def text_encoder_device():
    if args.always_gpu:
        return get_torch_device()
    elif vram_state == VRAMState.HIGH_VRAM or vram_state == VRAMState.NORMAL_VRAM:
        if is_intel_xpu():
            return torch.device("cpu")
        if should_use_fp16(prioritize_performance=False):
            return get_torch_device()
        else:
            return torch.device("cpu")
    else:
        return torch.device("cpu")

def text_encoder_dtype(device=None):
    if args.clip_in_fp8_e4m3fn:
        return torch.float8_e4m3fn
    elif args.clip_in_fp8_e5m2:
        return torch.float8_e5m2
    elif args.clip_in_fp16:
        return torch.float16
    elif args.clip_in_fp32:
        return torch.float32

    if is_device_cpu(device):
        return torch.float16

    if should_use_fp16(device, prioritize_performance=False):
        return torch.float16
    else:
        return torch.float32

def intermediate_device():
    if args.always_gpu:
        return get_torch_device()
    else:
        return torch.device("cpu")

def vae_device():
    if args.vae_in_cpu:
        return torch.device("cpu")
    return get_torch_device()

def vae_offload_device():
    if args.always_gpu:
        return get_torch_device()
    else:
        return torch.device("cpu")

def vae_dtype():
    global VAE_DTYPE
    return VAE_DTYPE

def get_autocast_device(dev):
    if hasattr(dev, 'type'):
        return dev.type
    return "cuda"

def supports_dtype(device, dtype): #TODO
    if dtype == torch.float32:
        return True
    if is_device_cpu(device):
        return False
    if dtype == torch.float16:
        return True
    if dtype == torch.bfloat16:
        return True
    return False

def device_supports_non_blocking(device):
    if is_device_mps(device):
        return False #pytorch bug? mps doesn't support non blocking
    return True

def cast_to_device(tensor, device, dtype, copy=False):
    device_supports_cast = False
    if tensor.dtype == torch.float32 or tensor.dtype == torch.float16:
        device_supports_cast = True
    elif tensor.dtype == torch.bfloat16:
        if hasattr(device, 'type') and device.type.startswith("cuda"):
            device_supports_cast = True
        elif is_intel_xpu():
            device_supports_cast = True

    non_blocking = device_supports_non_blocking(device)

    if device_supports_cast:
        if copy:
            if tensor.device == device:
                return tensor.to(dtype, copy=copy, non_blocking=non_blocking)
            return tensor.to(device, copy=copy, non_blocking=non_blocking).to(dtype, non_blocking=non_blocking)
        else:
            return tensor.to(device, non_blocking=non_blocking).to(dtype, non_blocking=non_blocking)
    else:
        return tensor.to(device, dtype, copy=copy, non_blocking=non_blocking)

def xformers_enabled():
    global directml_enabled
    global cpu_state
    if cpu_state != CPUState.GPU:
        return False
    if is_intel_xpu():
        return False
    if directml_enabled:
        return False
    return XFORMERS_IS_AVAILABLE


def xformers_enabled_vae():
    enabled = xformers_enabled()
    if not enabled:
        return False

    return XFORMERS_ENABLED_VAE

def pytorch_attention_enabled():
    global ENABLE_PYTORCH_ATTENTION
    return ENABLE_PYTORCH_ATTENTION

def pytorch_attention_flash_attention():
    global ENABLE_PYTORCH_ATTENTION
    if ENABLE_PYTORCH_ATTENTION:
        #TODO: more reliable way of checking for flash attention?
        if is_nvidia(): #pytorch flash attention only works on Nvidia
            return True
    return False

def get_free_memory(dev=None, torch_free_too=False):
    global directml_enabled
    if dev is None:
        dev = get_torch_device()

    if hasattr(dev, 'type') and (dev.type == 'cpu' or dev.type == 'mps'):
        mem_free_total = ram_available()
        mem_free_torch = mem_free_total
    else:
        if directml_enabled:
            mem_free_total = 1024 * 1024 * 1024 #TODO
            mem_free_torch = mem_free_total
        elif is_intel_xpu():
            stats = torch.xpu.memory_stats(dev)
            mem_active = stats['active_bytes.all.current']
            mem_allocated = stats['allocated_bytes.all.current']
            mem_reserved = stats['reserved_bytes.all.current']
            mem_free_torch = mem_reserved - mem_active
            mem_free_total = torch.xpu.get_device_properties(dev).total_memory - mem_allocated
        else:
            stats = torch.cuda.memory_stats(dev)
            mem_active = stats['active_bytes.all.current']
            mem_reserved = stats['reserved_bytes.all.current']
            mem_free_cuda, _ = torch.cuda.mem_get_info(dev)
            mem_free_torch = mem_reserved - mem_active
            mem_free_total = mem_free_cuda + mem_free_torch

    if torch_free_too:
        return (mem_free_total, mem_free_torch)
    else:
        return mem_free_total

def cpu_mode():
    global cpu_state
    return cpu_state == CPUState.CPU

def mps_mode():
    global cpu_state
    return cpu_state == CPUState.MPS

def is_device_cpu(device):
    if hasattr(device, 'type'):
        if (device.type == 'cpu'):
            return True
    return False

def is_device_mps(device):
    if hasattr(device, 'type'):
        if (device.type == 'mps'):
            return True
    return False

def native_bf16_supported():
    # torch >= 2.3 reports bf16 as supported on every CUDA GPU because it can be emulated;
    # only real hardware support (Ampere and newer) means fp16/bf16 compute is fast and safe.
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        return torch.cuda.is_bf16_supported()
    except Exception:
        return False

def should_use_fp16(device=None, model_params=0, prioritize_performance=True):
    global directml_enabled

    if device is not None:
        if is_device_cpu(device):
            return False

    if FORCE_FP16:
        return True

    if device is not None: #TODO
        if is_device_mps(device):
            return False

    if FORCE_FP32:
        return False

    if directml_enabled:
        return False

    if cpu_mode() or mps_mode():
        return False #TODO ?

    if is_intel_xpu():
        return True

    if native_bf16_supported():
        return True

    props = torch.cuda.get_device_properties("cuda")
    if props.major < 6:
        return False

    fp16_works = False
    #FP16 is confirmed working on a 1080 (GP104) but it's a bit slower than FP32 so it should only be enabled
    #when the model doesn't actually fit on the card
    #TODO: actually test if GP106 and others have the same type of behavior
    nvidia_10_series = ["1080", "1070", "titan x", "p3000", "p3200", "p4000", "p4200", "p5000", "p5200", "p6000", "1060", "1050"]
    for x in nvidia_10_series:
        if x in props.name.lower():
            fp16_works = True
    if props.major == 6:
        # Every Pascal card (also GT 1030 / MX series). Measured on a GT 1030 2 GB in low-VRAM mode (SDXL 512x512):
        # fp16 compute 8.3 s/step vs fp32 compute 11.1 s/step - the slow graphics memory, not the fp16 math, is the limit.
        fp16_works = True

    if fp16_works:
        free_model_memory = (get_free_memory() * 0.9 - minimum_inference_memory())
        if (not prioritize_performance) or model_params * 4 > free_model_memory:
            return True

    if props.major < 7:
        return False

    #FP16 is just broken on these cards
    nvidia_16_series = ["1660", "1650", "1630", "T500", "T550", "T600", "MX550", "MX450", "CMP 30HX", "T2000", "T1000", "T1200"]
    for x in nvidia_16_series:
        if x in props.name:
            return False

    return True

def soft_empty_cache(force=False):
    global cpu_state
    if cpu_state == CPUState.MPS:
        torch.mps.empty_cache()
    elif is_intel_xpu():
        torch.xpu.empty_cache()
    elif torch.cuda.is_available():
        if force or is_nvidia(): #This seems to make things worse on ROCm so I only do it for cuda
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

_malloc_trim = None
if sys.platform.startswith('linux'):
    try:
        import ctypes
        _malloc_trim = ctypes.CDLL(None).malloc_trim
        _malloc_trim.argtypes, _malloc_trim.restype = [ctypes.c_size_t], ctypes.c_int
    except (OSError, AttributeError):   # not glibc (e.g. musl)
        _malloc_trim = None


def trim_ram():
    """Give freed RAM back to the system (Linux with glibc; does nothing elsewhere). glibc keeps freed blocks below
    32 MB in the process, which is most of a replaced checkpoint. Call it after the last reference is gone."""
    if _malloc_trim is not None:
        _malloc_trim(0)


def unload_all_models():
    free_memory(1e30, get_torch_device())


def resolve_lowvram_weight(weight, model, key): #TODO: remove
    return weight

#TODO: might be cleaner to put this somewhere else
import threading

class InterruptProcessingException(Exception):
    pass

interrupt_processing_mutex = threading.RLock()

interrupt_processing = False
def interrupt_current_processing(value=True):
    global interrupt_processing
    global interrupt_processing_mutex
    with interrupt_processing_mutex:
        interrupt_processing = value

def processing_interrupted():
    global interrupt_processing
    global interrupt_processing_mutex
    with interrupt_processing_mutex:
        return interrupt_processing

def throw_exception_if_processing_interrupted():
    global interrupt_processing
    global interrupt_processing_mutex
    with interrupt_processing_mutex:
        if interrupt_processing:
            interrupt_processing = False
            raise InterruptProcessingException()
