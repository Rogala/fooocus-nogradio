"""Faster low-VRAM mode for NVIDIA cards (the same idea as ComfyUI's async weight offloading).

In low-VRAM mode the layers that do not fit into the graphics memory stay in RAM and are copied to the GPU
right before they are used. Two things make this faster:

1. Pinned memory: those layers are kept in page-locked RAM (never moved to the page file), so the copy to the GPU
   runs at full PCIe speed and does not block Python.
2. Prefetch: while the GPU computes one layer, the next layers are already being copied on a second CUDA stream
   into a few fixed GPU buffers (no memory is allocated while sampling). The order of the layers is learned while
   the model runs ("which layer came after this one last time"), so no model-specific code is needed; a wrong
   guess only costs one extra copy.

3. LoRA on the fly: the LoRA matrices of such a layer travel with it and are added to the copied weight on the GPU
   (weight += up @ down), like ComfyUI. The model in RAM stays unpatched, so there is no second, patched copy of it
   and nothing has to be recomputed when the LoRAs change; its pinned buffer can stay for the life of the model.

Everything here is only used for layers whose weights are in RAM while the input is on a CUDA device.
"""

import time
import weakref

import torch

enabled = False          # set by model_management (NVIDIA GPU and not --disable-async-offload)
prefetch = True          # False with --disable-layer-prefetch: pinned memory only
PREFETCH_AHEAD = 2       # how many layers are copied in advance
SLOTS = PREFETCH_AHEAD + 2

_streams = {}            # device -> side CUDA stream for the copies
_slots = {}              # device -> list of slot dicts {'buf': uint8 tensor, 'free': event or None}
_slot_turn = {}          # device -> index of the next slot to use
_ready = {}              # module -> (weight, bias, copied event, slot)
_last = None             # the offloaded layer that ran last
_layers = 0              # number of layers in RAM (to count the passes through the model)
_slot_size = 0           # bytes per buffer: the biggest offloaded layer of the loaded model
_in_use = []             # slots handed out to layers whose computation may still run
stats = {'hits': 0, 'misses': 0, 'calls': 0, 'start': None}


def reset():
    """Forget the copies made in advance and print what happened (called when a model is unloaded)."""
    global _last
    if stats['calls']:
        total = stats['hits'] + stats['misses']
        took = time.perf_counter() - stats['start'] if stats['start'] else 0
        peak = ''
        try:
            peak = f', peak VRAM reserved {torch.cuda.max_memory_reserved() / 2 ** 20:.0f} MB'
        except Exception:
            pass
        passes = f', {total / _layers:.1f} passes through the model' if _layers else ''
        print(f'[Memory] Layers copied from RAM: {total} ({stats["hits"]} prefetched in advance, '
              f'{stats["misses"]} on demand{passes}) in {took:.1f} s{peak}.')
    stats.update(hits=0, misses=0, calls=0, start=None)
    _ready.clear()
    _in_use.clear()
    _last = None
    _slots.clear()   # release the GPU buffers
    _slot_turn.clear()


def _next_of(m):
    ref = m.__dict__.get('_async_offload_next')
    return ref() if ref is not None else None


def _set_next(m, nxt):
    # a weak reference in the instance dict: assigning a Module attribute would register it as a submodule,
    # and a strong reference could keep an unloaded model alive
    object.__setattr__(m, '_async_offload_next', weakref.ref(nxt))


def _stream(device):
    s = _streams.get(device)
    if s is None:
        s = _streams[device] = torch.cuda.Stream(device)
    return s


def _align(n):
    return (n + 255) // 256 * 256


def _transfer(m):
    """The RAM tensors that have to go to the GPU for layer m: weight, bias, LoRA matrices."""
    ts = [m.weight]
    if getattr(m, 'bias', None) is not None:
        ts.append(m.bias)
    return ts + m.__dict__.get('_lazy_lora_tensors', [])


def _layer_bytes(m):
    return sum(_align(t.nelement() * t.element_size()) for t in _transfer(m))


# ------------------------------------------------------------------ LoRA on the fly

def lora_spec(patches):
    """[(alpha, up, down)] if all patches of a weight are plain LoRAs (weight += alpha * up @ down), else None."""
    out = []
    for p in patches:
        try:
            strength_patch, v, strength_model = p
        except Exception:
            return None
        if strength_model != 1.0 or not isinstance(v, tuple) or len(v) != 2 or v[0] != 'lora':
            return None
        try:
            up, down, alpha, mid = v[1][:4]
        except Exception:
            return None
        if mid is not None or not isinstance(up, torch.Tensor) or not isinstance(down, torch.Tensor):
            return None
        scale = float(strength_patch) * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
        out.append((scale, up, down))
    return out


def attach_lora(m, spec):
    tensors, items = [], []
    for scale, up, down in spec:
        items.append((scale, len(tensors), len(tensors) + 1))
        tensors += [up, down]
    object.__setattr__(m, '_lazy_lora_tensors', tensors)
    object.__setattr__(m, '_lazy_lora', items)


def detach_lora(m):
    m.__dict__.pop('_lazy_lora_tensors', None)
    m.__dict__.pop('_lazy_lora', None)


def _apply_lora(m, w, extras):
    """w += scale * up @ down for each LoRA of layer m; w is a fresh copy on the GPU, so it is changed in place."""
    if w.untyped_storage().data_ptr() == m.weight.untyped_storage().data_ptr():
        w = w.clone()  # never change the weight in RAM (only happens when nothing was copied)
    w2 = w.view(w.shape[0], -1)
    for scale, iu, idn in m.__dict__['_lazy_lora']:
        up = extras[iu].to(w.dtype).flatten(1)
        down = extras[idn].to(w.dtype).flatten(1)
        w2.addmm_(up, down, alpha=scale)
    return w


def _view(buf, offset, t):
    n = t.nelement() * t.element_size()
    return buf[offset:offset + n].view(t.dtype).view(t.shape), offset + _align(n)


def _take_slot(device):
    """The next fixed GPU buffer (round robin)."""
    slots = _slots.setdefault(device, [])
    if len(slots) < SLOTS:
        slots.append({'buf': None, 'free': None})
    i = _slot_turn.get(device, 0) % len(slots)
    _slot_turn[device] = i + 1
    return slots[i]


def _ensure_size(slot, device, need):
    if slot['buf'] is None or slot['buf'].numel() < need:
        # allocated on the main stream; a bigger layer makes the buffer grow (only during the first pass)
        torch.cuda.current_stream(device).synchronize()
        _stream(device).synchronize()
        slot['buf'] = None
        slot['buf'] = torch.empty(max(need, _slot_size), dtype=torch.uint8, device=device)
        slot['free'] = None
    return slot


def _prefetch(m, device):
    if m is None or m in _ready or m.weight is None or m.weight.device.type != 'cpu':
        return
    slot = _take_slot(device)
    if any(e[2] is slot for e in _ready.values()) or any(u is slot for u in _in_use):
        return  # every buffer is busy: no prefetch for this layer
    _ensure_size(slot, device, _layer_bytes(m))
    s = _stream(device)
    with torch.cuda.stream(s):
        if slot['free'] is not None:
            s.wait_event(slot['free'])  # the layer that used this buffer before has finished computing
        gpu, offset = [], 0
        for t in _transfer(m):
            g, offset = _view(slot['buf'], offset, t)
            g.copy_(t, non_blocking=True)
            gpu.append(g)
        copied = torch.cuda.Event()
        copied.record(s)
    _ready[m] = (gpu, copied, slot)


def cast_bias_weight(m, input):
    """Weight and bias of layer m on input's device and in input's dtype; prefetches the following layers."""
    global _last
    device = input.device
    current = torch.cuda.current_stream(device)
    stats['calls'] += 1
    if stats['start'] is None:
        stats['start'] = time.perf_counter()

    # everything queued on the main stream so far (the previous layers) must finish before their buffers are reused
    if _in_use:
        done = torch.cuda.Event()
        done.record(current)
        for slot in _in_use:
            slot['free'] = done
        _in_use.clear()

    entry = _ready.pop(m, None) if prefetch else None
    if entry is not None:
        gpu, copied, slot = entry
        current.wait_event(copied)
        _in_use.append(slot)
        stats['hits'] += 1
    else:
        gpu = [t.to(device, non_blocking=True) for t in _transfer(m)]
        stats['misses'] += 1
    w = gpu[0]
    has_bias = getattr(m, 'bias', None) is not None
    b = gpu[1] if has_bias else None
    extras = gpu[2 if has_bias else 1:]

    if prefetch:
        # learn the order of the layers, then start copying the next ones
        if _last is not None and _last is not m and _next_of(_last) is not m:
            _set_next(_last, m)
        _last = m
        upcoming = []
        nxt = m
        for _ in range(PREFETCH_AHEAD):
            nxt = _next_of(nxt)
            if nxt is None or nxt is m:
                break
            upcoming.append(nxt)
        for stale in [k for k in _ready if all(k is not u for u in upcoming)]:
            del _ready[stale]  # a wrong guess
        for u in upcoming:
            _prefetch(u, device)

    if w.dtype != input.dtype:
        w = w.to(input.dtype)
    if b is not None and b.dtype != input.dtype:
        b = b.to(input.dtype)
    if extras and '_lazy_lora' in m.__dict__:
        w = _apply_lora(m, w, extras)
    return w, b


def prepare(modules):
    """Size the GPU buffers for the biggest layer that stays in RAM (once per model load, so they never grow)."""
    global _slot_size, _layers
    sizes = [_layer_bytes(m) for m in modules
             if getattr(m, 'weight', None) is not None and m.weight.device.type == 'cpu']
    _slot_size = max(sizes, default=0)
    _layers = len(sizes)


_blocks = []   # (start, end, registered) of the live buffers
_owned = []    # (weak reference to the owner, finalizer, span) of the persistent buffers


def _in_block(t, registered_only=False):
    ptr = t.untyped_storage().data_ptr()
    return any(start <= ptr < end and (reg or not registered_only) for start, end, reg in _blocks)


def _unregister(flat, span):
    try:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaHostUnregister(flat.data_ptr())
    except Exception as e:
        print(f'[Memory] Could not unpin RAM: {e}')
    if span in _blocks:
        _blocks.remove(span)


class PinnedBlock:
    """RAM tensors of a loaded model gathered in one buffer that is page-locked in place (cudaHostRegister, like
    ComfyUI). No extra copy and no cache: torch's pin_memory() rounds every block up to a power of two and keeps
    freed blocks for later, which cost several GB of RAM.

    persistent: the buffer holds the unpatched model weights (LoRAs are applied on the fly), so it stays pinned while
    the model exists and the next load needs no copy. Otherwise it holds LoRA-patched weights and release() is called
    when the model is unloaded."""

    def __init__(self, flat, tensors, registered, owner=None):
        self.flat = flat
        self.tensors = tensors
        self.registered = registered
        self.span = (flat.data_ptr(), flat.data_ptr() + flat.numel(), registered)
        _blocks.append(self.span)
        self.finalizer = None
        if owner is not None:
            # unpin when the model is freed (e.g. another checkpoint was chosen)
            self.finalizer = weakref.finalize(owner, _unregister if registered else _forget, flat, self.span)
            _owned.append((weakref.ref(owner), self.finalizer, self.span))

    def nbytes(self):
        return self.flat.numel() if self.registered and self.flat is not None else 0

    def release(self):
        """Unlock the RAM and give the tensors that still use the buffer their own copy, so it can be freed."""
        if self.flat is None:
            return
        if self.finalizer is not None:
            self.finalizer.detach()
        if self.registered:
            _unregister(self.flat, self.span)
        elif self.span in _blocks:
            _blocks.remove(self.span)
        start, end, _ = self.span
        for t in self.tensors:
            if start <= t.untyped_storage().data_ptr() < end:
                t.data = t.data.clone()
        self.flat = None
        self.tensors = []


def _forget(flat, span):
    if span in _blocks:
        _blocks.remove(span)


def release_unused(owner, in_use):
    """Free the persistent buffers of `owner` that none of the tensors `in_use` points into any more: the matrices of
    LoRAs that were replaced, or layers that have been in VRAM since (they come back to RAM outside of the buffer)."""
    pointers = [t.untyped_storage().data_ptr() for t in in_use if t.device.type == 'cpu']
    for entry in list(_owned):
        ref, finalizer, (start, end, _) = entry
        if finalizer.alive and (ref() is not owner or any(start <= p < end for p in pointers)):
            continue
        _owned.remove(entry)
        finalizer()   # does nothing if the owner is gone already


def _cuda_ok(result):
    code = getattr(result, 'value', result)
    try:
        return int(code) == 0
    except Exception:
        return False


def pin_module_weights(modules, reserve_bytes, owner=None):
    """pin_tensors() for all RAM tensors of these layers (weights, biases, LoRA matrices)."""
    return pin_tensors([t for m in modules if getattr(m, 'weight', None) is not None for t in _transfer(m)],
                       reserve_bytes, owner)


def pin_tensors(candidates, reserve_bytes, owner=None):
    """Put these RAM tensors into one page-locked buffer if there is enough free RAM. Tensors already in a pinned
    buffer are skipped. Returns a PinnedBlock or None.
    owner: keep the buffer for the life of this object (persistent); None: call release() when unloading."""
    tensors, seen = [], set()
    for t in candidates:
        if isinstance(t, torch.Tensor) and t.device.type == 'cpu' and id(t) not in seen and not _in_block(t):
            seen.add(id(t))
            tensors.append(t)
    need = sum(_align(t.nelement() * t.element_size()) for t in tensors)
    if need == 0:
        return None
    from ldm_patched.modules.model_management import ram_available
    available = ram_available()
    if available - need < reserve_bytes:
        print(f'[Memory] Not enough free RAM to pin {need / 2 ** 20:.0f} MB of weights '
              f'({available / 2 ** 20:.0f} MB free); copying them without pinned memory (slower).')
        return None
    # one buffer: the tensors are moved into it one by one, so RAM use grows only by the biggest one
    flat = torch.empty(need, dtype=torch.uint8)
    offset = 0
    for t in tensors:
        view, offset = _view(flat, offset, t.data)
        view.copy_(t.data)
        t.data = view
    registered = False
    try:
        registered = _cuda_ok(torch.cuda.cudart().cudaHostRegister(flat.data_ptr(), flat.numel(), 0))
        if not registered:
            print('[Memory] Could not pin the RAM (cudaHostRegister failed); copying without pinned memory (slower).')
    except Exception as e:
        print(f'[Memory] Could not pin the RAM ({e}); copying without pinned memory (slower).')
    return PinnedBlock(flat, tensors, registered, owner)


def pinned_bytes(modules):
    """How many bytes of these layers' RAM tensors are in pinned buffers (for the log)."""
    total = 0
    for m in modules:
        if getattr(m, 'weight', None) is None:
            continue
        for t in _transfer(m):
            if t.device.type == 'cpu' and _in_block(t, registered_only=True):
                total += t.nelement() * t.element_size()
    return total
