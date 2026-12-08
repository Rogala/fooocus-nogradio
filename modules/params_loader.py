"""Convert Fooocus metadata / pasted parameters / presets into task parameters.

Replaces the old gradio-only `load_parameter_button_click`. Input keys are the
metadata keys written by Fooocus (e.g. 'guidance_scale', 'base_model',
'lora_combined_1') or their human readable fallbacks ('Guidance Scale', ...).

Returns {'params': {...AsyncTask params...}, 'ui': {...UI-only values...}};
values that are missing or invalid are simply left out.
"""

import ast

import modules.config
import modules.flags as flags
from modules.flags import Performance, Steps


def _get(src, key, fallback):
    return src.get(key, src.get(fallback))


def _literal(value):
    if isinstance(value, (list, tuple)):
        return value
    return ast.literal_eval(str(value))


def metadata_to_params(src: dict) -> dict:
    params, ui = {}, {}

    def try_set(fn):
        try:
            fn()
        except Exception:
            pass

    def image_number():
        h = _get(src, 'image_number', 'Image Number')
        params['image_number'] = min(int(h), modules.config.default_max_image_number)

    def text(key, fallback, target):
        h = _get(src, key, fallback)
        if isinstance(h, str):
            params[target] = h

    def number(key, fallback, target, cast=float):
        h = _get(src, key, fallback)
        if h is not None:
            params[target] = cast(h)

    try_set(image_number)
    text('prompt', 'Prompt', 'prompt')
    text('negative_prompt', 'Negative Prompt', 'negative_prompt')

    def styles():
        h = _literal(_get(src, 'styles', 'Styles'))
        assert isinstance(h, (list, tuple))
        params['style_selections'] = [str(x) for x in h]
    try_set(styles)

    performance = _get(src, 'performance', 'Performance')
    if isinstance(performance, str) and performance in Performance.values():
        params['performance_selection'] = performance
    else:
        performance = None

    def steps():
        h = int(_get(src, 'steps', 'Steps'))
        perf_name = str(src.get('performance', '')).replace(' ', '_').replace('-', '_').casefold()
        matches = [k for k in Steps.keys() if k.casefold() == perf_name and Steps[k] == h]
        params['overwrite_step'] = -1 if matches else h
    try_set(steps)

    try_set(lambda: number('overwrite_switch', 'Overwrite Switch', 'overwrite_switch'))

    def resolution():
        width, height = _literal(_get(src, 'resolution', 'Resolution'))
        formatted = modules.config.add_ratio(f'{width}*{height}')
        if formatted in modules.config.available_aspect_ratios_labels:
            params['aspect_ratios_selection'] = formatted
            params['overwrite_width'] = -1
            params['overwrite_height'] = -1
        else:
            params['overwrite_width'] = int(width)
            params['overwrite_height'] = int(height)
    try_set(resolution)

    try_set(lambda: number('guidance_scale', 'Guidance Scale', 'cfg_scale'))
    try_set(lambda: number('sharpness', 'Sharpness', 'sharpness'))

    def adm():
        p, n, e = _literal(_get(src, 'adm_guidance', 'ADM Guidance'))
        params['adm_scaler_positive'] = float(p)
        params['adm_scaler_negative'] = float(n)
        params['adm_scaler_end'] = float(e)
    try_set(adm)

    text('refiner_swap_method', 'Refiner Swap Method', 'refiner_swap_method')
    try_set(lambda: number('adaptive_cfg', 'CFG Mimicking from TSNR', 'adaptive_cfg'))
    try_set(lambda: number('clip_skip', 'CLIP Skip', 'clip_skip', int))
    text('base_model', 'Base Model', 'base_model_name')
    text('refiner_model', 'Refiner Model', 'refiner_model_name')
    try_set(lambda: number('refiner_switch', 'Refiner Switch', 'refiner_switch'))
    text('sampler', 'Sampler', 'sampler_name')
    text('scheduler', 'Scheduler', 'scheduler_name')
    text('vae', 'VAE', 'vae_name')

    def seed():
        params['seed'] = str(int(_get(src, 'seed', 'Seed')))  # string: JS numbers lose precision
        ui['seed_random'] = False
    try_set(seed)

    engine = _get(src, 'inpaint_engine_version', 'Inpaint Engine Version')
    if isinstance(engine, str) and engine in flags.inpaint_engine_versions:
        params['inpaint_engine'] = engine

    method = _get(src, 'inpaint_method', 'Inpaint Mode')
    if isinstance(method, str) and method in flags.inpaint_options:
        ui['inpaint_mode'] = method

    def freeu():
        b1, b2, s1, s2 = _literal(_get(src, 'freeu', 'FreeU'))
        params.update(freeu_enabled=True, freeu_b1=float(b1), freeu_b2=float(b2),
                      freeu_s1=float(s1), freeu_s2=float(s2))
    try:
        freeu()
    except Exception:
        params['freeu_enabled'] = False

    # LoRAs; skip the performance LoRA, it is added automatically by the performance mode
    performance_filename = Performance(performance).lora_filename() if performance else None
    loras = []
    any_lora = False
    for i in range(modules.config.default_max_lora_number):
        entry = [True, 'None', 1.0]
        try:
            parts = str(_get(src, f'lora_combined_{i + 1}', f'LoRA {i + 1}')).split(' : ')
            if len(parts) == 3:
                enabled, name, weight = parts[0] == 'True', parts[1], parts[2]
            else:
                enabled, name, weight = True, parts[0], parts[1]
            if name != performance_filename:
                entry = [enabled, name, float(weight)]
                any_lora = True
        except Exception:
            pass
        loras.append(entry)
    if any_lora or any(k.startswith('lora_combined_') for k in src):
        params['loras'] = loras

    return {'params': params, 'ui': ui}
