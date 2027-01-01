"""Lightweight web server for Fooocus (replaces the old gradio UI).

Generation itself runs in modules.async_worker (a background thread that consumes
worker.async_tasks). This module only exposes it over HTTP:

    GET  /                       -> web/index.html
    GET  /api/options            -> lists (models, styles, ...) and default values
    POST /api/refresh            -> re-scan model / lora / vae folders
    GET  /api/device             -> graphics cards and the one in use
    POST /api/device             -> choose the graphics card and restart
    POST /api/generate           -> start a task, returns {"task_id": ...}
    GET  /api/tasks/{id}/events  -> Server-Sent Events: progress / results / finish
    POST /api/tasks/{id}/stop    -> stop the task
    POST /api/tasks/{id}/skip    -> skip the current image
    GET  /api/image?path=...     -> generated image file (outputs or temp folder only)
    POST /api/describe           -> image -> prompt (BLIP / WD14 tagger)
    POST /api/image-info         -> image size and recommended SDXL size
    POST /api/mask               -> generate an inpaint mask from an image (rembg / SAM)
    POST /api/metadata           -> read generation parameters from an image
    POST /api/parse-parameters   -> parameters pasted as JSON text
    POST /api/preset             -> parameters of a preset (downloads its models)
    POST /api/prompt_preview     -> the full prompt with styles, as the model gets it
    GET  /outputs/...            -> outputs folder (history log)

Images are sent from the browser as data URLs (base64) and converted to numpy arrays here.
"""

import asyncio
import base64
import io
import json
import os
import re
import sys
import threading
import time
import uuid
import webbrowser

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

import args_manager
import fooocus_version
import modules.async_worker as worker
import modules.config
import modules.constants as constants
import modules.flags as flags
from modules import device_choice
from modules.auth import auth_enabled, check_auth
from modules.sdxl_styles import legal_style_names
from modules.params_loader import metadata_to_params

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT, 'web')
STYLE_SAMPLES_DIR = os.path.join(ROOT, 'sdxl_styles', 'samples')

app = FastAPI(title=f'Fooocus {fooocus_version.full_version}', docs_url=None, redoc_url=None)

# task_id -> AsyncTask; finished tasks are kept a while so the page can re-read results
tasks: dict[str, worker.AsyncTask] = {}
tasks_lock = threading.Lock()
MAX_KEPT_TASKS = 20
INSTANCE = uuid.uuid4().hex   # lets the page notice that the program was restarted
_restarting = False


# ---------------------------------------------------------------- auth

_listen_public = args_manager.args.listen not in (None, '127.0.0.1', 'localhost')
_require_auth = auth_enabled and _listen_public


@app.middleware('http')
async def basic_auth(request: Request, call_next):
    if _require_auth:
        header = request.headers.get('authorization', '')
        ok = False
        if header.lower().startswith('basic '):
            try:
                user, _, password = base64.b64decode(header[6:]).decode('utf-8').partition(':')
                ok = check_auth(user, password)
            except Exception:
                ok = False
        if not ok:
            return Response(status_code=401, headers={'WWW-Authenticate': 'Basic realm="Fooocus"'})
    return await call_next(request)


# ---------------------------------------------------------------- helpers

def _strip_html(s: str) -> str:
    return re.sub(r'<[^>]+>', '', s).replace('  ', ' ').strip()


def _image_to_data_url(img: np.ndarray, fmt='JPEG', quality=85) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format=fmt, quality=quality)
    mime = 'image/jpeg' if fmt == 'JPEG' else 'image/png'
    return f'data:{mime};base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def _result_to_url(item) -> str | None:
    if isinstance(item, str) and os.path.isfile(item):
        return '/api/image?path=' + _quote(os.path.abspath(item))
    if isinstance(item, np.ndarray) and item.ndim == 3:
        return _image_to_data_url(item, fmt='PNG')
    return None


def _decode_image(data_url, mode='RGB') -> np.ndarray | None:
    """data:image/...;base64,... -> numpy uint8 array (H, W, 3)."""
    if not data_url:
        return None
    if not isinstance(data_url, str):
        raise ValueError('image must be a data URL string')
    b64 = data_url.split(',', 1)[1] if data_url.startswith('data:') else data_url
    img = Image.open(io.BytesIO(base64.b64decode(b64)))
    img.load()
    try:
        # phone photos are stored sideways with a rotation tag; the browser shows (and masks) them upright
        img = ImageOps.exif_transpose(img)
    except Exception as e:
        print(f'Could not read the rotation tag of an image: {e}')
    return np.array(img.convert(mode))


def _decode_pil(data_url) -> Image.Image:
    b64 = data_url.split(',', 1)[1] if data_url.startswith('data:') else data_url
    img = Image.open(io.BytesIO(base64.b64decode(b64)))
    img.load()
    return img


def _prepare_images(params: dict) -> dict:
    """Convert image fields of a generate request from data URLs to numpy arrays."""
    for key in ('uov_input_image', 'enhance_input_image', 'inpaint_mask_image_upload'):
        if key in params:
            params[key] = _decode_image(params[key])
    if 'inpaint_input_image' in params:
        v = params['inpaint_input_image']
        if v:
            image = _decode_image(v['image'])
            mask = _decode_image(v.get('mask')) if v.get('mask') else np.zeros_like(image)
            if mask.shape[:2] != image.shape[:2]:
                mask = np.array(Image.fromarray(mask).resize((image.shape[1], image.shape[0]), Image.NEAREST))
            params['inpaint_input_image'] = {'image': image, 'mask': mask}
        else:
            params['inpaint_input_image'] = None
    if 'cn_images' in params:
        params['cn_images'] = [[_decode_image(img), float(stop), float(weight), str(cn_type)]
                               for img, stop, weight, cn_type in params['cn_images'] if img]
    return params


def _sort_enhance_images(images, task):
    if not task.should_enhance or len(images) <= task.images_to_enhance_count:
        return images
    sorted_images = []
    walk_index = task.images_to_enhance_count
    for index, enhanced_img in enumerate(images[:task.images_to_enhance_count]):
        sorted_images.append(enhanced_img)
        if index not in task.enhance_stats:
            continue
        target_index = walk_index + task.enhance_stats[index]
        if walk_index < len(images) and target_index <= len(images):
            sorted_images += images[walk_index:target_index]
        walk_index += task.enhance_stats[index]
    return sorted_images


def _quote(s: str) -> str:
    from urllib.parse import quote
    return quote(s, safe='')


def _allowed_image_dirs() -> list[str]:
    return [os.path.abspath(modules.config.path_outputs), os.path.abspath(modules.config.temp_path)]


def _is_inside(path: str, folder: str) -> bool:
    try:
        return os.path.commonpath([path, folder]) == folder
    except ValueError:  # Windows: different drives
        return False


def _style_sample_name(style: str) -> str:
    return style.lower().replace(' ', '_') + '.jpg'


def _get_task(task_id: str) -> worker.AsyncTask:
    with tasks_lock:
        task = tasks.get(task_id)
    if task is None:
        raise HTTPException(404, 'Task not found')
    return task


# ---------------------------------------------------------------- API

def _worker_status() -> dict:
    alive = worker.worker_thread.is_alive()
    error = None
    if not alive:
        error = (worker.worker_error or 'Worker thread stopped').strip().splitlines()[-1]
    return {'ready': alive and worker.worker_ready.is_set(), 'alive': alive, 'error': error}


@app.get('/api/status')
def api_status():
    return {**_worker_status(), 'queue': len(worker.async_tasks), 'instance': INSTANCE,
            'history_link': None if args_manager.args.disable_image_log else _history_link()}


def _preset_models():
    """Base model of every preset and whether it is already downloaded (for the "no models yet" dialog)."""
    cfg = modules.config
    result = {}
    for name in cfg.available_presets:
        try:
            with open(os.path.join('presets', name + '.json'), encoding='utf-8') as f:
                model = json.load(f).get('default_model', 'None')
        except Exception:
            continue
        if model and model != 'None':
            result[name] = {'model': model, 'have': model in cfg.model_filenames}
    return result


@app.get('/api/options')
def api_options():
    cfg = modules.config
    defaults = worker.default_task_params()
    # keep only JSON-friendly defaults the UI uses
    defaults = {k: v for k, v in defaults.items() if isinstance(v, (str, int, float, bool, list)) or v is None}
    return {
        'version': fooocus_version.version,
        'fork': fooocus_version.fork,
        'preset': args_manager.args.preset,
        'defaults': defaults,
        'performance': flags.Performance.values(),
        'performance_steps': {p.value: p.steps() for p in flags.Performance},
        'aspect_ratios': [{'value': x, 'text': _strip_html(x)} for x in cfg.available_aspect_ratios_labels],
        'output_formats': flags.OutputFormat.list(),
        'styles': [
            {'name': s, 'sample': os.path.isfile(os.path.join(STYLE_SAMPLES_DIR, _style_sample_name(s)))}
            for s in legal_style_names
        ],
        'models': cfg.model_filenames,
        'refiners': ['None'] + cfg.model_filenames,
        'loras': ['None'] + cfg.lora_filenames,
        'vaes': [flags.default_vae] + cfg.vae_filenames,
        'samplers': flags.sampler_list,
        'schedulers': flags.scheduler_list,
        'refiner_swap_methods': ['joint', 'separate', 'vae'],
        'metadata_schemes': [x[1] for x in flags.metadata_scheme],
        'max_image_number': cfg.default_max_image_number,
        'max_lora_number': cfg.default_max_lora_number,
        'lora_weight_min': cfg.default_loras_min_weight,
        'lora_weight_max': cfg.default_loras_max_weight,
        'clip_skip_max': flags.clip_skip_max,
        'seed_max': constants.MAX_SEED,
        'image_log_disabled': args_manager.args.disable_image_log,
        'metadata_disabled': args_manager.args.disable_metadata,
        'status': _worker_status(),
        # panels
        'default_advanced_checkbox': cfg.default_advanced_checkbox,
        'default_image_prompt_checkbox': cfg.default_image_prompt_checkbox,
        'default_enhance_checkbox': cfg.default_enhance_checkbox,
        'default_developer_debug_mode': cfg.default_developer_debug_mode_checkbox,
        'restricted_performances': [p for p in flags.Performance.values() if flags.Performance.has_restricted_features(p)],
        # presets / history
        # 'initial' = back to the settings Fooocus started with; 'empty' (no model) is applied only automatically
        # on the first start, so it is not offered in the list
        'presets': ['initial'] + sorted(p for p in cfg.available_presets if p not in ('initial', 'empty')),
        'preset_models': _preset_models(),
        'history_link': None if args_manager.args.disable_image_log else _history_link(),
        'notification': _notification_file() is not None,
        # input image: upscale / variation
        'uov_list': flags.uov_list,
        # image prompt
        'ip_list': flags.ip_list,
        'ip_default_parameters': {k: list(v) for k, v in flags.default_parameters.items()},
        'controlnet_image_count': cfg.default_controlnet_image_count,
        'default_ip_advanced': cfg.default_image_prompt_advanced_checkbox,
        'default_ip': [
            {'type': cfg.default_ip_types[i + 1], 'stop': cfg.default_ip_stop_ats[i + 1],
             'weight': cfg.default_ip_weights[i + 1]}
            for i in range(cfg.default_controlnet_image_count)
        ],
        # inpaint
        'inpaint_options': flags.inpaint_options,
        'inpaint_option_default': flags.inpaint_option_default,
        'inpaint_option_detail': flags.inpaint_option_detail,
        'inpaint_option_modify': flags.inpaint_option_modify,
        'default_inpaint_method': cfg.default_inpaint_method,
        'inpaint_engine_versions': flags.inpaint_engine_versions,
        'default_inpaint_engine_version': cfg.default_inpaint_engine_version,
        'example_inpaint_prompts': [x[0] for x in cfg.example_inpaint_prompts],
        'inpaint_mask_models': flags.inpaint_mask_models,
        'default_inpaint_mask_model': cfg.default_inpaint_mask_model,
        'inpaint_mask_cloth_category': flags.inpaint_mask_cloth_category,
        'default_inpaint_mask_cloth_category': cfg.default_inpaint_mask_cloth_category,
        'inpaint_mask_sam_model': flags.inpaint_mask_sam_model,
        'default_inpaint_mask_sam_model': cfg.default_inpaint_mask_sam_model,
        'default_sam_max_detections': cfg.default_sam_max_detections,
        'example_enhance_detection_prompts': [x[0] for x in cfg.example_enhance_detection_prompts],
        # describe
        'describe_types': flags.describe_types,
        'default_describe_content_type': cfg.default_describe_content_type,
        'default_describe_apply_styles': cfg.default_describe_apply_prompts_checkbox,
        # enhance
        'enhance_tabs': cfg.default_enhance_tabs,
        'enhancement_uov_processing_order': flags.enhancement_uov_processing_order,
        'enhancement_uov_after': flags.enhancement_uov_after,
        'enhancement_uov_prompt_types': flags.enhancement_uov_prompt_types,
        'default_enhance_inpaint_mask_model': cfg.default_enhance_inpaint_mask_model,
        'input_image_tabs': [x.replace('_tab', '') for x in flags.input_image_tab_ids],
    }


def _history_link():
    from modules.private_logger import get_current_html_path
    html = get_current_html_path()
    rel = os.path.relpath(html, modules.config.path_outputs).replace(os.sep, '/')
    return '/outputs/' + rel


def _notification_file():
    for name in ('notification.ogg', 'notification.mp3'):
        f = os.path.join(ROOT, name)
        if os.path.isfile(f):
            return f
    return None


@app.post('/api/refresh')
def api_refresh():
    modules.config.update_files()
    return api_options()


@app.get('/api/device')
def api_device():
    import ldm_patched.modules.model_management as model_management
    name = 'CPU' if model_management.cpu_mode() else model_management.get_torch_device_name(model_management.get_torch_device())
    return {**device_choice.options(), 'name': re.sub(r'^cuda:\d+ | : native$', '', name)}


@app.post('/api/device')
def api_device_choose(body: dict):
    """Remember the graphics card and start the program again with it."""
    global _restarting
    device = body.get('device')
    o = device_choice.options()
    usable = {device_choice.AUTO, device_choice.CPU} | {c['id'] for c in o['cards'] if c['state'] != 'unsupported'}
    if o['locked_by']:
        raise HTTPException(400, f"The device is set by {o['locked_by']}. Start Fooocus without it to choose here.")
    if device not in usable:
        raise HTTPException(400, 'This device cannot be used.')
    with tasks_lock:
        if worker.async_tasks or any(t.processing for t in tasks.values()):
            raise HTTPException(409, 'An image is being generated. Wait until it is finished or press Stop.')
        device_choice.save(device)
        _restarting = o['can_restart']
    if _restarting:
        print('[Device] Restarting with the new choice ...')
        threading.Timer(0.7, device_choice.restart).start()   # after the answer has reached the page
    return {'restarting': _restarting}


@app.post('/api/generate')
async def api_generate(request: Request):
    import ldm_patched.modules.model_management as model_management

    if _restarting:
        raise HTTPException(503, 'Fooocus is restarting.')
    status = _worker_status()
    if not status['alive']:
        raise HTTPException(503, f"Generation worker crashed: {status['error']}. See the console window.")

    try:
        params = await request.json()
        assert isinstance(params, dict)
        params = _prepare_images(params)
        task = worker.AsyncTask(**params)
    except Exception as e:
        raise HTTPException(400, f'Bad parameters: {e}')
    if task.base_model_name not in modules.config.model_filenames:
        raise HTTPException(400, 'No base model selected. Choose a preset to download a model, or put an SDXL model '
                                 'into models/checkpoints and press "Refresh All Files" (see HELP).')

    with model_management.interrupt_processing_mutex:
        model_management.interrupt_processing = False

    task_id = uuid.uuid4().hex
    task.task_id = task_id
    task.created_at = time.time()
    with tasks_lock:
        tasks[task_id] = task
        if len(tasks) > MAX_KEPT_TASKS:
            for old_id in sorted(tasks, key=lambda k: tasks[k].created_at)[:len(tasks) - MAX_KEPT_TASKS]:
                if old_id != task_id:
                    tasks.pop(old_id, None)

    worker.async_tasks.append(task)
    return {'task_id': task_id, 'seed': str(task.seed),  # string: JS numbers lose precision above 2**53
            'queue_position': len(worker.async_tasks)}


@app.get('/api/tasks/{task_id}/events')
async def api_task_events(task_id: str, request: Request):
    task = _get_task(task_id)

    async def stream():
        start = time.perf_counter()
        yield _sse('progress', {'percentage': 1, 'title': 'Waiting for task to start ...'})
        while True:
            if await request.is_disconnected():
                return
            if not task.yields:
                if not worker.worker_thread.is_alive():
                    yield _sse('error', {'message': f"Generation worker crashed: {_worker_status()['error']}"})
                    return
                await asyncio.sleep(0.05)
                continue

            flag, product = task.yields.pop(0)

            if flag == 'preview':
                # skip outdated previews if a newer one is already queued
                if task.yields and task.yields[0][0] == 'preview':
                    continue
                percentage, title, image = product
                data = {'percentage': percentage, 'title': title}
                if isinstance(image, np.ndarray):
                    data['preview'] = _image_to_data_url(image)
                yield _sse('progress', data)

            elif flag == 'results':
                yield _sse('results', {'images': [u for u in map(_result_to_url, product) if u]})

            elif flag == 'finish':
                product = _sort_enhance_images(product, task)
                images = [u for u in map(_result_to_url, product) if u]
                yield _sse('finish', {'images': images, 'seconds': round(time.perf_counter() - start, 1)})
                return

    return StreamingResponse(stream(), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


def _sse(event: str, data: dict) -> str:
    return f'event: {event}\ndata: {json.dumps(data)}\n\n'


@app.post('/api/tasks/{task_id}/stop')
def api_task_stop(task_id: str):
    _get_task(task_id).stop()
    return {'ok': True}


@app.post('/api/tasks/{task_id}/skip')
def api_task_skip(task_id: str):
    _get_task(task_id).skip()
    return {'ok': True}


@app.get('/api/image')
def api_image(path: str):
    real = os.path.realpath(path)
    if not any(_is_inside(real, os.path.realpath(d)) for d in _allowed_image_dirs() if os.path.isdir(d)):
        raise HTTPException(403, 'Forbidden')
    if not os.path.isfile(real):
        raise HTTPException(404, 'Not found')
    return FileResponse(real)


@app.get('/api/style-sample/{name}')
def api_style_sample(name: str):
    file = os.path.join(STYLE_SAMPLES_DIR, _style_sample_name(name))
    if os.path.dirname(os.path.realpath(file)) != os.path.realpath(STYLE_SAMPLES_DIR) or not os.path.isfile(file):
        raise HTTPException(404, 'Not found')
    return FileResponse(file, headers={'Cache-Control': 'max-age=86400'})


async def _json(request: Request) -> dict:
    try:
        data = await request.json()
        assert isinstance(data, dict)
        return data
    except Exception:
        raise HTTPException(400, 'JSON object expected')


@app.post('/api/describe')
async def api_describe(request: Request):
    data = await _json(request)
    img = _decode_image(data.get('image'))
    if img is None:
        raise HTTPException(400, 'No image')
    methods = data.get('methods') or []

    def run():
        prompts, styles = [], set()
        if flags.describe_type_photo in methods:
            from extras.interrogate import default_interrogator as photo
            prompts.append(photo(img))
            styles.update(['Fooocus V2', 'Fooocus Enhance', 'Fooocus Sharp'])
        if flags.describe_type_anime in methods:
            from extras.wd14tagger import default_interrogator as anime
            prompts.append(anime(img))
            styles.update(['Fooocus V2', 'Fooocus Masterpiece'])
        return prompts, styles

    prompts, styles = await asyncio.to_thread(run)
    return {
        'prompt': ', '.join(prompts) if prompts else None,
        'styles': sorted(styles) if styles and data.get('apply_styles') else None,
    }


@app.post('/api/image-info')
async def api_image_info(request: Request):
    from modules.util import get_image_size_info
    data = await _json(request)
    img = _decode_image(data.get('image'))
    if img is None:
        raise HTTPException(400, 'No image')
    return {'info': get_image_size_info(img, flags.sdxl_aspect_ratios)}


@app.post('/api/mask')
async def api_mask(request: Request):
    from extras.inpaint_mask import generate_mask_from_image, SAMOptions
    data = await _json(request)
    img = _decode_image(data.get('image'))
    if img is None:
        raise HTTPException(400, 'No image')
    mask_model = data.get('mask_model', modules.config.default_inpaint_mask_model)
    extras, sam_options = {}, None
    if mask_model == 'u2net_cloth_seg':
        extras['cloth_category'] = data.get('cloth_category', modules.config.default_inpaint_mask_cloth_category)
    elif mask_model == 'sam':
        sam_options = SAMOptions(
            dino_prompt=data.get('dino_prompt', ''),
            dino_box_threshold=float(data.get('box_threshold', 0.3)),
            dino_text_threshold=float(data.get('text_threshold', 0.25)),
            dino_erode_or_dilate=int(data.get('dino_erode_or_dilate', 0)),
            dino_debug=bool(data.get('dino_debug', False)),
            max_detections=int(data.get('sam_max_detections', modules.config.default_sam_max_detections)),
            model_type=data.get('sam_model', modules.config.default_inpaint_mask_sam_model),
        )
    mask, dino_count, sam_count, sam_on_mask_count = await asyncio.to_thread(
        generate_mask_from_image, img, mask_model, extras, sam_options)
    if mask is None:
        raise HTTPException(500, 'Mask generation failed')
    if mask.ndim == 2:
        mask = np.stack([mask] * 3, axis=-1)
    return {'mask': _image_to_data_url(mask.astype(np.uint8), fmt='PNG'),
            'detections': {'dino': dino_count, 'sam': sam_count, 'sam_on_mask': sam_on_mask_count}}


@app.post('/api/metadata')
async def api_metadata(request: Request):
    import modules.meta_parser as meta_parser
    data = await _json(request)
    if not data.get('image'):
        raise HTTPException(400, 'No image')
    parameters, scheme = meta_parser.read_info_from_image(_decode_pil(data['image']))
    result = {'parameters': parameters,
              'metadata_scheme': scheme.value if isinstance(scheme, flags.MetadataScheme) else None,
              'params': {}, 'ui': {}}
    if parameters is not None:
        try:
            parsed = meta_parser.get_metadata_parser(scheme).to_json(parameters)
            result.update(metadata_to_params(parsed))
        except Exception as e:
            result['error'] = f'Could not parse metadata: {e}'
    return result


@app.post('/api/parse-parameters')
async def api_parse_parameters(request: Request):
    data = await _json(request)
    try:
        parsed = json.loads(data.get('text', ''))
        assert isinstance(parsed, dict)
    except Exception:
        raise HTTPException(400, 'Not a JSON object')
    return metadata_to_params(parsed)


def prompt_preview(data):
    """The prompt as the model gets it for the first image: translated, wildcards / arrays / inline LoRAs resolved,
    styles applied (the same steps as async_worker.process_prompt, without the Fooocus V2 words)."""
    import random
    from modules import translator
    from modules.sdxl_styles import apply_style, apply_arrays, get_random_style, fooocus_expansion, random_style_name
    from modules.util import apply_wildcards, parse_lora_references_from_prompt, remove_empty_str

    prompt = str(data.get('prompt') or '')
    negative = str(data.get('negative_prompt') or '')
    styles = [s for s in (data.get('style_selections') or []) if s in legal_style_names]
    translated_from = None
    if data.get('translate_prompts', False) and (translator.needs_translation(prompt) or translator.needs_translation(negative)):
        try:
            prompt, lang = translator.translate(prompt)
            negative = translator.translate(negative)[0]
            translated_from = lang
        except Exception as e:
            print(f'[Translator] Translation failed: {e}')

    prompts = remove_empty_str([p.strip() for p in prompt.splitlines()], default='')
    negatives = remove_empty_str([p.strip() for p in negative.splitlines()], default='')
    seed = str(data.get('seed', '')).strip()
    # the same random wildcards / Random Style as the first image when the seed is fixed
    rng = random.Random(int(seed) if seed.isdigit() else 0)
    task_prompt = apply_arrays(apply_wildcards(prompts[0], rng, 0, bool(data.get('read_wildcards_in_order'))), 0)
    loras, task_prompt = parse_lora_references_from_prompt(task_prompt, [], modules.config.default_max_lora_number,
                                                           lora_filenames=modules.config.lora_filenames)
    task_negative = apply_wildcards(negatives[0], rng, 0, False)

    positive, negative_parts, replaced = [], [], False
    for s in styles:
        if s == fooocus_expansion:
            continue
        if s == random_style_name:
            s = get_random_style(rng)
        p, n, has_placeholder = apply_style(s, positive=task_prompt)
        replaced = replaced or has_placeholder
        positive += p
        negative_parts += n
    if not replaced:
        positive = [task_prompt] + positive
    negative_parts.append(task_negative)
    positive = remove_empty_str(positive + prompts[1:], default=task_prompt)
    negative_parts = remove_empty_str(negative_parts + negatives[1:], default=task_negative)

    performance = data.get('performance_selection', '')
    return {
        'translated_from': translated_from,
        'prompt': prompt, 'negative_prompt': negative,
        'positive': ', '.join(positive), 'negative': ', '.join(negative_parts),
        'expansion': fooocus_expansion in styles and bool(task_prompt),
        'loras': [[name, weight] for name, weight in loras],
        'negative_ignored': float(data.get('fast_guidance') or 1) <= 1.0
                            if flags.Performance.has_restricted_features(performance)
                            else float(data.get('cfg_scale') or 4) <= 1.0,
        'performance': performance,
    }


@app.post('/api/prompt_preview')
async def api_prompt_preview(request: Request):
    data = await _json(request)
    return await asyncio.to_thread(prompt_preview, data)


@app.post('/api/preset')
async def api_preset(request: Request):
    import modules.meta_parser as meta_parser
    from modules.downloads import download_models
    data = await _json(request)
    name = data.get('name', 'initial')
    if name != 'initial' and name not in modules.config.available_presets:
        raise HTTPException(404, 'Unknown preset')

    def run():
        content = modules.config.try_get_preset_content(name) if name != 'initial' else {}
        prepared = meta_parser.parse_meta_from_preset(content)
        prepared['base_model'], prepared['checkpoint_downloads'] = download_models(
            prepared.get('base_model'), prepared.get('previous_default_models', []),
            prepared.get('checkpoint_downloads', {}), prepared.get('embeddings_downloads', {}),
            prepared.get('lora_downloads', {}), prepared.get('vae_downloads', {}))
        if prepared.get('prompt') == '':
            del prepared['prompt']
        modules.config.update_files()
        return prepared

    prepared = await asyncio.to_thread(run)
    result = metadata_to_params(prepared)
    result['options'] = api_options()
    return result


@app.get('/api/notification')
def api_notification():
    f = _notification_file()
    if f is None:
        raise HTTPException(404, 'No notification sound')
    return FileResponse(f)


@app.get('/')
def index():
    return FileResponse(os.path.join(WEB_DIR, 'index.html'), headers={'Cache-Control': 'no-cache'})


class WebFiles(StaticFiles):
    """The browser asks each time if a file has changed (cheap: ETag). Otherwise it can keep the page of the old version
    for days after an update."""
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers['Cache-Control'] = 'no-cache'
        return response


app.mount('/static', WebFiles(directory=WEB_DIR), name='static')

if not args_manager.args.disable_image_log:
    os.makedirs(modules.config.path_outputs, exist_ok=True)
    app.mount('/outputs', StaticFiles(directory=modules.config.path_outputs, html=True), name='outputs')


# ---------------------------------------------------------------- run

def _open_browser(url):
    """Open the interface in the default browser with the system TEMP / TMP folders. run.bat / run.sh point TEMP
    to Fooocus' own .cache/temp; a browser started from here would otherwise keep its temp files there."""
    env = dict(os.environ)
    for key in ('TEMP', 'TMP', 'TMPDIR'):
        original = os.environ.get('FOOOCUS_SYSTEM_' + key)
        if original is not None:
            if original:
                env[key] = original
            else:
                env.pop(key, None)
    try:
        if os.name == 'nt':
            import subprocess
            subprocess.Popen(['cmd', '/c', 'start', '', url], env=env, creationflags=0x08000000)  # CREATE_NO_WINDOW
            return
        import shutil
        import subprocess
        opener = 'open' if sys.platform == 'darwin' else 'xdg-open'
        if shutil.which(opener):
            # a child process with its own environment: os.environ of the running server is not touched
            subprocess.Popen([opener, url], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            webbrowser.open(url)
    except Exception as e:
        print(f'Could not open the browser ({e}). Open {url} yourself.')


def run():
    host = args_manager.args.listen or '127.0.0.1'
    port = args_manager.args.port
    browse_host = '127.0.0.1' if host in ('0.0.0.0', '::') else host
    url = f'http://{browse_host}:{port}'

    if _listen_public and not auth_enabled:
        print(f'[Warning] Listening on {host} without authentication. '
              f'Create {constants.AUTH_FILENAME} (see auth-example.json) to protect the server.')

    print(f'App started successfully. Open {url}')
    if args_manager.args.in_browser and not os.environ.get(device_choice.RESTARTED):   # else the page is already open
        threading.Timer(1.5, lambda: _open_browser(url)).start()

    uvicorn.run(app, host=host, port=port, log_level='warning')
