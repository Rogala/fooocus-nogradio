'use strict';

const $ = (id) => document.getElementById(id);
const STORAGE_KEY = 'fooocus.settings.v2';

let O = null;                 // options from /api/options
const F = {};                 // field registry: id -> {get, set, el, spec, setEnabled}
let selectedStyles = [];
let currentTaskId = null;
let startingTask = false;   // from Generate until the server returns the task id
let userStopped = false;      // Stop was pressed for the current task
let eventSource = null;
let currentInputTab = 'uov';
let inpaintEngineState = null; // engine version loaded from metadata/preset (old 'inpaint_engine_state')

// ================================================================ helpers

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') el.className = v;
    else if (k === 'text') el.textContent = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) el.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children) if (c !== null && c !== undefined) el.append(c);
  return el;
}

function showError(msg) {
  $('error').textContent = msg || '';
  $('error').hidden = !msg;
}

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!res.ok) {
    const b = await res.json().catch(() => ({}));
    throw new Error(b.detail || ('Error ' + res.status));
  }
  return res.json();
}

function fileToDataURL(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = reject;
    r.readAsDataURL(file);
  });
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

// ================================================================ generic fields

let fieldGroups = 0;

/**
 * spec: {id, label, type, options, min, max, step, info, param (default true), value, digits}
 * types: range, number, check, select, radio, checks, text, textarea
 */
function field(container, spec) {
  const id = spec.id;
  const wrap = h('div', { class: 'field field-' + spec.type + (spec.class ? ' ' + spec.class : '') });
  let get, set, inputs = [];

  if (spec.type === 'check') {
    const input = h('input', { type: 'checkbox', id: 'f_' + id });
    wrap.append(h('label', { class: 'check' }, input, ' ' + spec.label));
    get = () => input.checked;
    set = (v) => { input.checked = !!v; };
    inputs = [input];
  } else {
    const out = spec.type === 'range' ? h('b') : null;
    wrap.append(h('label', { for: 'f_' + id }, spec.label, out ? ': ' : '', out));
    if (spec.type === 'range') {
      const input = h('input', { type: 'range', id: 'f_' + id, min: spec.min, max: spec.max, step: spec.step });
      const digits = spec.digits ?? (String(spec.step).split('.')[1] || '').length;
      const show = () => { out.textContent = Number(input.value).toFixed(digits); };
      input.addEventListener('input', show);
      wrap.append(input);
      get = () => Number(input.value);
      set = (v) => { input.value = v; show(); };
      inputs = [input];
    } else if (spec.type === 'number') {
      const input = h('input', { type: 'number', id: 'f_' + id, min: spec.min, max: spec.max, step: spec.step ?? 1 });
      wrap.append(input);
      get = () => Number(input.value);
      set = (v) => { input.value = v; };
      inputs = [input];
    } else if (spec.type === 'select') {
      const input = h('select', { id: 'f_' + id });
      wrap.append(input);
      const fill = (opts) => {
        const cur = input.value;
        input.innerHTML = '';
        for (const o of opts) {
          const [value, text] = typeof o === 'string' ? [o, o] : [o.value, o.text];
          input.append(h('option', { value, text }));
        }
        if ([...input.options].some(o => o.value === cur)) input.value = cur;
      };
      fill(spec.options || []);
      get = () => input.value;
      set = (v) => { if ([...input.options].some(o => o.value === String(v))) input.value = v; };
      wrap.setOptions = fill;
      inputs = [input];
    } else if (spec.type === 'radio' || spec.type === 'checks') {
      const group = h('div', { class: 'radio-group' });
      const multi = spec.type === 'checks';
      const name = 'f_' + (id ?? 'group' + ++fieldGroups);   // radio buttons with the same name switch each other off
      for (const o of spec.options) {
        const [value, text] = typeof o === 'string' ? [o, o] : [o.value, o.text];
        const input = h('input', { type: multi ? 'checkbox' : 'radio', name, value });
        group.append(h('label', {}, input, h('span', { text }), typeof o === 'object' && o.sub ? h('small', { text: o.sub }) : null));
        inputs.push(input);
      }
      wrap.append(group);
      get = () => multi ? inputs.filter(i => i.checked).map(i => i.value) : (inputs.find(i => i.checked) || {}).value;
      set = (v) => {
        const vals = multi ? (v || []) : [v];
        inputs.forEach(i => { i.checked = vals.includes(i.value); });
      };
    } else if (spec.type === 'text' || spec.type === 'textarea') {
      const input = spec.type === 'text'
        ? h('input', { type: 'text', id: 'f_' + id, placeholder: spec.placeholder || '' })
        : h('textarea', { id: 'f_' + id, rows: spec.rows || 2, placeholder: spec.placeholder || '' });
      wrap.append(input);
      get = () => input.value;
      set = (v) => { input.value = v ?? ''; };
      inputs = [input];
    }
  }
  if (spec.info) wrap.append(h('div', { class: 'info', text: spec.info }));

  const f = {
    el: wrap, spec, get, set, inputs,
    setEnabled(on) { inputs.forEach(i => { i.disabled = !on; }); wrap.classList.toggle('disabled', !on); },
    setVisible(on) { wrap.hidden = !on; },
    onChange(fn) { inputs.forEach(i => i.addEventListener('change', fn)); return f; },
  };
  if (spec.value !== undefined) set(spec.value);
  container.append(wrap);
  if (id) F[id] = f;
  return f;
}

function fields(container, specs) { return specs.map(s => field(container, s)); }

// ================================================================ image input

class ImageInput {
  constructor(container, { label = 'Drop image here or click to upload', onChange, height } = {}) {
    this.dataURL = null;
    this.onChange = onChange;
    this.file = h('input', { type: 'file', accept: 'image/*', hidden: true });
    this.img = h('img', { alt: '', hidden: true });
    this.hint = h('div', { class: 'drop-hint', text: label });
    this.clearBtn = h('button', { class: 'clear-btn', title: 'Remove image', hidden: true, text: '✕' });
    this.box = h('div', { class: 'image-input', tabindex: 0 }, this.hint, this.img, this.clearBtn, this.file);
    if (height) this.box.style.height = height + 'px';
    container.append(this.box);

    this.box.addEventListener('click', (e) => { if (e.target !== this.clearBtn) this.file.click(); });
    this.file.addEventListener('change', () => this.file.files[0] && this.loadFile(this.file.files[0]));
    this.clearBtn.addEventListener('click', (e) => { e.stopPropagation(); this.set(null); });
    this.box.addEventListener('dragover', (e) => { e.preventDefault(); this.box.classList.add('drag'); });
    this.box.addEventListener('dragleave', () => this.box.classList.remove('drag'));
    this.box.addEventListener('drop', async (e) => {
      e.preventDefault(); this.box.classList.remove('drag');
      const file = e.dataTransfer.files[0];
      if (file) return this.loadFile(file);
      const url = e.dataTransfer.getData('text/uri-list') || e.dataTransfer.getData('text/plain');
      if (url) this.loadURL(url);
    });
    this.box.addEventListener('paste', (e) => {
      const item = [...e.clipboardData.items].find(i => i.type.startsWith('image/'));
      if (item) this.loadFile(item.getAsFile());
    });
  }

  async loadFile(file) { this.set(await fileToDataURL(file), file); }

  async loadURL(url) {
    // images dragged from the gallery
    const blob = await (await fetch(url)).blob();
    this.set(await fileToDataURL(blob), blob);
  }

  set(dataURL, file) {
    this.dataURL = dataURL;
    this.file.value = '';
    this.img.hidden = !dataURL;
    this.hint.hidden = !!dataURL;
    this.clearBtn.hidden = !dataURL;
    if (dataURL) this.img.src = dataURL; else this.img.removeAttribute('src');
    if (this.onChange) this.onChange(dataURL, file);
  }

  get() { return this.dataURL; }
}

// ================================================================ mask painter

class MaskPainter {
  /** Image with a white brush layer on top; used for inpaint and for the mask upload. */
  constructor(container, { label = 'Drop image here or click to upload', onImage } = {}) {
    this.onImage = onImage;
    this.base = null;          // HTMLImageElement (natural size)
    this.baseDataURL = null;
    this.history = [];

    this.file = h('input', { type: 'file', accept: 'image/*', hidden: true });
    this.hint = h('div', { class: 'drop-hint', text: label });
    this.view = h('canvas', { class: 'paint-base' });
    this.strokes = h('canvas', { class: 'paint-strokes' });
    this.cursor = h('div', { class: 'brush-cursor', hidden: true });
    this.stage = h('div', { class: 'paint-stage', hidden: true }, this.view, this.strokes, this.cursor);
    this.box = h('div', { class: 'image-input painter', tabindex: 0 }, this.hint, this.stage, this.file);

    this.size = h('input', { type: 'range', min: 4, max: 200, step: 1, value: 40 });
    this.mode = 'draw';
    const btn = (text, title, fn) => h('button', { type: 'button', title, text, onclick: fn });
    this.drawBtn = btn('🖌 Brush', 'Paint the area to change', () => this.setMode('draw'));
    this.eraseBtn = btn('🧽 Eraser', 'Erase painted area', () => this.setMode('erase'));
    this.toolbar = h('div', { class: 'paint-toolbar', hidden: true },
      this.drawBtn, this.eraseBtn,
      h('label', { class: 'inline' }, 'Size ', this.size),
      btn('↶ Undo', 'Undo last stroke', () => this.undo()),
      btn('Clear mask', 'Remove all painted areas', () => this.clearStrokes()),
      btn('✕ Image', 'Remove the image', () => this.setImage(null)));
    container.append(this.box, this.toolbar);
    this.setMode('draw');

    this.box.addEventListener('click', () => { if (!this.base) this.file.click(); });
    this.file.addEventListener('change', async () => {
      if (this.file.files[0]) this.setImage(await fileToDataURL(this.file.files[0]));
      this.file.value = '';
    });
    this.box.addEventListener('dragover', (e) => { e.preventDefault(); this.box.classList.add('drag'); });
    this.box.addEventListener('dragleave', () => this.box.classList.remove('drag'));
    this.box.addEventListener('drop', async (e) => {
      e.preventDefault(); this.box.classList.remove('drag');
      const file = e.dataTransfer.files[0];
      if (file) return this.setImage(await fileToDataURL(file));
      const url = e.dataTransfer.getData('text/uri-list') || e.dataTransfer.getData('text/plain');
      if (url) this.setImage(await fileToDataURL(await (await fetch(url)).blob()));
    });
    this.box.addEventListener('paste', async (e) => {
      const item = [...e.clipboardData.items].find(i => i.type.startsWith('image/'));
      if (item) this.setImage(await fileToDataURL(item.getAsFile()));
    });

    let drawing = false, last = null;
    const pos = (e) => {
      const r = this.strokes.getBoundingClientRect();
      return { x: (e.clientX - r.left) * this.strokes.width / r.width, y: (e.clientY - r.top) * this.strokes.height / r.height, r };
    };
    const brushPx = () => Number(this.size.value) * this.strokes.width / Math.max(1, this.strokes.getBoundingClientRect().width);
    this.strokes.addEventListener('pointerdown', (e) => {
      if (!this.base) return;
      drawing = true;
      this.strokes.setPointerCapture(e.pointerId);
      this.history.push(this.strokes.getContext('2d').getImageData(0, 0, this.strokes.width, this.strokes.height));
      if (this.history.length > 20) this.history.shift();
      last = pos(e);
      this.line(last, last, brushPx());
    });
    this.strokes.addEventListener('pointermove', (e) => {
      const p = pos(e);
      const s = Number(this.size.value);
      this.cursor.hidden = false;
      this.cursor.style.width = this.cursor.style.height = s + 'px';
      this.cursor.style.left = (e.clientX - p.r.left - s / 2) + 'px';
      this.cursor.style.top = (e.clientY - p.r.top - s / 2) + 'px';
      if (!drawing) return;
      this.line(last, p, brushPx());
      last = p;
    });
    const stop = () => { drawing = false; };
    this.strokes.addEventListener('pointerup', stop);
    this.strokes.addEventListener('pointercancel', stop);
    this.strokes.addEventListener('pointerleave', () => { this.cursor.hidden = true; });
  }

  setMode(m) {
    this.mode = m;
    this.drawBtn.classList.toggle('active', m === 'draw');
    this.eraseBtn.classList.toggle('active', m === 'erase');
  }

  line(a, b, width) {
    const ctx = this.strokes.getContext('2d');
    ctx.globalCompositeOperation = this.mode === 'erase' ? 'destination-out' : 'source-over';
    ctx.strokeStyle = '#fff';
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x + 0.01, b.y);
    ctx.stroke();
  }

  undo() {
    const prev = this.history.pop();
    if (prev) this.strokes.getContext('2d').putImageData(prev, 0, 0);
  }

  clearStrokes() {
    this.strokes.getContext('2d').clearRect(0, 0, this.strokes.width, this.strokes.height);
    this.history = [];
  }

  async setImage(dataURL, { keepStrokes = false } = {}) {
    this.baseDataURL = dataURL;
    this.history = [];
    if (!dataURL) {
      this.base = null;
      this.stage.hidden = true; this.toolbar.hidden = true; this.hint.hidden = false;
      if (this.onImage) this.onImage(null);
      return;
    }
    const img = await loadImage(dataURL);
    const sameSize = this.base && this.base.naturalWidth === img.naturalWidth && this.base.naturalHeight === img.naturalHeight;
    this.base = img;
    this.view.width = img.naturalWidth; this.view.height = img.naturalHeight;
    this.view.getContext('2d').drawImage(img, 0, 0);
    if (!(keepStrokes && sameSize)) {
      this.strokes.width = img.naturalWidth; this.strokes.height = img.naturalHeight;
    }
    this.stage.hidden = false; this.toolbar.hidden = false; this.hint.hidden = true;
    if (this.onImage) this.onImage(dataURL);
  }

  hasStrokes() {
    if (!this.base) return false;
    const d = this.strokes.getContext('2d').getImageData(0, 0, this.strokes.width, this.strokes.height).data;
    for (let i = 3; i < d.length; i += 4) if (d[i] > 0) return true;
    return false;
  }

  /** White painted area on black, at image resolution. */
  maskDataURL() {
    const c = h('canvas'); c.width = this.strokes.width; c.height = this.strokes.height;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, c.width, c.height);
    ctx.drawImage(this.strokes, 0, 0);
    return c.toDataURL('image/png');
  }

  /** Base image with the painted strokes merged in (for the mask upload canvas). */
  compositeDataURL() {
    const c = h('canvas'); c.width = this.view.width; c.height = this.view.height;
    const ctx = c.getContext('2d');
    ctx.drawImage(this.view, 0, 0);
    ctx.globalCompositeOperation = 'lighten';
    ctx.drawImage(this.strokes, 0, 0);
    return c.toDataURL('image/png');
  }
}

// ================================================================ tabs

function setupTabs(nav, panesRoot, onSelect, initial) {
  const buttons = [...nav.querySelectorAll('button[data-tab]')];
  const select = (name) => {
    buttons.forEach(b => b.classList.toggle('active', b.dataset.tab === name));
    panesRoot.querySelectorAll(':scope > [data-pane]').forEach(p => { p.hidden = p.dataset.pane !== name; });
    if (onSelect) onSelect(name);
  };
  buttons.forEach(b => b.addEventListener('click', () => select(b.dataset.tab)));
  select(initial || buttons[0].dataset.tab);
  return select;
}

// ================================================================ build UI

const UI = {};   // non-param components

function presetOptions() {
  return O.presets.map(p => p === 'initial' ? { value: 'initial', text: '— start settings —' } : p);
}

function buildSettings() {
  const c = $('setting-fields');
  field(c, {
    id: 'preset', label: 'Preset', type: 'select', options: presetOptions(), param: false,
    info: '"— start settings —" returns to the settings Fooocus started with. A preset downloads its model if it is missing.',
  });
  field(c, {
    id: 'performance_selection', label: 'Performance', type: 'radio', class: 'performance-buttons',
    options: O.performance.map(v => ({ value: v, text: v, sub: O.performance_steps[v] ? `${O.performance_steps[v]} steps` : '' })),
  });
  field(c, {
    id: 'fast_guidance', label: 'Style strength in fast modes (Guidance)', type: 'range', min: 1, max: 3, step: 0.1,
    info: 'Lightning, Hyper-SD and Extreme Speed. 1.0 = fastest, but the negative prompt is not used and styles work only half. 1.5 (default) makes styles and the negative prompt work, up to ~2× the time. Above 2 images get overcooked; Extreme Speed may show artifacts at 2.',
  });
  field(c, {
    id: 'quick_test', label: 'Quick test 512×512', type: 'check', param: false,
    info: 'About 4 times faster than 1024×1024, for trying prompts and styles. SDXL is made for ~1 megapixel, so details are worse.',
  });
  field(c, { id: 'aspect_ratios_selection', label: 'Aspect Ratios (width × height)', type: 'select', options: O.aspect_ratios });
  field(c, { id: 'image_number', label: 'Image Number', type: 'range', min: 1, max: O.max_image_number, step: 1 });
  field(c, { id: 'output_format', label: 'Output Format', type: 'radio', options: O.output_formats });
  field(c, { id: 'negative_prompt', label: 'Negative Prompt', type: 'textarea', placeholder: 'Describing what you do not want to see.' });
  field(c, {
    id: 'translate_prompts', label: 'Translate prompts to English', type: 'check',
    info: 'SDXL understands only English. Prompts in other languages are translated by a local model (downloaded once per language, 300-500 MB, then works offline).',
  });

  F.fast_guidance.onChange(updatePerformanceRestrictions);
  F.quick_test.onChange(() => F.aspect_ratios_selection.setEnabled(!F.quick_test.get()));
  F.preset.set(O.preset || 'initial');
  F.preset.onChange(() => applyPreset(F.preset.get()));
  F.performance_selection.onChange(updatePerformanceRestrictions);
  $('seed_random').addEventListener('change', () => { $('seed').hidden = $('seed_random').checked; });
}

function buildModels() {
  const c = $('model-fields');
  field(c, { id: 'base_model_name', label: 'Base Model (SDXL only)', type: 'select', options: O.models });
  field(c, { id: 'refiner_model_name', label: 'Refiner (SDXL or SD 1.5)', type: 'select', options: O.refiners });
  field(c, {
    id: 'refiner_switch', label: 'Refiner Switch At', type: 'range', min: 0.1, max: 1, step: 0.0001, digits: 3,
    info: 'Use 0.4 for SD1.5 realistic models; or 0.667 for SD1.5 anime models; or 0.8 for XL-refiners; or any value for switching two SDXL models.',
  });
  F.refiner_model_name.onChange(() => F.refiner_switch.setVisible(F.refiner_model_name.get() !== 'None'));

  const box = $('loras');
  UI.loras = [];
  for (let i = 0; i < O.max_lora_number; i++) {
    const row = h('div', { class: 'lora' });
    box.append(row);
    const en = field(row, { id: null, label: 'Enable', type: 'check', param: false });
    const name = field(row, { id: null, label: `LoRA ${i + 1}`, type: 'select', options: O.loras, param: false });
    const w = field(row, { id: null, label: 'Weight', type: 'range', min: O.lora_weight_min, max: O.lora_weight_max, step: 0.01, param: false });
    UI.loras.push({ en, name, w });
  }
  $('refresh').addEventListener('click', refreshFiles);
}

function buildAdvanced() {
  fields($('advanced-fields'), [
    { id: 'cfg_scale', label: 'Guidance Scale', type: 'range', min: 1, max: 30, step: 0.01, info: 'Higher value means style is cleaner, vivider, and more artistic.' },
    { id: 'sharpness', label: 'Image Sharpness', type: 'range', min: 0, max: 30, step: 0.001, digits: 2, info: 'Higher value means image and texture are sharper.' },
  ]);
  $('dev_mode').addEventListener('change', () => { $('dev-tools').hidden = !$('dev_mode').checked; });

  fields($('debug-fields'), [
    { id: 'adm_scaler_positive', label: 'Positive ADM Guidance Scaler', type: 'range', min: 0.1, max: 3, step: 0.001, info: 'The scaler multiplied to positive ADM (use 1.0 to disable).' },
    { id: 'adm_scaler_negative', label: 'Negative ADM Guidance Scaler', type: 'range', min: 0.1, max: 3, step: 0.001, info: 'The scaler multiplied to negative ADM (use 1.0 to disable).' },
    { id: 'adm_scaler_end', label: 'ADM Guidance End At Step', type: 'range', min: 0, max: 1, step: 0.001, info: 'When to end the guidance from positive/negative ADM.' },
    { id: 'refiner_swap_method', label: 'Refiner swap method', type: 'select', options: O.refiner_swap_methods },
    { id: 'adaptive_cfg', label: 'CFG Mimicking from TSNR', type: 'range', min: 1, max: 30, step: 0.01, info: "Enabling Fooocus's implementation of CFG mimicking for TSNR (effective when real CFG > mimicked CFG)." },
    { id: 'clip_skip', label: 'CLIP Skip', type: 'range', min: 1, max: O.clip_skip_max, step: 1, info: 'Bypass CLIP layers to avoid overfitting (use 1 to not skip any layers, 2 is recommended).' },
    { id: 'sampler_name', label: 'Sampler', type: 'select', options: O.samplers },
    { id: 'scheduler_name', label: 'Scheduler', type: 'select', options: O.schedulers },
    { id: 'vae_name', label: 'VAE', type: 'select', options: O.vaes },
    { id: 'generate_image_grid', label: 'Generate Image Grid for Each Batch', type: 'check' },
    { id: 'overwrite_step', label: 'Forced Overwrite of Sampling Step', type: 'range', min: -1, max: 200, step: 1, info: 'Set as -1 to disable. For developer debugging.' },
    { id: 'overwrite_switch', label: 'Forced Overwrite of Refiner Switch Step', type: 'range', min: -1, max: 200, step: 1, info: 'Set as -1 to disable. For developer debugging.' },
    { id: 'overwrite_width', label: 'Forced Overwrite of Generating Width', type: 'range', min: -1, max: 2048, step: 1, info: 'Set as -1 to disable. Results will be worse for non-standard numbers that SDXL is not trained on.' },
    { id: 'overwrite_height', label: 'Forced Overwrite of Generating Height', type: 'range', min: -1, max: 2048, step: 1, info: 'Set as -1 to disable.' },
    { id: 'overwrite_vary_strength', label: 'Forced Overwrite of Denoising Strength of "Vary"', type: 'range', min: -1, max: 1, step: 0.001, info: 'Set as negative number to disable.' },
    { id: 'overwrite_upscale_strength', label: 'Forced Overwrite of Denoising Strength of "Upscale"', type: 'range', min: -1, max: 1, step: 0.001, info: 'Set as negative number to disable.' },
    { id: 'disable_preview', label: 'Disable Preview', type: 'check', info: 'Disable preview during generation.' },
    { id: 'disable_intermediate_results', label: 'Disable Intermediate Results', type: 'check', info: 'Disable intermediate results during generation, only show final gallery.' },
    { id: 'disable_seed_increment', label: 'Disable seed increment', type: 'check', info: 'Disable automatic seed increment when image number is > 1.' },
    { id: 'read_wildcards_in_order', label: 'Read wildcards in order', type: 'check' },
    { id: 'black_out_nsfw', label: 'Black Out NSFW', type: 'check', info: 'Use black image if NSFW is detected.' },
  ]);
  if (!O.image_log_disabled) {
    field($('debug-fields'), { id: 'save_final_enhanced_image_only', label: 'Save only final enhanced image', type: 'check' });
  }
  if (!O.metadata_disabled) {
    fields($('debug-fields'), [
      { id: 'save_metadata_to_images', label: 'Save Metadata to Images', type: 'check', info: 'Adds parameters to generated images allowing manual regeneration.' },
      { id: 'metadata_scheme', label: 'Metadata Scheme', type: 'radio', options: O.metadata_schemes, info: 'Image Prompt parameters are not included. Use png and a1111 for compatibility with Civitai.' },
    ]);
    F.save_metadata_to_images.onChange(() => F.metadata_scheme.setVisible(F.save_metadata_to_images.get()));
  }
  F.black_out_nsfw.onChange(() => {
    if (F.black_out_nsfw.get()) F.disable_preview.set(true);
    F.disable_preview.setEnabled(!F.black_out_nsfw.get());
  });

  fields($('control-fields'), [
    { id: 'debugging_cn_preprocessor', label: 'Debug Preprocessors', type: 'check', info: 'See the results from preprocessors.' },
    { id: 'skipping_cn_preprocessor', label: 'Skip Preprocessors', type: 'check', info: 'Do not preprocess images. (Inputs are already canny/depth/cropped-face/etc.)' },
    { id: 'mixing_image_prompt_and_vary_upscale', label: 'Mixing Image Prompt and Vary/Upscale', type: 'check' },
    { id: 'mixing_image_prompt_and_inpaint', label: 'Mixing Image Prompt and Inpaint', type: 'check' },
    { id: 'controlnet_softness', label: 'Softness of ControlNet', type: 'range', min: 0, max: 1, step: 0.001, info: 'Similar to the Control Mode in A1111 (use 0.0 to disable).' },
    { id: 'canny_low_threshold', label: 'Canny Low Threshold', type: 'range', min: 1, max: 255, step: 1 },
    { id: 'canny_high_threshold', label: 'Canny High Threshold', type: 'range', min: 1, max: 255, step: 1 },
  ]);

  fields($('dev-inpaint-fields'), [
    { id: 'debugging_inpaint_preprocessor', label: 'Debug Inpaint Preprocessing', type: 'check' },
    { id: 'debugging_enhance_masks_checkbox', label: 'Debug Enhance Masks', type: 'check', info: 'Show enhance masks in preview and final results' },
    { id: 'debugging_dino', label: 'Debug GroundingDINO', type: 'check', info: 'Use GroundingDINO boxes instead of more detailed SAM masks' },
    { id: 'inpaint_disable_initial_latent', label: 'Disable initial latent in inpaint', type: 'check' },
    { id: 'inpaint_engine', label: 'Inpaint Engine', type: 'select', options: O.inpaint_engine_versions, info: 'Version of Fooocus inpaint model. If set, use performance Quality or Speed (no performance LoRAs) for best results.' },
    { id: 'inpaint_strength', label: 'Inpaint Denoising Strength', type: 'range', min: 0, max: 1, step: 0.001, info: 'Same as the denoising strength in A1111 inpaint. Only used in inpaint, not used in outpaint. (Outpaint always use 1.0)' },
    { id: 'inpaint_respective_field', label: 'Inpaint Respective Field', type: 'range', min: 0, max: 1, step: 0.001, info: 'The area to inpaint. Value 0 is same as "Only Masked" in A1111. Value 1 is same as "Whole Image" in A1111. Only used in inpaint, not used in outpaint. (Outpaint always use 1.0)' },
    { id: 'inpaint_erode_or_dilate', label: 'Mask Erode or Dilate', type: 'range', min: -64, max: 64, step: 1, info: 'Positive value will make white area in the mask larger, negative value will make white area smaller. (default is 0, always processed before any mask invert)' },
    { id: 'dino_erode_or_dilate', label: 'GroundingDINO Box Erode or Dilate', type: 'range', min: -64, max: 64, step: 1, info: 'Positive value will make white area in the mask larger, negative value will make white area smaller. (default is 0, processed before SAM)' },
  ]);

  fields($('freeu-fields'), [
    { id: 'freeu_enabled', label: 'Enabled', type: 'check' },
    { id: 'freeu_b1', label: 'B1', type: 'range', min: 0, max: 2, step: 0.01 },
    { id: 'freeu_b2', label: 'B2', type: 'range', min: 0, max: 2, step: 0.01 },
    { id: 'freeu_s1', label: 'S1', type: 'range', min: 0, max: 4, step: 0.01 },
    { id: 'freeu_s2', label: 'S2', type: 'range', min: 0, max: 4, step: 0.01 },
  ]);

  setupTabs($('dev-tabs'), $('dev-tools'));
}

function buildInputPanel() {
  // --- Upscale or Variation
  UI.uovImage = new ImageInput($('uov-image'));
  field($('uov-fields'), { id: 'uov_method', label: 'Upscale or Variation:', type: 'radio', options: O.uov_list });

  // --- Image Prompt
  UI.ip = [];
  for (let i = 0; i < O.controlnet_image_count; i++) {
    const slot = h('div', { class: 'ip-slot' });
    $('ip-slots').append(slot);
    const image = new ImageInput(slot, { label: 'Image', height: 200 });
    const adv = h('div', { class: 'ip-adv' });
    slot.append(adv);
    const d = O.default_ip[i];
    const stop = field(adv, { id: null, label: 'Stop At', type: 'range', min: 0, max: 1, step: 0.001, value: d.stop, param: false });
    const weight = field(adv, { id: null, label: 'Weight', type: 'range', min: 0, max: 2, step: 0.001, value: d.weight, param: false });
    const type = field(adv, { id: null, label: 'Type', type: 'radio', options: O.ip_list, value: d.type, param: false });
    type.onChange(() => {
      const [s, w] = O.ip_default_parameters[type.get()];
      stop.set(s); weight.set(w);
    });
    UI.ip.push({ image, stop, weight, type, adv });
  }
  const ipAdvanced = (on, reset) => {
    UI.ip.forEach(s => {
      s.adv.hidden = !on;
      if (reset) {
        s.type.set(O.ip_list[0]);
        const [st, w] = O.ip_default_parameters[O.ip_list[0]];
        s.stop.set(st); s.weight.set(w);
      }
    });
  };
  $('ip_advanced').checked = O.default_ip_advanced;
  ipAdvanced(O.default_ip_advanced, false);
  $('ip_advanced').addEventListener('change', () => ipAdvanced($('ip_advanced').checked, true));

  // --- Inpaint or Outpaint
  UI.inpaint = new MaskPainter($('inpaint-painter'), { label: 'Drop image here or click to upload, then paint the area to change' });
  const ic = $('inpaint-fields');
  fields(ic, [
    { id: 'inpaint_advanced_masking_checkbox', label: 'Enable Advanced Masking Features', type: 'check' },
    { id: 'inpaint_mode', label: 'Method', type: 'select', options: O.inpaint_options, param: false },
    { id: 'inpaint_additional_prompt', label: 'Inpaint Additional Prompt', type: 'text', placeholder: 'Describe what you want to inpaint.' },
  ]);
  UI.inpaintExamples = quickList(ic, 'Additional Prompt Quick List', O.example_inpaint_prompts, (v) => F.inpaint_additional_prompt.set(v));
  field(ic, { id: 'outpaint_selections', label: 'Outpaint Direction', type: 'checks', options: ['Left', 'Right', 'Top', 'Bottom'] });
  ic.append(h('p', { class: 'note', text: 'Powered by Fooocus Inpaint Engine. Paint over the area to change (white = change).' }));

  F.inpaint_mode.onChange(() => inpaintModeChange(F.inpaint_mode, mainInpaintCtrls()));
  F.inpaint_advanced_masking_checkbox.onChange(() => { $('inpaint-mask-col').hidden = !F.inpaint_advanced_masking_checkbox.get(); });

  UI.inpaintMask = new MaskPainter($('inpaint-mask-painter'), { label: 'Mask Upload (white = change), or generate it below' });
  const mc = $('inpaint-mask-fields');
  fields(mc, [
    { id: 'invert_mask_checkbox', label: 'Invert Mask When Generating', type: 'check' },
    { id: 'inpaint_mask_model', label: 'Mask generation model', type: 'select', options: O.inpaint_mask_models, value: O.default_inpaint_mask_model, param: false },
    { id: 'inpaint_mask_cloth_category', label: 'Cloth category', type: 'select', options: O.inpaint_mask_cloth_category, value: O.default_inpaint_mask_cloth_category, param: false },
    { id: 'inpaint_mask_dino_prompt_text', label: 'Detection prompt', type: 'text', placeholder: 'Describe what you want to detect.', info: 'Use singular whenever possible', param: false },
  ]);
  UI.maskExamples = quickList(mc, 'Detection Prompt Quick List', O.example_enhance_detection_prompts, (v) => F.inpaint_mask_dino_prompt_text.set(v));
  const samBox = h('details', { class: 'accordion' }, h('summary', { text: 'Advanced options' }));
  mc.append(samBox);
  fields(samBox, [
    { id: 'inpaint_mask_sam_model', label: 'SAM model', type: 'select', options: O.inpaint_mask_sam_model, value: O.default_inpaint_mask_sam_model, param: false },
    { id: 'inpaint_mask_box_threshold', label: 'Box Threshold', type: 'range', min: 0, max: 1, step: 0.05, value: 0.3, param: false },
    { id: 'inpaint_mask_text_threshold', label: 'Text Threshold', type: 'range', min: 0, max: 1, step: 0.05, value: 0.25, param: false },
    { id: 'inpaint_mask_sam_max_detections', label: 'Maximum number of detections', type: 'range', min: 0, max: 10, step: 1, value: O.default_sam_max_detections, info: 'Set to 0 to detect all', param: false },
  ]);
  const maskModelChange = () => {
    const m = F.inpaint_mask_model.get();
    F.inpaint_mask_cloth_category.setVisible(m === 'u2net_cloth_seg');
    F.inpaint_mask_dino_prompt_text.setVisible(m === 'sam');
    UI.maskExamples.hidden = m !== 'sam';
    samBox.hidden = m !== 'sam';
  };
  F.inpaint_mask_model.onChange(maskModelChange);
  maskModelChange();
  $('generate-mask').addEventListener('click', generateMask);

  // --- Describe
  UI.describeImage = new ImageInput($('describe-image'), {
    onChange: async (url) => {
      $('describe-size').textContent = '';
      if (!url) return;
      try {
        const [orig, rec] = (await api('/api/image-info', { image: url })).info.split('\n');
        $('describe-size').textContent = rec ? `Image size: ${orig}\nRecommended SDXL size: ${rec}` : orig;
      } catch (e) { }
    },
  });
  fields($('describe-fields'), [
    { id: 'describe_methods', label: 'Content Type', type: 'checks', options: O.describe_types, value: O.default_describe_content_type, param: false },
    { id: 'describe_apply_styles', label: 'Apply Styles', type: 'check', value: O.default_describe_apply_styles, param: false },
  ]);
  $('describe-btn').addEventListener('click', describe);

  // --- Enhance (input image)
  UI.enhanceImage = new ImageInput($('enhance-image'), {
    onChange: (url) => { if (url) $('enhance_checkbox').checked = true; togglePanels(); },
  });

  // --- Metadata
  UI.metadata = null;
  UI.metadataImage = new ImageInput($('metadata-image'), { label: 'For images created by Fooocus', onChange: readMetadata });
  $('metadata-apply').addEventListener('click', () => { if (UI.metadata) applyLoaded(UI.metadata); });

  setupTabs($('input-tabs'), $('input-panel'), (t) => { currentInputTab = t; }, O.defaults.current_tab);
}

function quickList(container, label, items, onPick) {
  const box = h('div', { class: 'quick-list' }, h('div', { class: 'info', text: label }));
  for (const it of items) box.append(h('button', { type: 'button', class: 'chip', text: it, onclick: () => onPick(it) }));
  container.append(box);
  return box;
}

function buildEnhancePanel() {
  const nav = $('enhance-tabs'), panes = $('enhance-panes');
  nav.append(h('button', { 'data-tab': 'uov', text: 'Upscale or Variation' }));
  const uov = h('div', { class: 'tab', 'data-pane': 'uov' });
  panes.append(uov);
  fields(uov, [
    { id: 'enhance_uov_method', label: 'Upscale or Variation:', type: 'radio', options: O.uov_list },
    { id: 'enhance_uov_processing_order', label: 'Order of Processing', type: 'radio', options: O.enhancement_uov_processing_order, info: 'Use before to enhance small details and after to enhance large areas.' },
    { id: 'enhance_uov_prompt_type', label: 'Prompt', type: 'radio', options: O.enhancement_uov_prompt_types, info: 'Choose which prompt to use for Upscale or Variation.' },
  ]);
  F.enhance_uov_processing_order.onChange(() => F.enhance_uov_prompt_type.setVisible(F.enhance_uov_processing_order.get() === O.enhancement_uov_after));

  UI.enhance = [];
  for (let i = 0; i < O.enhance_tabs; i++) {
    nav.append(h('button', { 'data-tab': 'e' + i, text: '#' + (i + 1) }));
    const pane = h('div', { class: 'tab', 'data-pane': 'e' + i });
    panes.append(pane);
    const t = {};
    t.enabled = field(pane, { id: null, label: 'Enable', type: 'check', param: false });
    t.dino = field(pane, { id: null, label: 'Detection prompt', type: 'text', placeholder: 'Describe what you want to detect.', info: 'Use singular whenever possible', param: false });
    t.examples = quickList(pane, 'Detection Prompt Quick List', O.example_enhance_detection_prompts, (v) => t.dino.set(v));
    t.prompt = field(pane, { id: null, label: 'Enhancement positive prompt', type: 'text', placeholder: 'Uses original prompt instead if empty.', param: false });
    t.negative = field(pane, { id: null, label: 'Enhancement negative prompt', type: 'text', placeholder: 'Uses original negative prompt instead if empty.', param: false });

    const det = h('details', { class: 'accordion' }, h('summary', { text: 'Detection' }));
    pane.append(det);
    t.maskModel = field(det, { id: null, label: 'Mask generation model', type: 'select', options: O.inpaint_mask_models, value: O.default_enhance_inpaint_mask_model, param: false });
    t.cloth = field(det, { id: null, label: 'Cloth category', type: 'select', options: O.inpaint_mask_cloth_category, value: O.default_inpaint_mask_cloth_category, param: false });
    const sam = h('details', { class: 'accordion' }, h('summary', { text: 'SAM Options' }));
    det.append(sam);
    t.samModel = field(sam, { id: null, label: 'SAM model', type: 'select', options: O.inpaint_mask_sam_model, value: O.default_inpaint_mask_sam_model, param: false });
    t.box = field(sam, { id: null, label: 'Box Threshold', type: 'range', min: 0, max: 1, step: 0.05, value: 0.3, param: false });
    t.text = field(sam, { id: null, label: 'Text Threshold', type: 'range', min: 0, max: 1, step: 0.05, value: 0.25, param: false });
    t.maxDet = field(sam, { id: null, label: 'Maximum number of detections', type: 'range', min: 0, max: 10, step: 1, value: O.default_sam_max_detections, info: 'Set to 0 to detect all', param: false });
    const mm = () => {
      const m = t.maskModel.get();
      t.cloth.setVisible(m === 'u2net_cloth_seg');
      sam.hidden = m !== 'sam';
      t.dino.setVisible(m === 'sam');
      t.examples.hidden = m !== 'sam';
    };
    t.maskModel.onChange(mm); mm();

    const inp = h('details', { class: 'accordion' }, h('summary', { text: 'Inpaint' }));
    pane.append(inp);
    t.mode = field(inp, { id: null, label: 'Method', type: 'select', options: O.inpaint_options, value: O.default_inpaint_method, param: false });
    t.disableLatent = field(inp, { id: null, label: 'Disable initial latent in inpaint', type: 'check', param: false });
    t.engine = field(inp, { id: null, label: 'Inpaint Engine', type: 'select', options: O.inpaint_engine_versions, value: O.default_inpaint_engine_version, param: false });
    t.strength = field(inp, { id: null, label: 'Inpaint Denoising Strength', type: 'range', min: 0, max: 1, step: 0.001, value: 1, param: false });
    t.field = field(inp, { id: null, label: 'Inpaint Respective Field', type: 'range', min: 0, max: 1, step: 0.001, value: 0.618, param: false });
    t.erode = field(inp, { id: null, label: 'Mask Erode or Dilate', type: 'range', min: -64, max: 64, step: 1, value: 0, param: false });
    t.invert = field(inp, { id: null, label: 'Invert Mask', type: 'check', param: false });
    const ctrls = { disableLatent: t.disableLatent, engine: t.engine, strength: t.strength, field: t.field };
    t.mode.onChange(() => inpaintModeChange(t.mode, ctrls));
    inpaintModeChange(t.mode, ctrls, true);
    UI.enhance.push(t);
  }
  setupTabs(nav, panes);
}

// ================================================================ behaviour

function mainInpaintCtrls() {
  return { disableLatent: F.inpaint_disable_initial_latent, engine: F.inpaint_engine, strength: F.inpaint_strength, field: F.inpaint_respective_field, main: true };
}

/** Port of the old inpaint_mode_change(): sets defaults that fit the inpaint method. */
function inpaintModeChange(modeField, c, onlyValues = false) {
  const mode = modeField.get();
  const engine = inpaintEngineState || O.default_inpaint_engine_version;
  if (c.main && !onlyValues) {
    const showPrompt = mode !== O.inpaint_option_default;
    F.inpaint_additional_prompt.setVisible(showPrompt);
    if (!showPrompt) F.inpaint_additional_prompt.set('');
    F.outpaint_selections.setVisible(mode === O.inpaint_option_default);
    if (mode !== O.inpaint_option_default) F.outpaint_selections.set([]);
    UI.inpaintExamples.hidden = mode !== O.inpaint_option_detail;
  }
  if (mode === O.inpaint_option_detail) {
    c.disableLatent.set(false); c.engine.set('None'); c.strength.set(0.5); c.field.set(0.0);
  } else if (mode === O.inpaint_option_modify) {
    c.disableLatent.set(true); c.engine.set(engine); c.strength.set(1.0); c.field.set(0.0);
  } else {
    c.disableLatent.set(false); c.engine.set(engine); c.strength.set(1.0); c.field.set(0.618);
  }
}

let lastRestricted = null;
function updatePerformanceRestrictions() {
  const restricted = O.restricted_performances.includes(F.performance_selection.get());
  ['cfg_scale', 'sharpness', 'adm_scaler_end', 'adm_scaler_positive', 'adm_scaler_negative', 'refiner_switch',
    'refiner_model_name', 'sampler_name', 'scheduler_name', 'adaptive_cfg', 'refiner_swap_method']
    .forEach(id => F[id].setEnabled(!restricted));
  F.fast_guidance.setVisible(restricted);
  F.negative_prompt.setVisible(!restricted || Number(F.fast_guidance.get()) > 1);
  // only when the mode changes, so the user's own choice stays (e.g. after moving the style strength slider)
  if (restricted !== lastRestricted) F.disable_intermediate_results.set(restricted);
  lastRestricted = restricted;
}

function togglePanels() {
  $('input-panel').hidden = !$('input_image_checkbox').checked;
  $('enhance-panel').hidden = !$('enhance_checkbox').checked;
  $('right').hidden = !$('advanced_checkbox').checked;
  document.querySelector('main').classList.toggle('no-side', !$('advanced_checkbox').checked);
}

// Styles are grouped by the first word of their name ("SAI Anime" -> SAI) and shown as sample pictures.
// Pixaroma styles ("Pa Photography Aerial", sdxl_styles_pa.json) are grouped by their second word.
const STYLE_GROUPS = {
  Fooocus: 'Fooocus', SAI: 'SAI · Stability AI', Photo: 'Photo', Artstyle: 'Art Styles',
  Mk: 'Art Movements & Techniques', MRE: 'MRE · Moods & Artists', Ads: 'Advertising', Futuristic: 'Futuristic',
  Game: 'Games', Misc: 'Misc', Papercraft: 'Papercraft', Neo: 'Neo',
};
const PIXAROMA_GROUPS = {
  Photography: 'Photography', Painting: 'Painting', Art: 'Art', Illustration: 'Illustration', Illustrations: 'Illustration',
  Drawing: 'Drawing', '3D': '3D', Design: 'Design', Vector: 'Vector', Fashion: 'Fashion', Craft: 'Craft', Crafts: 'Craft',
};
const OTHER_STYLES = 'More Styles';
const STYLE_GROUP_ORDER = [
  ...Object.keys(STYLE_GROUPS),
  ...[...new Set(Object.values(PIXAROMA_GROUPS)), 'Other'].map(g => 'Pa ' + g),
  OTHER_STYLES,
];
let openStyleGroups = new Set(JSON.parse(localStorage.getItem('fooocus.styleGroups') || '["Fooocus"]'));

const styleGroupOf = (name) => {
  const words = name.split(' ');
  if (words[0] === 'Pa' && words.length > 1) return 'Pa ' + (PIXAROMA_GROUPS[words[1]] || 'Other');
  return STYLE_GROUPS[words[0]] ? words[0] : OTHER_STYLES;
};
const styleGroupLabel = (g) => (g.startsWith('Pa ') ? 'Pixaroma · ' + g.slice(3) : STYLE_GROUPS[g] || OTHER_STYLES);
const styleShortName = (name) => {
  const words = name.split(' ');
  if (words[0] === 'Pa' && words.length > 1) return words.slice(2).join(' ') || words[1];
  const g = styleGroupOf(name);
  return g !== OTHER_STYLES && name.startsWith(g + ' ') ? name.slice(g.length + 1) : name;
};

function styleCard(style) {
  const card = h('button', { type: 'button', class: 'style-card', title: style.name, 'data-style': style.name });
  card.append(style.sample
    ? h('img', { src: '/api/style-sample/' + encodeURIComponent(style.name), loading: 'lazy', alt: '' })
    : h('div', { class: 'no-sample', text: '✦' }));
  card.append(h('span', { text: styleShortName(style.name) }));
  card.addEventListener('click', () => toggleStyle(style.name));
  return card;
}

function toggleStyle(name) {
  if (selectedStyles.includes(name)) selectedStyles = selectedStyles.filter(s => s !== name);
  else selectedStyles.push(name);
  updateStyleSelection();
  save();
}

// mark selected cards and redraw the "Selected" strip without rebuilding the grid (keeps the scroll position)
function updateStyleSelection() {
  document.querySelectorAll('#styles .style-card').forEach(c => {
    const i = selectedStyles.indexOf(c.dataset.style);
    c.classList.toggle('selected', i >= 0);
    c.dataset.order = i >= 0 ? i + 1 : '';
  });
  const strip = $('styles-selected');
  strip.innerHTML = '';
  strip.append(h('div', { class: 'styles-selected-title', text: `Selected (${selectedStyles.length})` }));
  if (!selectedStyles.length) strip.append(h('span', { class: 'muted', text: 'No style: the prompt is used as it is.' }));
  for (const name of selectedStyles) {
    const style = O.styles.find(s => s.name === name) || { name, sample: false };
    const chip = h('button', { type: 'button', class: 'style-chip', title: 'Remove ' + name });
    if (style.sample) chip.append(h('img', { src: '/api/style-sample/' + encodeURIComponent(name), alt: '' }));
    chip.append(h('span', { text: name }), h('b', { text: '×' }));
    chip.addEventListener('click', () => toggleStyle(name));
    strip.append(chip);
  }
  if (selectedStyles.length) {
    strip.append(h('button', {
      type: 'button', class: 'style-clear', text: 'Clear all',
      onclick: () => { selectedStyles = []; updateStyleSelection(); save(); },
    }));
  }
  // "Fooocus Sharp" asks for a photo ("cinematic still, 35mm photo, film grain") and "Fooocus V2" adds
  // photographic words to the prompt; both override drawing / painting / 3D styles, especially with the
  // photo-trained default model.
  const photoStyles = ['Fooocus V2', 'Fooocus Sharp', 'Fooocus Enhance'].filter(n => selectedStyles.includes(n));
  const artStyles = selectedStyles.filter(n => !/^(Fooocus|Photo |Pa Photography|Random Style)/.test(n));
  if (photoStyles.length && artStyles.length) {
    strip.append(h('div', { class: 'style-warning' },
      h('span', { text: `${photoStyles.map(n => `"${n}"`).join(', ')} add a photo look and can override "${artStyles[0]}". Remove them for non-photo styles.` }),
      h('button', {
        type: 'button', class: 'style-clear', text: 'Remove Fooocus styles',
        onclick: () => { selectedStyles = selectedStyles.filter(n => !photoStyles.includes(n)); updateStyleSelection(); save(); },
      })));
  }
}

function buildStyles(filter = '') {
  const box = $('styles');
  box.innerHTML = '';
  const f = filter.trim().toLowerCase();
  const groups = new Map(STYLE_GROUP_ORDER.map(g => [g, []]));
  for (const style of O.styles) {
    const g = styleGroupOf(style.name);
    if (f && !style.name.toLowerCase().includes(f) && !styleGroupLabel(g).toLowerCase().includes(f)) continue;
    groups.get(g).push(style);
  }
  for (const [g, styles] of groups) {
    if (!styles.length) continue;
    const details = h('details', { class: 'style-group' });
    details.open = !!f || openStyleGroups.has(g);
    const summary = h('summary', {}, styleGroupLabel(g), h('small', { text: ` ${styles.length}` }));
    const grid = h('div', { class: 'style-grid' });
    styles.forEach(s => grid.append(styleCard(s)));
    details.append(summary, grid);
    details.addEventListener('toggle', () => {
      if (f) return;  // opened by the search, do not remember
      if (details.open) openStyleGroups.add(g); else openStyleGroups.delete(g);
      localStorage.setItem('fooocus.styleGroups', JSON.stringify([...openStyleGroups]));
    });
    box.append(details);
  }
  if (!box.children.length) box.append(h('div', { class: 'muted', text: 'No styles found.' }));
  updateStyleSelection();
}

// ================================================================ collect / apply

function collectParams() {
  const p = {};
  for (const [id, f] of Object.entries(F)) {
    if (f.spec.param === false || !id) continue;
    p[id] = f.get();
  }
  p.prompt = $('prompt').value;
  p.style_selections = selectedStyles;
  p.loras = UI.loras.map(l => [l.en.get(), l.name.get(), l.w.get()]);
  // seeds go up to 2**63, beyond JS number precision, so they travel as strings
  const seedText = $('seed').value.trim();
  p.seed = $('seed_random').checked ? -1 : (/^\d+$/.test(seedText) ? seedText : '0');
  p.input_image_checkbox = $('input_image_checkbox').checked;
  p.enhance_checkbox = $('enhance_checkbox').checked;
  p.current_tab = currentInputTab;
  return p;
}

async function collectImages(p) {
  if (!p.input_image_checkbox && !p.enhance_checkbox) return p;
  p.uov_input_image = UI.uovImage.get();
  p.cn_images = UI.ip.filter(s => s.image.get()).map(s => [s.image.get(), s.stop.get(), s.weight.get(), s.type.get()]);
  if (UI.inpaint.base) {
    p.inpaint_input_image = { image: UI.inpaint.baseDataURL, mask: UI.inpaint.maskDataURL() };
  }
  if (p.inpaint_advanced_masking_checkbox && UI.inpaintMask.base) {
    p.inpaint_mask_image_upload = UI.inpaintMask.compositeDataURL();
  }
  p.enhance_input_image = UI.enhanceImage.get();
  p.enhance_ctrls = UI.enhance.filter(t => t.enabled.get()).map(t => [
    t.dino.get(), t.prompt.get(), t.negative.get(), t.maskModel.get(), t.cloth.get(), t.samModel.get(),
    t.text.get(), t.box.get(), t.maxDet.get(), t.disableLatent.get(), t.engine.get(), t.strength.get(),
    t.field.get(), t.erode.get(), t.invert.get(),
  ]);
  return p;
}

/** Apply a dict of task params (from defaults, storage, metadata or preset). */
function applyParams(p) {
  for (const [k, v] of Object.entries(p)) {
    if (k === 'prompt') $('prompt').value = v ?? '';
    else if (k === 'style_selections') { selectedStyles = (v || []).filter(s => O.styles.some(x => x.name === s)); buildStyles($('style_search').value); }
    else if (k === 'loras') {
      UI.loras.forEach((l, i) => {
        const [en, name, w] = v[i] || [true, 'None', 1.0];
        l.en.set(en); l.name.set(name); l.w.set(w);
      });
    } else if (k === 'seed') { if (/^\d+$/.test(String(v))) { $('seed').value = String(v); } }
    else if (F[k] && F[k].spec.param !== false) F[k].set(v);
  }
  F.refiner_switch.setVisible(F.refiner_model_name.get() !== 'None');
  if (F.metadata_scheme) F.metadata_scheme.setVisible(F.save_metadata_to_images.get());
  F.enhance_uov_prompt_type.setVisible(F.enhance_uov_processing_order.get() === O.enhancement_uov_after);
  F.disable_preview.setEnabled(!F.black_out_nsfw.get());
}

function applyLoaded({ params = {}, ui = {} }) {
  if (params.inpaint_engine) inpaintEngineState = params.inpaint_engine;
  // these are fixed by the performance mode / UI logic below, apply them last
  applyParams(params);
  if (params.performance_selection) updatePerformanceRestrictions();
  if (params.disable_intermediate_results !== undefined) F.disable_intermediate_results.set(params.disable_intermediate_results);
  if (ui.seed_random !== undefined) { $('seed_random').checked = ui.seed_random; $('seed').hidden = ui.seed_random; }
  if (ui.inpaint_mode) {
    F.inpaint_mode.set(ui.inpaint_mode);
    inpaintModeChange(F.inpaint_mode, mainInpaintCtrls());
    UI.enhance.forEach(t => { t.mode.set(ui.inpaint_mode); });
  }
  if (inpaintEngineState) {
    if (F.inpaint_mode.get() !== O.inpaint_option_detail) F.inpaint_engine.set(inpaintEngineState);
    UI.enhance.forEach(t => { if (t.mode.get() !== O.inpaint_option_detail) t.engine.set(inpaintEngineState); });
  }
  save();
}

function loadSaved() { try { return JSON.parse(localStorage.getItem(STORAGE_KEY)) || null; } catch { return null; } }

function save() {
  if (!O) return;
  const p = collectParams();
  delete p.seed;
  scheduleFullPrompt();
  localStorage.setItem(STORAGE_KEY, JSON.stringify({
    params: p, seed: $('seed').value, seed_random: $('seed_random').checked, dev_mode: $('dev_mode').checked,
    advanced: $('advanced_checkbox').checked, input_image: $('input_image_checkbox').checked,
    enhance: $('enhance_checkbox').checked, inpaint_mode: F.inpaint_mode.get(), quick_test: F.quick_test.get(),
  }));
}

// ================================================================ actions

async function refreshFiles() {
  const keep = collectParams();
  O = await api('/api/refresh', {});
  F.base_model_name.el.setOptions(O.models);
  F.refiner_model_name.el.setOptions(O.refiners);
  F.vae_name.el.setOptions(O.vaes);
  F.preset.el.setOptions(presetOptions());
  UI.loras.forEach(l => l.name.el.setOptions(O.loras));
  applyParams({ base_model_name: keep.base_model_name, refiner_model_name: keep.refiner_model_name, vae_name: keep.vae_name, loras: keep.loras });
}

// What each preset downloads (sizes from HELP -> Model downloads)
const PRESET_INFO = {
  default: ['General purpose (juggernautXL), Speed mode', '7.1 GB'],
  lightning: ['juggernautXL in Lightning mode, 4 steps: the best choice for a CPU or a weak GPU', '7.1 GB + 0.4 GB'],
  realistic: ['Photorealistic (realisticStockPhoto + film photography LoRA)', '6.9 GB + 0.9 GB'],
  anime: ['Anime and illustration (animaPencilXL)', '6.9 GB'],
  'playground_v2.5': ['Playground v2.5: bright, aesthetic images', '6.9 GB'],
  pony_v6: ['Pony Diffusion V6: cartoon and furry art, tag-style prompts', '6.9 GB + 0.3 GB'],
  lcm: ['juggernautXL in Extreme Speed (LCM) mode, 8 steps', '7.1 GB + 0.4 GB'],
  sai: ['Original SDXL 1.0 base + refiner from Stability AI', '6.9 GB + 6.1 GB'],
};
const PRESET_ORDER = ['lightning', 'default', 'realistic', 'anime', 'playground_v2.5', 'pony_v6', 'lcm', 'sai'];

function showNoModelsDialog() {
  const dlg = $('no-models');
  const list = $('no-models-list');
  list.innerHTML = '';
  const names = Object.keys(O.preset_models || {})
    .sort((a, b) => ((PRESET_ORDER.indexOf(a) + 1) || 99) - ((PRESET_ORDER.indexOf(b) + 1) || 99));
  for (const name of names) {
    const [text, size] = PRESET_INFO[name] || [O.preset_models[name].model, ''];
    list.append(h('div', { class: 'preset-choice' },
      h('b', { text: name }),
      h('span', { text: `${text}${size ? ' · ' + size : ''}` }),
      h('button', {
        type: 'button', class: 'primary', text: 'Download & use',
        onclick: () => { dlg.close(); F.preset.set(name); applyPreset(name); },
      })));
  }
  if (!dlg.open) dlg.showModal();
}

async function applyPreset(name) {
  showError('');
  setStatus(`Loading preset "${name}" (missing models are downloaded, this can take a while) ...`);
  F.preset.setEnabled(false);
  try {
    const r = await api('/api/preset', { name });
    O = r.options;
    F.base_model_name.el.setOptions(O.models);
    F.refiner_model_name.el.setOptions(O.refiners);
    F.vae_name.el.setOptions(O.vaes);
    UI.loras.forEach(l => l.name.el.setOptions(O.loras));
    applyLoaded(r);
    setStatus('');
  } catch (e) {
    showError('Preset: ' + e.message);
    setStatus('');
  } finally {
    F.preset.setEnabled(true);
  }
}

async function describe() {
  const image = UI.describeImage.get();
  if (!image) return showError('Upload an image to describe first.');
  showError('');
  const btn = $('describe-btn');
  btn.disabled = true; btn.textContent = 'Describing ... (first use downloads the model)';
  try {
    const r = await api('/api/describe', { image, methods: F.describe_methods.get(), apply_styles: F.describe_apply_styles.get() });
    if (r.prompt) $('prompt').value = r.prompt;
    if (r.styles) { selectedStyles = r.styles; buildStyles($('style_search').value); }
    save();
  } catch (e) { showError('Describe: ' + e.message); }
  finally { btn.disabled = false; btn.textContent = 'Describe this Image into Prompt'; }
}

async function generateMask() {
  if (!UI.inpaint.base) return showError('Upload the inpaint image first.');
  showError('');
  const btn = $('generate-mask');
  btn.disabled = true; btn.textContent = 'Generating mask ... (first use downloads the model)';
  try {
    const r = await api('/api/mask', {
      image: UI.inpaint.baseDataURL,
      mask_model: F.inpaint_mask_model.get(),
      cloth_category: F.inpaint_mask_cloth_category.get(),
      dino_prompt: F.inpaint_mask_dino_prompt_text.get(),
      sam_model: F.inpaint_mask_sam_model.get(),
      box_threshold: F.inpaint_mask_box_threshold.get(),
      text_threshold: F.inpaint_mask_text_threshold.get(),
      sam_max_detections: F.inpaint_mask_sam_max_detections.get(),
      dino_erode_or_dilate: F.dino_erode_or_dilate.get(),
      dino_debug: F.debugging_dino.get(),
    });
    await UI.inpaintMask.setImage(r.mask);
  } catch (e) { showError('Mask: ' + e.message); }
  finally { btn.disabled = false; btn.textContent = 'Generate mask from image'; }
}

async function readMetadata(url) {
  UI.metadata = null;
  $('metadata-apply').disabled = true;
  $('metadata-json').textContent = url ? 'Reading ...' : 'For images created by Fooocus';
  if (!url) return;
  try {
    const r = await api('/api/metadata', { image: url });
    if (!r.parameters) {
      $('metadata-json').textContent = 'Could not find metadata in the image!';
      return;
    }
    $('metadata-json').textContent = JSON.stringify({ parameters: r.parameters, metadata_scheme: r.metadata_scheme }, null, 2);
    UI.metadata = r;
    $('metadata-apply').disabled = false;
  } catch (e) { $('metadata-json').textContent = 'Error: ' + e.message; }
}

function isJSON(text) {
  try { const v = JSON.parse(text); return v !== null && typeof v === 'object' && !Array.isArray(v); } catch { return false; }
}

// "Full prompt" panel: the prompt as the model gets it (translated, wildcards resolved, styles applied)
let fullPromptTimer = null, fullPromptSeq = 0;
function scheduleFullPrompt() {
  if (!$('full-prompt').open) return;
  clearTimeout(fullPromptTimer);
  fullPromptTimer = setTimeout(updateFullPrompt, 600);
}

async function updateFullPrompt() {
  const body = $('full-prompt-body');
  const seq = ++fullPromptSeq;
  const p = collectParams();
  if (!p.prompt.trim()) { body.innerHTML = ''; body.append(h('div', { class: 'fp-note', text: 'Type a prompt first.' })); return; }
  let r;
  try {
    r = await api('/api/prompt_preview', {
      prompt: p.prompt, negative_prompt: p.negative_prompt, style_selections: p.style_selections,
      translate_prompts: p.translate_prompts, performance_selection: p.performance_selection, cfg_scale: p.cfg_scale,
      read_wildcards_in_order: p.read_wildcards_in_order, fast_guidance: p.fast_guidance, seed: p.seed,
    });
  } catch (e) { r = { error: e.message }; }
  if (seq !== fullPromptSeq) return;  // a newer request is on the way
  body.innerHTML = '';
  if (r.error) { body.append(h('div', { class: 'fp-note', text: 'Could not build the prompt: ' + r.error })); return; }
  const block = (label, text, cls = '') => body.append(h('div', {}, h('div', { class: 'fp-label', text: label }), h('div', { class: 'fp-text ' + cls, text })));
  if (r.translated_from) block(`Translated from "${r.translated_from}"`, r.prompt + (r.negative_prompt ? '\nNegative: ' + r.negative_prompt : ''));
  block('Positive', r.positive || '(empty)');
  if (r.expansion) body.append(h('div', { class: 'fp-note', text: '+ "Fooocus V2" adds more words at the end, different for every seed (shown in the History Log after generation).' }));
  block('Negative', r.negative || '(empty)', r.negative_ignored ? 'fp-off' : '');
  if (r.negative_ignored) body.append(h('div', { class: 'fp-note', text: `The negative prompt is not used in ${r.performance} mode with Guidance 1.0, so styles work only half. Raise "Style strength in fast modes" to 1.5, or use Speed / Quality.` }));
  if (r.loras.length) block('LoRAs from the prompt', r.loras.map(([n, w]) => `${n} : ${w}`).join('\n'));
  if (/__\w/.test(p.prompt) || /\[\[/.test(p.prompt)) body.append(h('div', { class: 'fp-note', text: 'Wildcards and arrays are shown for the first image only.' }));
}

function updatePromptButtons() {
  if (currentTaskId) return;
  const json = isJSON($('prompt').value);
  $('generate').hidden = json;
  $('load-parameters').hidden = !json;
}

async function loadParametersFromPrompt() {
  try {
    const r = await api('/api/parse-parameters', { text: $('prompt').value });
    applyLoaded(r);
    if (r.params.prompt === undefined) $('prompt').value = '';
    updatePromptButtons();
  } catch (e) { showError('Load Parameters: ' + e.message); }
}

// ================================================================ viewer / gallery / progress

function showImage(src) {
  $('empty-hint').hidden = true;
  $('preview').src = src;
  $('preview').hidden = false;
}

function setGallery(images) {
  const g = $('gallery');
  g.innerHTML = '';
  images.forEach((src, i) => {
    const img = h('img', { src, draggable: 'true', title: 'Click to view; drag into an image box to use as input' });
    img.addEventListener('click', () => {
      g.querySelectorAll('img').forEach(x => x.classList.remove('active'));
      img.classList.add('active');
      showImage(src);
    });
    img.addEventListener('dragstart', (e) => e.dataTransfer.setData('text/uri-list', new URL(src, location.href).href));
    g.append(img);
    if (i === images.length - 1) { img.classList.add('active'); showImage(src); }
  });
}

function setProgress(pct, text) {
  $('progress').hidden = false;
  $('progress-fill').style.width = Math.max(0, Math.min(100, pct)) + '%';
  $('progress-text').textContent = text;
  document.title = `${Math.round(pct)}% · Fooocus`;
}

function setStatus(text) { $('status-line').textContent = text; }

function setRunning(running) {
  $('generate').hidden = running;
  $('load-parameters').hidden = true;
  $('run-buttons').hidden = !running;
  $('stop').disabled = false; $('skip').disabled = false;
  if (!running) { $('progress').hidden = true; document.title = 'Fooocus'; updatePromptButtons(); }
}

async function generate() {
  if (startingTask || currentTaskId) return;
  if (!O.models.length) return showNoModelsDialog();
  startingTask = true;
  try {
    await startGeneration();
  } finally {
    startingTask = false;
  }
}

async function startGeneration() {
  showError('');
  save();
  let params = collectParams();
  if (F.quick_test.get()) params.aspect_ratios_selection = '512×512';
  setRunning(true);
  setProgress(1, 'Preparing images ...');
  try {
    params = await collectImages(params);
  } catch (e) {
    setRunning(false);
    return showError('Could not read input images: ' + e);
  }
  setProgress(1, 'Sending task ...');
  let r;
  try {
    r = await api('/api/generate', params);
  } catch (e) {
    setRunning(false);
    return showError(e.message);
  }
  currentTaskId = r.task_id;
  userStopped = false;
  $('seed').value = r.seed;
  save();

  eventSource = new EventSource(`/api/tasks/${r.task_id}/events`);
  eventSource.addEventListener('progress', (e) => {
    const d = JSON.parse(e.data);
    setProgress(d.percentage, d.title);
    if (d.preview) showImage(d.preview);
  });
  eventSource.addEventListener('results', (e) => {
    const d = JSON.parse(e.data);
    if (d.images.length) setGallery(d.images);
  });
  eventSource.addEventListener('finish', (e) => {
    const d = JSON.parse(e.data);
    const stopped = userStopped;
    finish();
    if (d.images.length) setGallery(d.images);
    else if (!stopped) showError('No images were generated — see the console window for details.');
    setStatus(stopped ? `Stopped after ${d.seconds} s` : `Finished in ${d.seconds} s`);
    playNotification();
    refreshHistoryLink();
  });
  eventSource.addEventListener('error', (e) => {
    if (!e.data) return;
    finish();
    showError(JSON.parse(e.data).message);
  });
  eventSource.onerror = () => {
    if (currentTaskId && eventSource && eventSource.readyState === EventSource.CLOSED) {
      finish(); showError('Lost connection to the server.');
    }
  };
}

function finish() {
  if (eventSource) eventSource.close();
  eventSource = null;
  currentTaskId = null;
  setRunning(false);
}

async function taskAction(action) {
  if (!currentTaskId) return;
  // immediate feedback: on CPU the current step may take a few more seconds to finish
  $('progress-text').textContent = action === 'stop' ? 'Stopping ...' : 'Skipping ...';
  if (action === 'stop') { userStopped = true; $('stop').disabled = true; $('skip').disabled = true; }
  await fetch(`/api/tasks/${currentTaskId}/${action}`, { method: 'POST' }).catch(() => { });
}

function playNotification() {
  if (!O.notification) return;
  const a = $('notification');
  if (!a.src) a.src = '/api/notification';
  a.play().catch(() => { });
}

async function refreshHistoryLink() {
  if (O.image_log_disabled) return;
  try {
    const s = await api('/api/status');
    if (s.history_link) { $('history-link').href = s.history_link; $('history-link').hidden = false; }
  } catch { }
}

// ================================================================ device (graphics card)

async function buildDevice() {
  const d = await api('/api/device');
  if (!d.cards.length && d.name === 'CPU' && d.active === 'auto') return;   // nothing to choose from
  const select = $('device'), note = $('device-note'), apply = $('device-apply');
  const gb = (mb) => mb ? `, ${Math.round(mb / 1024)} GB` : '';
  select.append(h('option', { value: 'auto', text: 'Automatic' + (d.active === 'auto' ? ` (${d.name})` : '') }));
  for (const c of d.cards) {
    const extra = { ready: '', install: ' - needs another PyTorch', unsupported: ' - not supported' }[c.state];
    select.append(h('option', { value: c.id, text: c.name + gb(c.memory_mb) + extra, disabled: c.state === 'unsupported' }));
  }
  select.append(h('option', { value: 'cpu', text: 'CPU (slow)' }));
  select.value = d.active;
  select.disabled = !!d.locked_by;
  const update = () => {
    const card = d.cards.find(c => c.id === select.value);
    apply.hidden = select.value === d.active;
    note.textContent = d.locked_by ? `In use: ${d.name}. Set by ${d.locked_by}; start Fooocus without it to choose here.`
      : apply.hidden ? `In use: ${d.name}`
        : (card && card.state === 'install' ? 'PyTorch for this card will be downloaded first (up to 3 GB); the progress is shown in the console window. ' : '')
          + (d.can_restart ? 'Fooocus restarts by itself. Settings stay, loaded input images are cleared.'
            : 'The choice is saved. Close Fooocus and start it again.');
    apply.textContent = d.can_restart ? 'Switch and restart' : 'Save';
  };
  select.addEventListener('change', (e) => { e.stopPropagation(); update(); });
  apply.addEventListener('click', async () => {
    showError('');
    apply.disabled = true;
    try {
      const before = (await api('/api/status')).instance;
      const r = await api('/api/device', { device: select.value });
      save();
      if (!r.restarting) { note.textContent = 'Saved. Close Fooocus and start it again.'; return; }
      $('generate').disabled = select.disabled = true;
      for (const started = Date.now(); ;) {
        note.textContent = $('empty-hint').textContent = `Restarting ... ${Math.round((Date.now() - started) / 1000)} s (see the console window)`;
        await new Promise(res => setTimeout(res, 1000));
        try { if ((await api('/api/status')).instance !== before) break; } catch { }
      }
      location.reload();
    } catch (e) {
      showError(e.message);
      apply.disabled = false;
    }
  });
  update();
  $('device-box').hidden = false;
}

// ================================================================ init

async function watchStatus(status) {
  while (status && !status.ready) {
    if (!status.alive) { showError(`Generation worker crashed: ${status.error}. See the console window.`); return; }
    $('empty-hint').textContent = 'Loading models ... (first start on CPU can take a few minutes)';
    await new Promise(r => setTimeout(r, 2000));
    try { status = await api('/api/status'); } catch { }
  }
  $('empty-hint').textContent = 'Images will appear here';
}

async function init() {
  O = await api('/api/options');
  $('version').textContent = `${O.version} · ${O.fork}` + (O.preset ? ' · ' + O.preset : '');

  buildSettings();
  buildModels();
  buildAdvanced();
  buildDevice().catch(() => { });   // not needed for anything else
  buildInputPanel();
  buildEnhancePanel();
  setupTabs($('side-tabs'), $('right'));

  // defaults, then saved settings on top
  const saved = loadSaved();
  applyParams(O.defaults);
  F.inpaint_mode.set(O.default_inpaint_method);
  inpaintModeChange(F.inpaint_mode, mainInpaintCtrls());
  updatePerformanceRestrictions();
  F.disable_intermediate_results.set(O.defaults.disable_intermediate_results);

  $('advanced_checkbox').checked = O.default_advanced_checkbox;
  $('input_image_checkbox').checked = O.default_image_prompt_checkbox;
  $('enhance_checkbox').checked = O.default_enhance_checkbox;
  $('dev_mode').checked = O.default_developer_debug_mode;

  if (saved) {
    applyParams(saved.params);
    updatePerformanceRestrictions();
    F.disable_intermediate_results.set(saved.params.disable_intermediate_results);
    $('seed_random').checked = saved.seed_random !== false;
    if (/^\d+$/.test(saved.seed || '')) $('seed').value = saved.seed;
    $('dev_mode').checked = !!saved.dev_mode;
    F.quick_test.set(!!saved.quick_test);
    F.aspect_ratios_selection.setEnabled(!saved.quick_test);
    $('advanced_checkbox').checked = saved.advanced ?? O.default_advanced_checkbox;
    $('input_image_checkbox').checked = !!saved.input_image;
    $('enhance_checkbox').checked = !!saved.enhance;
    if (saved.inpaint_mode) { F.inpaint_mode.set(saved.inpaint_mode); inpaintModeChange(F.inpaint_mode, mainInpaintCtrls()); applyParams(saved.params); }
  }
  $('seed').hidden = $('seed_random').checked;
  $('dev-tools').hidden = !$('dev_mode').checked;
  $('inpaint-mask-col').hidden = !F.inpaint_advanced_masking_checkbox.get();
  togglePanels();

  ['input_image_checkbox', 'enhance_checkbox', 'advanced_checkbox'].forEach(id =>
    $(id).addEventListener('change', () => { togglePanels(); save(); }));
  document.querySelector('main').addEventListener('change', save);

  $('style_search').addEventListener('input', (e) => buildStyles(e.target.value));
  $('prompt').addEventListener('input', updatePromptButtons);
  $('prompt').addEventListener('input', scheduleFullPrompt);
  $('full-prompt').addEventListener('toggle', () => { if ($('full-prompt').open) updateFullPrompt(); });
  $('prompt').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && !currentTaskId) { e.preventDefault(); generate(); }
  });
  $('generate').addEventListener('click', generate);
  $('load-parameters').addEventListener('click', loadParametersFromPrompt);
  $('stop').addEventListener('click', () => taskAction('stop'));
  $('skip').addEventListener('click', () => taskAction('skip'));
  $('preview').addEventListener('click', () => { if (!$('preview').src.startsWith('data:')) window.open($('preview').src, '_blank'); });

  if (O.history_link) { $('history-link').href = O.history_link; $('history-link').hidden = false; }
  updatePromptButtons();
  $('no-models-close').addEventListener('click', () => $('no-models').close());
  if (!O.models.length) showNoModelsDialog();
}

init().then(() => watchStatus(O.status)).catch(e => showError('Failed to load the page: ' + e.message));
