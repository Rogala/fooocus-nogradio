# fooocus-nogradio

**Modern Fooocus without gradio: Python 3.14, PyTorch 2.16, one-click install, runs on any GPU or CPU — even on a
2 GB graphics card.**

![fooocus-nogradio interface: Settings, Styles, Models and Advanced tabs](docs/screenshot.png)

A reworked version of [Fooocus 2.5.5](https://github.com/lllyasviel/Fooocus) by lllyasviel: image generation
with **Stable Diffusion XL** models. The original is tied to an old gradio that does not run on current Python;
removing it made it possible to update everything else. Differences from the original:

- **No gradio.** Own web interface (`web/`) and a FastAPI server (`server.py`) with all features of the
  original: Upscale/Variation, Image Prompt, Inpaint/Outpaint with mask painting and automatic masks,
  Describe, Enhance, Metadata, presets, styles (grouped, with sample pictures), LoRAs, all Advanced/Developer settings.
- **Built-in help:** the **HELP** button in the top bar opens `web/help.html` — a short user guide in 9 languages and the list of
  model files each feature downloads, with sources and sizes.
- **New versions:** Python 3.14, PyTorch 2.14+, transformers 5, numpy 2.
- **Any hardware.** `setup_torch.py` detects the graphics card and installs the matching PyTorch build
  (exact torch and torchvision versions from download.pytorch.org):

  | Hardware | Build | PyTorch |
  |---|---|---|
  | NVIDIA RTX 20xx–50xx, GTX 16xx, driver 580+ | CUDA 13.2 (`cu132`) | 2.16 |
  | NVIDIA RTX 20xx–40xx, GTX 16xx, driver 525–579 | CUDA 12.6 (`cu126`) | 2.14.1 |
  | NVIDIA GTX 9xx / 10xx, Volta (not supported by CUDA 13) | CUDA 12.6 (`cu126`) | 2.14.1 |
  | NVIDIA RTX 50xx with driver < 580, Kepler (GTX 6xx/7xx) | CPU | 2.16 |
  | Intel Arc | XPU | 2.16 |
  | AMD Radeon on Linux | ROCm 7.14 / 7.2 | 2.15 / 2.14.1 |
  | Apple Silicon | MPS | newest |
  | anything else (incl. AMD on Windows) | CPU | 2.16 |

  After a driver update: `python\python.exe setup_torch.py --reinstall`.
- **Several graphics cards:** choose the card (or the CPU) under **Advanced → Device**; Fooocus restarts by itself. Each PyTorch
  build has its own folder (`python-cu132`, `python-cu126`, …; Linux `venv-cu132`, …), so it is downloaded only once.
  Only NVIDIA cards and the CPU can be chosen. On Linux an RTX 50xx and a GTX 9xx / 10xx cannot both generate images: they
  need different NVIDIA drivers (open and proprietary kernel modules), and only one of them can be loaded. The old card can
  still show the desktop through the `nouveau` driver while the RTX 50xx generates; this needs manual setup.
- **Runs on a CPU with 16 GB RAM:** model weights are kept in bf16, the model is read from disk layer by layer,
  and the VAE switches to tiled processing automatically when memory is short.
- **Graphics cards with 2–4 GB** (like ComfyUI): the layers that do not fit stay in RAM in pinned memory and are
  copied to the card while the previous layer is computed; GTX 10xx / GT 1030 compute in fp16; LoRAs are baked into a
  kept copy when there is enough RAM, otherwise applied on the card on the fly. Measured on a GT 1030 2 GB with
  64 GB RAM, SDXL Extreme Speed 512×512, 8 steps: 6.4 s per step, 56–61 s per image (ComfyUI on the same PC:
  6.5 s per step, 65 s); 1024×1024: 21.7 s per step (ComfyUI 21.5 s).
- **Prompts in any language** can be translated to English by a local model.
- **More styles:** 260+ Pixaroma styles in addition to the original ones, grouped with sample pictures; a
  "Full prompt" panel shows what the model gets after styles and translation.
- **Fast modes keep styles:** "Style strength in fast modes" lets Lightning / Hyper-SD / Extreme Speed use the
  negative prompt, so styles work there too.

> **Version 1.0.1.** Tested on Windows 10 and Debian 13, on each of them with a CPU only and with an NVIDIA GT 1030 2 GB
> (see the release notes for details). **Not yet tested on real hardware:** other NVIDIA cards (GTX, RTX), AMD, Intel Arc
> and macOS. The code supports them, and reports are welcome in Issues. If the low-VRAM mode misbehaves on your card,
> start with `run.bat --disable-async-offload`.
>
> Not included from the original: Colab notebook and the gradio interface.

## Installing and running (Windows 10 / 11, 64-bit)

1. Download this repository (**Code → Download ZIP**, or `git clone`) and unpack it to a drive with ~15 GB free.
   Avoid paths inside "Program Files" or OneDrive.
2. Double-click **`run.bat`**.

Nothing has to be installed beforehand and nothing is installed into Windows. The first start (20–40 min,
depending on the internet speed) sets everything up inside the folder:

| Step | Where | Download |
|---|---|---|
| Official embedded Python 3.14 from python.org (SHA-256 checked) and pip | `python\` | 15 MB |
| PyTorch for your graphics card: NVIDIA → CUDA, Intel Arc → XPU, otherwise CPU | `python\` | 0.2–3 GB |
| The other packages from `requirements_versions.txt` | `python\` | ~0.7 GB |
| Helper models, then the base model of the preset you choose in the "No models yet" window | `models\` | 0.4 + ~7 GB |

Later starts take a few seconds. `run.bat` accepts options:

```
run.bat --preset realistic    start with a preset
run.bat --listen --port 7865  allow access from other computers in the network
```

Interface: http://127.0.0.1:7865 (opens automatically). All temporary files and caches stay in `.cache\`,
never on drive C:. To uninstall, delete the folder.

**Updating:** `update.bat` (uses `git pull` when the folder is a git clone; otherwise unpack the new ZIP over the
folder). Packages are updated automatically on the next start when `requirements_versions.txt` changed.

**Models you already have** (ComfyUI, A1111, …): after the first start edit `config.txt` and point
`path_checkpoints` / `path_loras` to those folders, so nothing is downloaded twice.

## Linux / macOS

```
./run.sh
```

Requires Python 3.10+ (`python3`). The first start creates `venv/` in the folder and, in a second one such as
`venv-cu132/`, installs the PyTorch build for the hardware (CUDA, ROCm, XPU, Apple MPS or CPU) and the packages.
On Debian / Ubuntu install the venv module first: `sudo apt install python3-venv`.

## Docker (Linux servers, cloud GPUs)

```
docker compose up -d              # NVIDIA GPU
docker compose up -d fooocus-cpu  # no GPU
```

The interface is at `http://<server>:7865`. Models, images, settings and caches stay outside the image, in
`models/`, `outputs/`, `data/` and `.cache/` next to `docker-compose.yml`; SDXL models already in `models/` are
used as they are. The NVIDIA service needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
on the host. It uses the CUDA 12.6 build (driver 525+, also GTX 9xx / 10xx). **RTX 50xx needs the CUDA 13.2 build**
(cu126 does not support these cards) and driver 580+; for RTX 20xx–40xx with driver 580+ it is a bit faster too:
`TORCH_VARIANT=cu132 docker compose build`.

Fooocus respects the container's memory limit (`mem_limit` / `--memory`): with little RAM, LoRAs are applied on the
fly instead of keeping a patched copy of the model. Measured on Debian 13 in a VM (6 CPU cores, no GPU), SDXL
Lightning 512×512, 4 steps: 77 s per image in Docker limited to 10 GB RAM and 5 cores, 45 s with `run.sh`.

### AMD Radeon on Linux (not tested yet — testers wanted)

`run.sh` detects a Radeon and installs the ROCm build of PyTorch; in Docker use the `fooocus-amd` service:

```
RENDER_GID=$(getent group render | cut -d: -f3) docker compose up -d fooocus-amd
```

- ROCm officially supports RDNA2–4 cards (RX 6000 / 7000 / 9000); RX 400/500 and Vega are not supported by
  current ROCm and fall back to the CPU.
- Some consumer cards need the chip override `HSA_OVERRIDE_GFX_VERSION` (RX 6600/6700: `10.3.0`, RX 7600: `11.0.0`),
  set it before `./run.sh` or `docker compose up`.
- Without Docker your user must be in the `render` and `video` groups (`sudo usermod -aG render,video $USER`, then
  log in again).
- The ROCm image is large (15–20 GB). If generation fails on a low-VRAM card, try `--disable-async-offload`.

Please report results (card, the `[Hardware]` lines of the log, s/it or the error) in Issues.

Other files are downloaded only when a feature needs them — see HELP → Model downloads.

## Models

- Base models: any **SDXL** model (`.safetensors`, preferably fp16) in `models\checkpoints\`.
- SDXL LoRAs: `models\loras\`. Press "Refresh All Files" after copying.
- Flux, SD3 and other architectures are not supported.

## CPU speed (4 threads)

| Mode | Steps | Approximate time per 1024×1024 image |
|---|---|---|
| Lightning / Hyper-SD | 4 | ~5 min |
| Speed | 30 | ~30 min |
| Quality | 60 | ~1 hour |

## Prompts in any language

SDXL understands only English, so prompts in other languages are translated by a local model
(Helsinki-NLP OPUS-MT, works offline). The language is detected automatically and the most accurate available
model is downloaded once into `models\translator\` (300–500 MB): a big model for the language family
(e.g. `opus-mt-tc-big-zle-en` for Ukrainian, Russian and Belarusian), otherwise a model for the language,
a language-group model (Slavic, Germanic, Romance) or the general one. Only the non-English parts are translated,
so `<lora:...>`, `__wildcards__` and `(word:1.2)` weights stay as they are. It is off by default:
turn on "Translate prompts to English" in Settings.

## Code checks

```
python\python.exe -m unittest discover -s tests -t .
```

## Credits

- [Fooocus](https://github.com/lllyasviel/Fooocus) by lllyasviel and contributors, and the
  [mashb1t](https://github.com/mashb1t/Fooocus) fork — all the image generation logic comes from there.
- Styles: Fooocus, SAI, MRE, TWRI, Diva and Marc K3nt3L style sets from the original, and the
  **Pixaroma** style set (`sdxl_styles_pa.json`, `pa_*` samples).
- Prompt translation: [Helsinki-NLP OPUS-MT](https://huggingface.co/Helsinki-NLP) models.
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (`ldm_patched`), PyTorch, Hugging Face transformers.

## License

GPL-3.0, like the original Fooocus (see `LICENSE`). Change history of the original: `update_log.md`.
