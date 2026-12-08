"""Pick the PyTorch build that matches this computer's hardware and install it if needed.

    python setup_torch.py            check; ask before (re)installing
    python setup_torch.py --yes      check and install without asking
    python setup_torch.py --info     only print what was detected
    python setup_torch.py --reinstall  install the newest fitting build even if a matching one is installed
                                     (e.g. cu126 -> cu132 after updating the NVIDIA driver to 580+)

Hardware -> PyTorch build (from https://download.pytorch.org/whl/<variant>), checked for Python 3.14:
    NVIDIA RTX 20xx-50xx, GTX 16xx (Turing and newer, compute capability >= 7.5), driver >= 580
                          -> cu132 (torch 2.15), else cu130 / cu126
    NVIDIA with driver 525-579 -> cu126 (torch 2.14.1); update the driver to 580+ for torch 2.15
                          (RTX 50xx / Blackwell needs driver 580+, cu126 does not support it)
    NVIDIA GTX 9xx / 10xx, Titan V (Maxwell, Pascal, Volta, compute capability 5.0-7.0)
                          -> cu126 (torch 2.14.1): CUDA 13 dropped these GPUs
    NVIDIA GTX 6xx / 7xx (Kepler) -> CPU: no current PyTorch supports them
    AMD GPU on Linux      -> ROCm  (rocm7.14 / rocm7.2)
    Intel Arc GPU         -> XPU
    Apple Silicon (macOS) -> default build (MPS)
    anything else         -> CPU
The exact newest torch version of the chosen variant is installed (e.g. torch==2.14.1+cu126), so pip
cannot replace it with a newer CPU-only build from PyPI; the same for torchvision.

AMD on Windows: PyTorch has no official ROCm builds for Windows, so the CPU build is used
(install AMD's own ROCm-for-Windows wheels by hand if your Radeon supports them; they are
then detected as 'rocm' and kept).

Uses only the standard library so it can run before torch is installed.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys

INDEX = 'https://download.pytorch.org/whl/'
CUDA_VARIANTS = ['cu132', 'cu130', 'cu126']      # newest first
ROCM_VARIANTS = ['rocm7.14', 'rocm7.2']
PACKAGES = ['torch', 'torchvision']


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, errors='replace', **kw)


# ------------------------------------------------------------------ hardware

def gpu_names():
    system = platform.system()
    names = []
    try:
        if system == 'Windows':
            r = run(['powershell', '-NoProfile', '-Command',
                     'Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name'])
            names = [n.strip() for n in r.stdout.splitlines() if n.strip()]
        elif system == 'Linux':
            r = run(['lspci'])
            names = [l.split(':', 2)[-1].strip() for l in r.stdout.splitlines()
                     if re.search(r'VGA|3D|Display', l)]
        elif system == 'Darwin':
            r = run(['system_profiler', 'SPDisplaysDataType'])
            names = [l.split(':', 1)[1].strip() for l in r.stdout.splitlines() if 'Chipset Model' in l]
    except FileNotFoundError:
        pass
    if not names:
        try:
            r = run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'])
            names = [n.strip() for n in r.stdout.splitlines() if n.strip()]
        except FileNotFoundError:
            pass
    return names


def wanted_kind(names):
    """'cuda' | 'rocm' | 'xpu' | 'mps' | 'cpu', and a human readable reason."""
    system = platform.system()
    low = [n.lower() for n in names]
    if system == 'Darwin' and platform.machine() == 'arm64':
        return 'mps', 'Apple Silicon'
    for n, l in zip(names, low):
        if 'nvidia' in l or 'geforce' in l or 'quadro' in l or 'tesla' in l or 'rtx' in l:
            return 'cuda', n
    for n, l in zip(names, low):
        if 'amd' in l or 'radeon' in l:
            if system == 'Linux':
                return 'rocm', n
            return 'cpu', f'{n} (no official ROCm PyTorch for {system}; using CPU)'
    for n, l in zip(names, low):
        # PyTorch XPU supports Intel Arc (discrete and Core Ultra "Arc" graphics), not older UHD / Iris iGPUs
        if 'intel' in l and 'arc' in l:
            return 'xpu', n
    return 'cpu', ', '.join(names) + ' (not supported for AI by PyTorch; using CPU)' if names else 'no GPU found'


# ------------------------------------------------------------------ installed torch

def installed_torch():
    """(version, kind, CUDA version such as '12.6' or None) of the installed torch, or (None, None, None)."""
    code = ('import json, torch; v = torch.version; print(json.dumps({"version": torch.__version__, '
            '"cuda": v.cuda, "hip": getattr(v, "hip", None), '
            '"xpu": bool(getattr(v, "xpu", None)) or "+xpu" in torch.__version__}))')
    r = run([sys.executable, '-c', code])
    if r.returncode != 0:
        return None, None, None
    info = json.loads(r.stdout.strip().splitlines()[-1])
    if info['cuda']:
        kind = 'cuda'
    elif info['hip']:
        kind = 'rocm'
    elif info['xpu']:
        kind = 'xpu'
    elif platform.system() == 'Darwin':
        kind = 'mps'
    else:
        kind = 'cpu'
    return info['version'], kind, info['cuda']


def index_versions(package, variant):
    """Versions of a package in this variant's index for this Python / OS, newest first.
    Only reads the index of download.pytorch.org."""
    r = run([sys.executable, '-m', 'pip', 'index', 'versions', package, '--index-url', INDEX + variant])
    for line in r.stdout.splitlines():
        if line.startswith('Available versions:'):
            return [v.strip() for v in line.split(':', 1)[1].split(',') if v.strip()]
    return []


def newest_build(variant):
    """Newest (torch, torchvision) of this variant, e.g. ('2.14.1+cu126', '0.29.1+cu126'), or None.
    Both are pinned: otherwise pip may take a newer CPU-only torchvision (or torch) from PyPI, which is
    also searched for torch's own dependencies. A variant's index never has a torchvision newer than its torch."""
    torch_versions = index_versions('torch', variant)
    vision_versions = index_versions('torchvision', variant)
    return (torch_versions[0], vision_versions[0]) if torch_versions and vision_versions else None


def nvidia_info():
    """(compute capability, driver major version) of the first NVIDIA GPU, or (None, None)."""
    try:
        r = run(['nvidia-smi', '--query-gpu=compute_cap,driver_version', '--format=csv,noheader'])
        cap, driver = [x.strip() for x in r.stdout.splitlines()[0].split(',')]
        return float(cap), int(driver.split('.')[0])
    except Exception:
        return None, None


def cuda_candidates():
    """CUDA variants that can work with this GPU and driver, newest first ([] = use the CPU build).
    CUDA 13 (cu130, cu132) needs driver >= 580 and dropped GPUs older than Turing (compute capability
    < 7.5); CUDA 12.6 (cu126) needs driver >= 525, supports compute capability 5.0-9.0 (not Blackwell)."""
    cap, driver = nvidia_info()
    if cap is None:
        print('  nvidia-smi did not report the GPU; trying the newest CUDA builds')
        return CUDA_VARIANTS
    print(f'  NVIDIA compute capability {cap}, driver {driver}')
    if cap < 5.0:
        print('  This GPU (Kepler or older) is not supported by current PyTorch; using the CPU build.')
        return []
    cuda13 = cap >= 7.5 and driver >= 580
    cuda12 = cap < 10.0 and driver >= 525
    if cap < 7.5:
        print('  GTX 9xx / 10xx / Volta: CUDA 13 does not support it, using CUDA 12.6 (torch 2.14.1).')
    elif not cuda13:
        print(f'  Driver {driver} is too old for CUDA 13 (needs 580+). Update the NVIDIA driver to get torch 2.15'
              + ('.' if not cuda12 else '; using CUDA 12.6 for now.'))
    if not cuda12 and not cuda13:
        print('  No CUDA build fits this driver; using the CPU build. Update the NVIDIA driver and run again.')
    return [v for v in CUDA_VARIANTS if (cuda13 and v != 'cu126') or (cuda12 and v == 'cu126')]


def pick_variant(kind, cuda):
    """(variant, (torch, torchvision) exact versions, found). variant None = the default PyPI build."""
    if kind == 'cuda':
        candidates = cuda
    elif kind == 'rocm':
        candidates = ROCM_VARIANTS
    elif kind == 'xpu':
        candidates = ['xpu']
    elif kind == 'cpu':
        candidates = ['cpu']
    else:  # mps: the default PyPI build
        return None, None, True
    for v in candidates:
        print(f'  checking {INDEX}{v} ...')
        build = newest_build(v)
        if build:
            print(f'  found torch {build[0]}, torchvision {build[1]}')
            return v, build, True
    return candidates[-1], None, False


def install(variant, build):
    # No "pip uninstall" first: exact pins with a local version (2.15.0+cu132) never match another build
    # (2.15.0+cpu), so pip replaces it - and pip restores the old packages itself if the install fails.
    base = [sys.executable, '-m', 'pip', 'install']
    if not variant:
        cmd = base + PACKAGES
        print('Running:', ' '.join(cmd))
        return subprocess.call(cmd) == 0
    # torch's own dependencies (e.g. NVIDIA runtime libraries on Linux) may come from PyPI
    cmd = base + [f'torch=={build[0]}', f'torchvision=={build[1]}',
                  '--index-url', INDEX + variant, '--extra-index-url', 'https://pypi.org/simple']
    print('Running:', ' '.join(cmd))
    if subprocess.call(cmd) == 0:
        return True
    # e.g. the newest torchvision of the index does not fit this torch: let pip choose the torchvision,
    # from the variant's index only (it also has torch's dependencies), so no CPU-only build from PyPI is taken
    cmd = base + [f'torch=={build[0]}', 'torchvision', '--index-url', INDEX + variant]
    print('Retrying:', ' '.join(cmd))
    return subprocess.call(cmd) == 0


def cuda_build_fits(cuda_version, candidates):
    """Whether an installed CUDA build (torch.version.cuda, e.g. '12.6') is one of the fitting variants."""
    if not cuda_version or not candidates:
        return True  # unknown: keep it
    major = cuda_version.split('.')[0]
    return any(v[2:4] == major for v in candidates)


# ------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--yes', action='store_true', help='install without asking')
    ap.add_argument('--info', action='store_true', help='only show what was detected')
    ap.add_argument('--reinstall', action='store_true', help='install the newest fitting build even if one is installed')
    a = ap.parse_args(argv)

    names = gpu_names()
    kind, reason = wanted_kind(names)
    cuda = cuda_candidates() if kind == 'cuda' else None
    if cuda == []:
        kind, reason = 'cpu', f'{reason} (no CUDA build fits this GPU / driver; using CPU)'
    version, have, have_cuda = installed_torch()

    print(f'[Hardware] GPU: {", ".join(names) or "none"}')
    print(f'[Hardware] Best PyTorch build: {kind.upper()}  ({reason})')
    print(f'[Hardware] Installed PyTorch: {version or "not installed"}' + (f' ({have.upper()})' if have else ''))

    if a.info:
        return 0
    if have == 'cuda' and kind == 'cuda' and not cuda_build_fits(have_cuda, cuda):
        print(f'[Hardware] The installed CUDA {have_cuda} build does not support this GPU / driver; replacing it.')
        a.reinstall = True
    if have == kind and not a.reinstall:
        return 0
    if have == 'rocm' and kind == 'cpu':
        return 0  # user installed AMD's own ROCm wheels on Windows: keep them

    print()
    if have != kind:
        print(f'PyTorch {kind.upper()} build fits this computer better than the installed one.')
    variant, torch_version, ok = pick_variant(kind, cuda)
    if not ok:
        print(f'No PyTorch {kind.upper()} build was found for Python {platform.python_version()} '
              f'on {platform.system()}. Keeping the current PyTorch.')
        return 0
    if torch_version and version == torch_version[0]:
        print(f'torch {version} is already the newest fitting build.')
        return 0
    print(f'torch {torch_version[0] if torch_version else "(newest)"} will be downloaded from {INDEX}{variant or "(PyPI)"} '
          f'(0.2-3 GB, CUDA builds are the biggest).')
    if not a.yes and version:  # nothing to replace on a fresh install: install without asking
        try:
            answer = input('Install it now? [y/N] ').strip().lower()
        except EOFError:
            answer = ''
        if answer not in ('y', 'yes'):
            print('Skipped. Fooocus will run with the installed PyTorch.')
            return 0
    if not install(variant, torch_version):
        print('Installation failed - the previous PyTorch (if any) is kept; Fooocus will try to run with it.')
        return 1
    print('PyTorch installed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
