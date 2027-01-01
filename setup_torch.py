"""Pick the PyTorch build that matches this computer's hardware and install it if needed.

    python setup_torch.py            check; ask before installing another build
    python setup_torch.py --yes      check and install without asking
    python setup_torch.py --info     only print what was detected
    python setup_torch.py --reinstall  install the newest fitting build even if a matching one is installed
                                     (e.g. cu126 -> cu132 after updating the NVIDIA driver to 580+)

Every build has its own Python folder next to the program, so another graphics card can be used without downloading
again: python-cu132, python-cu126, python-cpu, ... (Linux / macOS: venv-cu132, ...). The folder python (venv) is what
run.bat (run.sh) creates first; in installations made before version 1.1 it also holds the PyTorch build and is used.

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
import glob
import os
import platform
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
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
    amd = [n for n, l in zip(names, low) if 'amd' in l or 'radeon' in l]
    # PyTorch XPU supports Intel Arc (discrete and Core Ultra "Arc" graphics), not older UHD / Iris iGPUs
    arc = [n for n, l in zip(names, low) if 'intel' in l and 'arc' in l]
    # Next to an Arc card, AMD is used only if it is a graphics card: Ryzen processors have small built-in AMD graphics
    amd_cards = [n for n in amd if re.search(r'\brx\b|\bnavi\b|instinct|radeon pro|radeon vii', n.lower())]
    if system == 'Linux' and (amd_cards or (amd and not arc)):
        return 'rocm', (amd_cards or amd)[0]
    if arc:
        return 'xpu', arc[0]
    if amd:
        return 'cpu', f'{amd[0]} (no official ROCm PyTorch for {system}; using CPU)'
    return 'cpu', ', '.join(names) + ' (not supported for AI by PyTorch; using CPU)' if names else 'no GPU found'


# ------------------------------------------------------------------ installed torch

def installed_torch():
    """Version of the torch of this Python, or None if it is missing or cannot be imported."""
    r = run([sys.executable, '-c', 'import torch; print(torch.__version__)'])
    return r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None


# ------------------------------------------------------------------ Python folders, one per build

BASE = 'python' if os.name == 'nt' else 'venv'


def env_python(name):
    return os.path.join(ROOT, name, 'python.exe' if os.name == 'nt' else os.path.join('bin', 'python'))


def env_build(name):
    """The PyTorch build in this folder ('cu132', 'cpu', 'rocm7.2', 'xpu', 'mps', ...) or None. Reads only the folder
    names of the packages: importing torch takes seconds."""
    places = ['Lib/site-packages'] if os.name == 'nt' else ['lib/python3*/site-packages', 'lib64/python3*/site-packages']
    for place in places:
        for path in glob.glob(os.path.join(glob.escape(os.path.join(ROOT, name)), place, 'torch-*.dist-info')):
            version = os.path.basename(path)[len('torch-'):-len('.dist-info')]
            if '+' in version:
                return version.split('+', 1)[1]
            if platform.system() == 'Darwin':
                return 'mps'
            r = run([env_python(name), '-c', 'import torch; print(torch.version.cuda or "")'])   # a build from PyPI
            cuda = r.stdout.strip().replace('.', '') if r.returncode == 0 else ''
            return 'cu' + cuda if cuda else 'cpu'
    return None


def envs():
    """{folder name: PyTorch build or None} of the Python folders, the one of run.bat / run.sh first."""
    names = [BASE] + sorted(n for n in os.listdir(ROOT) if n.startswith(BASE + '-'))
    return {n: env_build(n) for n in names if os.path.isfile(env_python(n))}


def create_env(name):
    """A new Python folder without packages (only pip)."""
    target = os.path.join(ROOT, name)
    print(f'Creating the Python folder {name} ...')
    part = target + '.partial'
    shutil.rmtree(part, ignore_errors=True)
    if os.name == 'nt':
        # the embedded Python can be copied; its packages are in Lib
        source = os.path.join(ROOT, BASE)
        shutil.copytree(source, part, ignore=lambda folder, items: [
            i for i in items if folder == source and i in ('Lib', 'Scripts', 'share', 'include', '.fooocus_requirements')])
        packages = os.path.join(source, 'Lib', 'site-packages')
        for item in os.listdir(packages):
            if item == 'pip' or item.startswith('pip-'):
                shutil.copytree(os.path.join(packages, item), os.path.join(part, 'Lib', 'site-packages', item))
        os.rename(part, target)
    else:   # a venv cannot be renamed
        if subprocess.call([sys.executable, '-m', 'venv', target]) != 0:
            shutil.rmtree(target, ignore_errors=True)
            raise RuntimeError('could not create ' + name)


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


def nvidia_card(device=None):
    """The NVIDIA card to install PyTorch for: the one chosen in the interface, else the newest generation in the
    computer (PyTorch also uses the fastest card first). None if nvidia-smi does not report any."""
    from modules import device_choice
    cards = device_choice.nvidia_cards()
    chosen = [c for c in cards if c['id'] == device]
    return chosen[0] if chosen else max(cards, key=lambda c: c['cap'], default=None)


def fitting_variants(cap, driver):
    """CUDA variants that can work with this GPU and driver, newest first ([] = none).
    CUDA 13 (cu130, cu132) needs driver >= 580 and dropped GPUs older than Turing (compute capability
    < 7.5); CUDA 12.6 (cu126) needs driver >= 525, supports compute capability 5.0-9.0 (not Blackwell)."""
    cuda13 = cap >= 7.5 and driver >= 580
    cuda12 = 5.0 <= cap < 10.0 and driver >= 525
    return [v for v in CUDA_VARIANTS if (cuda13 and v != 'cu126') or (cuda12 and v == 'cu126')]


def cuda_candidates(card):
    """fitting_variants() of the card, with an explanation for the user ([] = use the CPU build)."""
    cap, driver = (card['cap'], card['driver']) if card else (None, None)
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
    return fitting_variants(cap, driver)


def pick_variant(candidates):
    """(variant, (torch, torchvision) exact versions or None, found). 'mps' = the default PyPI build."""
    if candidates == ['mps']:
        return 'mps', None, True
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
    if variant == 'mps':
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


# ------------------------------------------------------------------ main

def wanted(ignore_choice=False):
    """(fitting builds, best first; the card chosen in the interface decides, chosen: bool). Prints what was detected."""
    from modules import device_choice
    choice = device_choice.AUTO if ignore_choice else device_choice.load()
    names = gpu_names()
    kind, reason = wanted_kind(names)
    candidates = {'rocm': ROCM_VARIANTS, 'xpu': ['xpu'], 'mps': ['mps'], 'cpu': ['cpu']}.get(kind)
    chosen = False
    if kind == 'cuda':
        card = nvidia_card(choice)
        if card:
            reason = card['name']
            chosen = card['id'] == choice
        candidates = cuda_candidates(card)
        if not candidates:
            kind, candidates, reason = 'cpu', ['cpu'], f'{reason} (no CUDA build fits this GPU / driver; using CPU)'
    print(f'[Hardware] GPU: {", ".join(names) or "none"}')
    print(f'[Hardware] Best PyTorch build: {kind.upper()}  ({reason})')
    return candidates, chosen


def select(ignore_choice=False, yes=False, newest=False, last=None):
    """Name of the Python folder to start with; creates it if no installed build fits. last: the folder used before."""
    from modules import device_choice
    installed = envs()
    usable = [n for n in installed if installed[n]]
    usable.sort(key=lambda n: n != last)
    candidates, chosen = wanted(ignore_choice)
    print('[Hardware] Installed PyTorch: ' + (', '.join(f'{installed[n]} ({n})' for n in usable) or 'not installed'))
    if usable and not newest:
        if not ignore_choice and device_choice.load() == device_choice.CPU:
            return usable[0]   # every build runs on the CPU
        for variant in candidates:
            for name in usable:
                if installed[name] == variant:
                    return name
        for name in usable:    # AMD's own ROCm wheels, installed by hand on Windows
            if installed[name].startswith('rocm') and candidates == ['cpu']:
                return name
        print(f'\nA PyTorch {candidates[0].upper()} build fits this computer better than the installed one.')
        if not (yes or chosen):
            try:
                answer = input('Download and install it now (0.2-3 GB)? The installed one is kept. [y/N] ').strip().lower()
            except EOFError:
                answer = ''
            if answer not in ('y', 'yes'):
                print('Skipped. Fooocus will run with the installed PyTorch.')
                return usable[0]
    variant, build, found = pick_variant(candidates)
    if not found:
        print(f'No PyTorch {variant} build was found for Python {platform.python_version()} on {platform.system()} '
              '(or there is no internet connection).')
        if usable:
            print('Keeping the installed PyTorch.')
            return usable[0]
        raise RuntimeError('PyTorch cannot be installed')
    for name in usable:
        if installed[name] == variant:
            return name
    name = f'{BASE}-{variant}'
    if not os.path.isfile(env_python(name)):
        create_env(name)
    return name


def ensure_torch(name, upgrade=False):
    """Install PyTorch into this Python (the folder "name") if it is missing, broken or upgrade is set."""
    version = installed_torch()
    if version and not upgrade:
        return True
    variant = env_build(name) or name[len(BASE) + 1:]
    variant, build, found = pick_variant([variant])
    if found and build and version == build[0]:
        print(f'torch {version} is already the newest fitting build.')
        return True
    if found:
        print(f'torch {build[0] if build else "(newest)"} will be downloaded from {INDEX if build else "PyPI"} '
              '(0.2-3 GB, CUDA builds are the biggest).')
    if not found or not install(variant, build):
        print('The installation of PyTorch failed - see the messages above.')
        return bool(version)
    print('PyTorch installed.')
    return True


def main(argv=None):
    sys.path.insert(0, ROOT)
    ap = argparse.ArgumentParser()
    ap.add_argument('--yes', action='store_true', help='install without asking')
    ap.add_argument('--info', action='store_true', help='only show what was detected')
    ap.add_argument('--reinstall', action='store_true', help='install the newest fitting build even if one is installed')
    ap.add_argument('--here', help=argparse.SUPPRESS)   # second step: install into the folder this Python belongs to
    a = ap.parse_args(argv)
    if a.here:
        return 0 if ensure_torch(a.here, upgrade=a.reinstall) else 1
    if a.info:
        wanted()
        print('[Hardware] Installed PyTorch: ' + (', '.join(f'{b} ({n})' for n, b in envs().items() if b) or 'not installed'))
        return 0
    name = select(yes=a.yes or a.reinstall, newest=a.reinstall)
    return subprocess.call([env_python(name), os.path.abspath(__file__), '--here', name]
                           + (['--reinstall'] if a.reinstall else []))


if __name__ == '__main__':
    sys.exit(main())
