"""Install or update the Python packages Fooocus needs. run.bat / run.sh call it before every start.

1. PyTorch for this computer's graphics card (setup_torch.py). Installed without asking when PyTorch
   is missing; when a better build is available for an existing installation, setup_torch asks first.
2. The packages from requirements_versions.txt. Installed when the file changed since the last
   successful installation or when a package is missing, so normal starts take no time.

Uses only the standard library, because it runs before anything is installed.
"""
import hashlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
REQUIREMENTS = os.path.join(ROOT, 'requirements_versions.txt')
STAMP = os.path.join(sys.prefix, '.fooocus_requirements')


def requirements_fingerprint():
    with open(REQUIREMENTS, 'rb') as f:
        return hashlib.sha256(f.read() + sys.version.encode()).hexdigest()


def requirements_ok():
    try:
        with open(STAMP, encoding='utf-8') as f:
            if f.read().strip() != requirements_fingerprint():
                return False
    except OSError:
        return False
    try:
        sys.path.insert(0, ROOT)
        from modules.launch_util import requirements_met
        return requirements_met(REQUIREMENTS)
    except Exception:
        return False


def main():
    sys.path.insert(0, ROOT)
    import setup_torch
    setup_torch.main([])

    if requirements_ok():
        return 0
    print()
    print('Installing the packages from requirements_versions.txt ...')
    cmd = [sys.executable, '-m', 'pip', 'install', '--no-warn-script-location', '-r', REQUIREMENTS]
    if subprocess.call(cmd) != 0:
        print('Package installation failed.')
        return 1
    with open(STAMP, 'w', encoding='utf-8') as f:
        f.write(requirements_fingerprint())
    print('All packages are installed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
