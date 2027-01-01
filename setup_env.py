"""Install or update the Python packages Fooocus needs. run.bat / run.sh call it before every start.

1. The Python folder with the PyTorch build for this computer's graphics card (setup_torch.py), e.g. python-cu132.
   Installed without asking when there is none yet; when another build fits better than the installed one,
   setup_torch asks first. The name of the folder is written to .cache/python_env.txt for run.bat / run.sh.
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
ENV_FILE = os.path.join(ROOT, '.cache', 'python_env.txt')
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


def main(argv):
    sys.path.insert(0, ROOT)
    import setup_torch
    if argv[:1] != ['--here']:
        from modules import device_choice
        last = None
        try:
            with open(ENV_FILE, encoding='utf-8') as f:
                last = f.read().strip()
        except OSError:
            pass
        try:
            # after "Switch and restart" in the interface there is nobody at the console to answer
            name = setup_torch.select(ignore_choice=bool(device_choice.launch_option(argv)), last=last,
                                      yes=bool(os.environ.get(device_choice.RESTARTED)))
        except (RuntimeError, OSError) as e:
            print(f'Setup failed: {e}')
            return 1
        code = subprocess.call([setup_torch.env_python(name), os.path.abspath(__file__), '--here', name])
        if code != 0 and last and last != name and setup_torch.envs().get(last):
            print(f'\nThe new PyTorch could not be installed. Starting with the previous one ({last}).')
            name = last
            code = subprocess.call([setup_torch.env_python(name), os.path.abspath(__file__), '--here', name])
        if code == 0:
            os.makedirs(os.path.dirname(ENV_FILE), exist_ok=True)
            with open(ENV_FILE, 'w', encoding='utf-8') as f:
                f.write(name + '\n')
        return code

    if not setup_torch.ensure_torch(argv[1]):
        return 1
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
    sys.exit(main(sys.argv[1:]))
