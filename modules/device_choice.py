"""The graphics card chosen in the interface (Advanced -> Device), applied at the next start.

The card is chosen before PyTorch starts (CUDA_VISIBLE_DEVICES), so a change needs a restart of the program.
NVIDIA cards are remembered by their UUID: unlike a number, it stays right when cards are added or moved.
Cards of other makers are not listed: for them only "Automatic" and "CPU" are offered.

Launch options win over the choice: --gpu-device-id, --always-cpu, --directml and a CUDA_VISIBLE_DEVICES set by the user.
setup_torch.py reads the choice too and installs the PyTorch build that fits the chosen card, so this module
must not import anything that is not in the standard library at the top.
"""
import json
import os
import subprocess
import sys

AUTO, CPU = 'auto', 'cpu'
RESTART_CODE = 42                    # run.bat starts Fooocus again when it ends with this code
RESTARTED = 'FOOOCUS_RESTARTED'      # set for a start that follows a restart: the page is already open
LAUNCHER = 'FOOOCUS_LAUNCHER'        # set by run.bat / run.sh: the packages can be changed during a restart
VISIBLE = 'CUDA_VISIBLE_DEVICES'

active = AUTO      # the choice this process runs with
locked_by = None   # the launch option that decides instead


def _file():
    """Next to config.txt (in Docker that is the folder "data")."""
    return os.path.join(os.path.dirname(os.path.abspath(os.environ.get('config_path') or './config.txt')), 'device.json')


def load():
    try:
        with open(_file(), encoding='utf-8') as f:
            device = json.load(f)['device']
        return device if isinstance(device, str) else AUTO
    except (OSError, ValueError, KeyError, TypeError):
        return AUTO


def save(device):
    with open(_file(), 'w', encoding='utf-8') as f:
        json.dump({'device': device}, f)


def nvidia_cards():
    """All NVIDIA cards, also those hidden from PyTorch: [{'id': uuid, 'name', 'memory_mb', 'cap', 'driver'}]."""
    flags = {'creationflags': 0x08000000} if os.name == 'nt' else {}   # CREATE_NO_WINDOW
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=uuid,name,memory.total,compute_cap,driver_version',
                            '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, errors='replace', timeout=20, **flags)
    except (OSError, subprocess.SubprocessError):
        return []
    cards = []
    for line in r.stdout.splitlines() if r.returncode == 0 else []:
        try:
            uuid, name, memory, cap, driver = [x.strip() for x in line.split(',')]
            cards.append({'id': uuid, 'name': name, 'cap': float(cap), 'driver': int(driver.split('.')[0]),
                          'memory_mb': int(float(memory)) if memory.replace('.', '').isdigit() else 0})
        except ValueError:
            pass
    return cards


def launch_option(argv):
    """The launch option that decides about the device instead of the interface, or None."""
    for option in ('--gpu-device-id', '--always-cpu', '--directml'):
        if any(a == option or a.startswith(option + '=') for a in argv):
            return option
    return VISIBLE if os.environ.get(VISIBLE) is not None else None


def supported(cap):
    """Whether the installed PyTorch has code for this compute capability. Does not start CUDA."""
    import torch
    if not torch.version.cuda:
        return False
    try:
        archs = torch._C._cuda_getArchFlags().split()
    except Exception:
        return True   # unknown: let the user try
    built = [int(a[3:]) for a in archs if a.startswith('sm_') and a[3:].isdigit()]
    want = round(cap * 10)
    return not built or any(b // 10 == want // 10 and b <= want for b in built)


def apply(args):
    """Called by launch.py before PyTorch starts CUDA."""
    global active, locked_by
    locked_by = launch_option(sys.argv[1:])
    device = AUTO if locked_by else load()
    if device == CPU:
        args.always_cpu = -1
        active = CPU
        print('[Device] CPU (chosen in the interface: Advanced -> Device)')
    elif device != AUTO:
        card = next((c for c in nvidia_cards() if c['id'] == device), None)
        if card is None:
            print('[Device] The chosen graphics card was not found, using the automatic choice.')
        elif not supported(card['cap']):
            print(f"[Device] The installed PyTorch does not support {card['name']}, using the automatic choice.")
        else:
            os.environ[VISIBLE] = device
            active = device
            print(f"[Device] {card['name']} (chosen in the interface: Advanced -> Device)")


def options():
    """For the interface. state of a card: ready, install (another PyTorch build is needed), unsupported."""
    import setup_torch
    builds = set(setup_torch.envs().values()) if os.environ.get(LAUNCHER) else set()
    cards = []
    for c in nvidia_cards():
        fitting = setup_torch.fitting_variants(c['cap'], c['driver'])
        if supported(c['cap']) or builds.intersection(fitting):
            state = 'ready'
        else:
            state = 'install' if os.environ.get(LAUNCHER) and fitting else 'unsupported'
        cards.append({'id': c['id'], 'name': c['name'], 'memory_mb': c['memory_mb'], 'state': state})
    return {'active': active, 'locked_by': locked_by, 'cards': cards, 'can_restart': can_restart()}


def can_restart():
    return os.name != 'nt' or bool(os.environ.get(LAUNCHER))


def restart():
    """Start the program again with the same options. Linux and macOS replace the process in place (same terminal and
    process id, works in Docker); Windows has no such call, so the process ends and run.bat starts it again."""
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == 'nt':
        os._exit(RESTART_CODE)
    env = dict(os.environ)
    env[RESTARTED] = '1'
    if active not in (AUTO, CPU):
        env.pop(VISIBLE, None)   # it was set by apply(), not by the user
    if env.get(LAUNCHER):   # the whole launcher: another card can need another Python folder
        run_sh = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'run.sh')
        os.execvpe('bash', ['bash', run_sh] + sys.argv[1:], env)
    os.execve(sys.executable, [sys.executable] + sys.argv, env)
