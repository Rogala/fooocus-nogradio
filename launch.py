import os
import ssl
import sys

# On Windows, output redirected to a file or pipe (run.bat > log.txt) uses the old system code page: printing a prompt
# with letters it does not have (e.g. Cyrillic) raised UnicodeEncodeError and stopped the generation
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and (_stream.encoding or '').lower().replace('-', '') != 'utf8':
        _stream.reconfigure(encoding='utf-8', errors='replace')

print('[System ARGV] ' + str(sys.argv))

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root)
os.chdir(root)

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

ssl._create_default_https_context = ssl._create_unverified_context

import fooocus_version

from modules.launch_util import requirements_met, delete_folder_content


def prepare_environment():
    requirements_file = os.environ.get('REQS_FILE', "requirements_versions.txt")

    print(f"Python {sys.version}")
    print(f"Fooocus version: {fooocus_version.full_version}")

    if not requirements_met(requirements_file):
        print(f'[Warning] Some packages from {requirements_file} are missing or outdated. Install them with:')
        print(f'    "{sys.executable}" -m pip install -r "{os.path.join(root, requirements_file)}"')

    return


def ini_args():
    from args_manager import args
    return args


prepare_environment()
args = ini_args()

from modules import device_choice

device_choice.apply(args)

if args.gpu_device_id is not None:
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_device_id)
    print("Set device to:", args.gpu_device_id)

if args.hf_mirror is not None:
    os.environ['HF_MIRROR'] = str(args.hf_mirror)
    print("Set hf_mirror to:", args.hf_mirror)

from modules import config
from modules.hash_cache import init_cache

os.environ["U2NET_HOME"] = config.path_inpaint

if config.temp_path_cleanup_on_launch:
    print(f'[Cleanup] Attempting to delete content of temp dir {config.temp_path}')
    result = delete_folder_content(config.temp_path, '[Cleanup] ')
    if result:
        print("[Cleanup] Cleanup successful")
    else:
        print(f"[Cleanup] Failed to delete content of temp dir.")


from modules.downloads import download_models

config.default_base_model_name, config.checkpoint_downloads = download_models(
    config.default_base_model_name, config.previous_default_models, config.checkpoint_downloads,
    config.embeddings_downloads, config.lora_downloads, config.vae_downloads)

config.update_files()
init_cache(config.model_filenames, config.paths_checkpoints, config.lora_filenames, config.paths_loras)

import server

server.run()
