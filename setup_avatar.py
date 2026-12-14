import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from avatar_media import AVATAR_WEIGHTS, FACE_LANDMARKER, MUSETALK_SOURCE

SOURCE_URL = "https://github.com/TMElyralab/MuseTalk.git"
SOURCE_REVISION = "c7513c27150a86d8c11222a5058940269fd06196"
FACE_LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
FACE_LANDMARKER_HASH = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
FACE_LANDMARKER_SIZE = 3758596
WEIGHTS = (
    ("TMElyralab/MuseTalk", "b32b9e5e6dcb70f4c9206ca35d094a6e9eec5975", "musetalkV15", (
        ("musetalkV15/musetalk.json", 748),
        ("musetalkV15/unet.pth", 3400074924),
    )),
    ("stabilityai/sd-vae-ft-mse", "31f26fdeee1355a5c34592e401dd41e45d25a493", "sd-vae", (
        ("config.json", 547),
        ("diffusion_pytorch_model.safetensors", 334643276),
    )),
    ("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af", "whisper", (
        ("config.json", 1983),
        ("model.safetensors", 151061672),
        ("preprocessor_config.json", 184990),
    )),
    ("yzd-v/DWPose", "1a7144101628d69ee7a3768d1ee3a094070dc388", "dwpose", (
        ("dw-ll_ucoco_384.onnx", 134399116),
    )),
    ("ManyOtherFunctions/face-parse-bisent", "0073b233a5a3c4b1377d4dbf49245017938a72b5", "face-parse-bisent", (
        ("79999_iter.pth", 53289463),
    )),
)


def weight_path(directory, filename):
    return AVATAR_WEIGHTS / directory / filename.rsplit("/", 1)[-1]


def weight_available(path, size):
    return path.is_file() and path.stat().st_size == size


def weights_available():
    if not weight_available(FACE_LANDMARKER, FACE_LANDMARKER_SIZE):
        return False
    return (MUSETALK_SOURCE / "musetalk/utils/audio_processor.py").is_file() and all(
        weight_available(weight_path(directory, filename), size)
        for _, _, directory, files in WEIGHTS for filename, size in files
    )


def prepare_weights():
    if not (MUSETALK_SOURCE / "musetalk/utils/audio_processor.py").is_file():
        MUSETALK_SOURCE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=MUSETALK_SOURCE, check=True)
        subprocess.run(["git", "fetch", "--depth", "1", SOURCE_URL, SOURCE_REVISION], cwd=MUSETALK_SOURCE, check=True)
        subprocess.run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=MUSETALK_SOURCE, check=True)

    from huggingface_hub import hf_hub_download

    if not weight_available(FACE_LANDMARKER, FACE_LANDMARKER_SIZE):
        FACE_LANDMARKER.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=FACE_LANDMARKER.parent) as directory:
            download = Path(directory) / FACE_LANDMARKER.name
            urlretrieve(FACE_LANDMARKER_URL, download)
            if hashlib.sha256(download.read_bytes()).hexdigest() != FACE_LANDMARKER_HASH:
                raise OSError("Не совпала контрольная сумма модели лицевых точек.")
            download.replace(FACE_LANDMARKER)

    for repo, revision, directory, files in WEIGHTS:
        for filename, size in files:
            target = weight_path(directory, filename)
            if weight_available(target, size):
                continue
            # MuseTalk's own weights already have their directory in the model repository.
            download_dir = AVATAR_WEIGHTS if "/" in filename else target.parent
            print(f"Загружаю {repo}/{filename}…", flush=True)
            hf_hub_download(repo, filename, revision=revision, local_dir=download_dir, force_download=target.exists())
            if not weight_available(target, size):
                raise OSError(f"Файл модели получен не полностью: {target}")


if __name__ == "__main__":
    if not weights_available():
        prepare_weights()
