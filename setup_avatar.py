from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from avatar_media import AVATAR_WEIGHTS


RELEASE = "https://huggingface.co/ampixa/talkinghead/resolve/4b65dd2b5df7c69264302a086d09dd999f26a185"
WEIGHTS = {
    "common/defaults.json": 3175,
    "common/defaults.npz": 24830,
    "common/face_landmarker.task": 3758596,
    "web/appearance.onnx": 2759816,
    "web/decoder.onnx": 31097525,
    "web/hubert_body.onnx": 35284216,
    "web/hubert_out.onnx": 1055323,
    "web/lmdm.onnx": 39069985,
    "web/motion_extractor.onnx": 32951664,
    "web/stitch.onnx": 192562,
    "web/warp.onnx": 25503037,
}


def weights_available():
    return all((AVATAR_WEIGHTS / path).is_file()
               and (AVATAR_WEIGHTS / path).stat().st_size == size
               for path, size in WEIGHTS.items())


def download_weight(item):
    path, size = item
    destination = AVATAR_WEIGHTS / path
    if destination.is_file() and destination.stat().st_size == size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        file = Path(temp) / destination.name
        print(f"Загрузка {path}…", flush=True)
        with urlopen(f"{RELEASE}/{path}", timeout=90) as response, file.open("wb") as target:
            shutil.copyfileobj(response, target, length=1024 * 1024)
        if file.stat().st_size != size:
            raise OSError(f"Файл получен не полностью: {path}")
        file.replace(destination)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download_weight, WEIGHTS.items()))
