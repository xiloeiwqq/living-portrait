from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile


MODELS = Path(__file__).resolve().parent / "models"
VOSK_MODEL = "vosk-model-small-ru-0.22"
VOICE = "ru_RU-dmitri-medium.onnx"
VOICE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/ru/ru_RU/dmitri/medium"


def main():
    MODELS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=MODELS) as temporary:
        staging = Path(temporary)
        if not (MODELS / VOSK_MODEL / "am" / "final.mdl").is_file():
            print("Загрузка модели распознавания Vosk…", flush=True)
            archive = staging / "vosk.zip"
            urlretrieve(f"https://alphacephei.com/vosk/models/{VOSK_MODEL}.zip", archive)
            with ZipFile(archive) as model_zip:
                model_zip.extractall(staging)
            (staging / VOSK_MODEL).replace(MODELS / VOSK_MODEL)

        for filename in (VOICE, f"{VOICE}.json"):
            if not (MODELS / filename).is_file():
                print(f"Загрузка {filename}…", flush=True)
                download = staging / filename
                urlretrieve(f"{VOICE_URL}/{filename}", download)
                download.replace(MODELS / filename)
    print("Локальные речевые модели готовы.")


if __name__ == "__main__":
    main()

