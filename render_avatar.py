import argparse
from contextlib import redirect_stdout
import json
import os
import sys
import time
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from avatar_media import AVATAR_WEIGHTS, PORTRAIT, VIDEO_CACHE, avatar_clip, portrait_revision
from server import ROOT, CollegeDirectory
from setup_avatar import weights_available
from setup_models import MODELS, VOICE


class AvatarRenderer:
    def __init__(self):
        os.environ["AMPIXA_TH_WEIGHTS"] = str(AVATAR_WEIGHTS)

        import onnxruntime as ort
        from ampixa_talkinghead import Avatar
        from ampixa_talkinghead.onnx_runtime import _session_options
        from piper_tts import PiperConfig, PiperVoice

        self.avatar = Avatar(PORTRAIT, renderer="onnx-directml", network_backend="onnx")
        # Share the ONNX Runtime thread pool Ampixa initializes for its CPU models.
        voice_path = MODELS / VOICE
        voice_config = json.loads(voice_path.with_suffix(".onnx.json").read_text(encoding="utf-8"))
        self.voice = PiperVoice(
            config=PiperConfig.from_dict(voice_config),
            session=ort.InferenceSession(str(voice_path), _session_options(), providers=["CPUExecutionProvider"]),
        )
        self.revision = portrait_revision()
        VIDEO_CACHE.mkdir(parents=True, exist_ok=True)

    def render(self, answer):
        output = avatar_clip(answer, self.revision)
        if output.is_file():
            return

        with TemporaryDirectory(dir=VIDEO_CACHE) as staging:
            staging = Path(staging)
            audio_file = staging / "voice.wav"
            video_file = staging / "avatar.mp4"
            with wave.open(str(audio_file), "wb") as track:
                self.voice.synthesize_wav(answer, track)
            self.avatar.speak(audio_file, video_file, head_motion=.7, gestures="auto")
            if not video_file.is_file() or video_file.stat().st_size == 0:
                raise RuntimeError("Нейросеть не сохранила видео.")
            video_file.replace(output)


def render_requests(directory):
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        renderer = AvatarRenderer()
        for line in sys.stdin:
            entry_id = line.strip()
            entry = directory.by_id.get(entry_id)
            if entry is None:
                print("ERR", file=protocol, flush=True)
                continue
            try:
                renderer.render(entry["answer"])
            except (OSError, RuntimeError, ValueError) as error:
                print(error, file=sys.stderr, flush=True)
                print("ERR", file=protocol, flush=True)
            else:
                print("OK", file=protocol, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Сгенерировать видеореплики из фото и озвучки")
    parser.add_argument("ids", nargs="*", help="ID реплик из справки. По умолчанию весь каталог.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    directory = CollegeDirectory(ROOT / "data" / "college.json")
    for entry_id in args.ids:
        if entry_id not in directory.by_id:
            parser.error(f"Реплика {entry_id!r} не найдена в справке.")
    if not weights_available():
        parser.error("Веса нейросети отсутствуют. Запустите render_avatar.cmd.")
    if args.worker:
        render_requests(directory)
        return

    revision = portrait_revision()
    entries = [directory.by_id[entry_id] for entry_id in (args.ids or directory.by_id)]
    entries = [entry for entry in entries if not avatar_clip(entry["answer"], revision).is_file()]
    if not entries:
        print("Все выбранные видеореплики готовы.")
        return

    renderer = AvatarRenderer()
    failures = []
    for index, entry in enumerate(entries, 1):
        entry_id = entry["id"]
        start = time.monotonic()
        print(f"[{index}/{len(entries)}] Генерация {entry_id}…", flush=True)
        try:
            renderer.render(entry["answer"])
        except (OSError, RuntimeError, ValueError) as error:
            failures.append(entry_id)
            print(f"{entry_id}: {error}", file=sys.stderr, flush=True)
        else:
            print(f"[{index}/{len(entries)}] Готово {entry_id} за {time.monotonic() - start:.1f} с", flush=True)
    if failures:
        raise SystemExit(f"Сбой подготовки клипов: {', '.join(failures)}")


if __name__ == "__main__":
    main()
