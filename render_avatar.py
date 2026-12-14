import argparse
from contextlib import redirect_stdout
import sys
import time
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from avatar_media import BASE_RENDER_PROFILE, FACE_LANDMARKER, PORTRAIT, VIDEO_CACHE, avatar_clip, portrait_revision
from server import ROOT, CollegeDirectory
from setup_avatar import weights_available
from setup_models import MODELS, VOICE


class AvatarRenderer:
    def __init__(self):
        import imageio_ffmpeg

        from musetalk_renderer import FPS
        from portrait_motion import PortraitMotion

        self.avatar = None
        self.motion = PortraitMotion(PORTRAIT, FACE_LANDMARKER, FPS, ROOT / "data/portrait-blink.png")
        self.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        self.revision = portrait_revision()
        VIDEO_CACHE.mkdir(parents=True, exist_ok=True)

    def render_base(self, answer, audio_file, video_file):
        if self.avatar is None:
            from piper_tts import PiperVoice

            from musetalk_renderer import MuseTalkRenderer

            self.avatar = MuseTalkRenderer(PORTRAIT)
            self.voice = PiperVoice.load(MODELS / VOICE)
        with wave.open(str(audio_file), "wb") as track:
            self.voice.synthesize_wav(answer, track)
        self.avatar.speak(audio_file, video_file)

    def render(self, answer):
        output = avatar_clip(answer, self.revision)
        if output.is_file():
            return

        with TemporaryDirectory(dir=VIDEO_CACHE) as staging:
            staging = Path(staging)
            baseline = avatar_clip(answer, self.revision, BASE_RENDER_PROFILE)
            if not baseline.is_file():
                self.render_base(answer, staging / "voice.wav", staging / "base.mp4")
                (staging / "base.mp4").replace(baseline)
            video_file = staging / "avatar.mp4"
            seed = int(output.stem[:16], 16)
            self.motion.render(self.ffmpeg, baseline, video_file, seed)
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
