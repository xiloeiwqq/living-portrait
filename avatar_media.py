from hashlib import sha256
from pathlib import Path
from queue import Queue
import os
import subprocess
import threading
import time

from setup_models import MODELS, VOICE


PORTRAIT = Path(__file__).resolve().parent / "public" / "assets" / "portrait.png"
VIDEO_CACHE = MODELS / "avatar" / "videos"
MUSETALK_ROOT = MODELS / "musetalk"
MUSETALK_SOURCE = MUSETALK_ROOT / "upstream"
AVATAR_WEIGHTS = MUSETALK_SOURCE / "models"
AVATAR_PYTHON = MUSETALK_ROOT / "runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
BASE_RENDER_PROFILE = "musetalk-1.5-b32b9e5-fp16-25fps"
RENDER_PROFILE = BASE_RENDER_PROFILE + "-portrait-motion-1"
FACE_LANDMARKER = MUSETALK_ROOT / "face_landmarker.task"


def portrait_revision():
    return sha256(PORTRAIT.read_bytes()).digest()


def avatar_clip(answer, photo_revision, profile=None):
    digest = sha256(photo_revision)
    for value in (profile or RENDER_PROFILE, VOICE, answer):
        digest.update(b"\0")
        digest.update(value.encode("utf-8"))
    return VIDEO_CACHE / f"{digest.hexdigest()}.mp4"


class AvatarJobs:
    def __init__(self, root, enabled):
        self.root = root
        self.python = AVATAR_PYTHON
        self.enabled = enabled and self.python.is_file()
        self.pending = set()
        self.failed_until = {}
        self.queue = Queue()
        self.lock = threading.Lock()
        self.thread = None
        self.process = None

    def prepare(self, entry_id):
        with self.lock:
            if not self.enabled or self.failed_until.get(entry_id, 0) > time.monotonic():
                return False
            if self.thread is None:
                self.thread = threading.Thread(target=self._serve, daemon=True)
                self.thread.start()
            if entry_id not in self.pending:
                self.pending.add(entry_id)
                self.queue.put(entry_id)
        return True

    def _render(self, entry_id):
        with self.lock:
            if not self.enabled:
                return False
            if self.process is None or self.process.poll() is not None:
                log = VIDEO_CACHE.parent / "renderer.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("ab") as errors:
                    self.process = subprocess.Popen(
                        [self.python, "-u", "-X", "utf8", self.root / "render_avatar.py", "--worker"],
                        cwd=self.root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=errors, text=True, encoding="utf-8",
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
            worker = self.process
        deadline = threading.Timer(90, worker.kill)
        deadline.daemon = True
        deadline.start()
        try:
            worker.stdin.write(f"{entry_id}\n")
            worker.stdin.flush()
            for line in worker.stdout:
                status = line.strip()
                if status in {"OK", "ERR"}:
                    return status == "OK"
            return False
        finally:
            deadline.cancel()

    def _serve(self):
        while (entry_id := self.queue.get()) is not None:
            try:
                ready = self._render(entry_id)
            except OSError:
                ready = False
            with self.lock:
                self.pending.discard(entry_id)
                if not ready:
                    self.failed_until[entry_id] = time.monotonic() + 60

    def close(self):
        with self.lock:
            self.enabled = False
            self.queue.put(None)
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
