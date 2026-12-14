import argparse
import io
import json
import re
import threading
import unicodedata
import wave
from dataclasses import dataclass
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from avatar_media import AvatarJobs, avatar_clip, portrait_revision
from setup_avatar import weights_available
from setup_models import MODELS, VOICE, VOSK_MODEL


ROOT = Path(__file__).resolve().parent
SAMPLE_RATE = 16000
MAX_AUDIO_BYTES = SAMPLE_RATE * 2 * 15
MAX_QUESTION_LENGTH = 240


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    text = re.sub(r"\b(?:sky\s*eng|скай\s*энг|скай\s*енг)\b", "скайэнг", text)
    text = " ".join(re.findall(r"[а-яa-z0-9]+", text))
    text = re.sub(r"^(?:(?:здравствуйте|привет|добрый день|скажите|подскажите|пожалуйста) )+", "", text)
    return text.removesuffix(" пожалуйста")


class CollegeDirectory:
    def __init__(self, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.fallback = {"id": "fallback", "answer": data["fallback"], "source": None}
        self.by_id = {"fallback": self.fallback}
        self.by_phrase = {}
        self.suggestions = []
        self.questions = []
        for entry in data["entries"]:
            entry_id = entry["id"]
            if not re.fullmatch(r"[a-z0-9-]+", entry_id) or entry_id in self.by_id:
                raise ValueError(f"Недопустимый или повторяющийся ID ответа: {entry_id}")
            source = {"title": data["source"], "section": entry["section"]}
            if url := entry.get("url"):
                parsed = urlsplit(url)
                if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
                    raise ValueError(f"Неверная HTTPS-ссылка на источник для ответа: {entry_id}")
                source["url"] = url
            self.by_id[entry_id] = {
                "id": entry_id,
                "answer": entry["answer"],
                "source": source,
            }
            if entry.get("suggest", True):
                self.suggestions.append(entry["question"])
            self.questions.append({
                "category": entry.get("category", "О колледже"),
                "question": entry["question"],
                "aliases": entry["aliases"],
            })
            for phrase in [entry["question"], *entry["aliases"]]:
                key = normalize(phrase)
                previous = self.by_phrase.setdefault(key, entry_id)
                if not key or previous != entry_id:
                    raise ValueError(f"Неоднозначная формулировка в справке: {phrase}")

    def lookup(self, question):
        entry_id = self.by_phrase.get(normalize(question), "fallback")
        return self.by_id[entry_id]


@dataclass(frozen=True)
class SpokenAnswer:
    audio: bytes
    timings: list[tuple[float, str]]


class SpeechService:
    def __init__(self):
        self.model = None
        self.voice = None
        self.recognizer_type = None
        self.voice_cache = {}
        self.recognition_lock = threading.Lock()
        self.voice_lock = threading.Lock()

    def transcribe(self, audio):
        if len(audio) < SAMPLE_RATE:
            return ""
        if self.model is None:
            with self.recognition_lock:
                if self.model is None:
                    from vosk import KaldiRecognizer, Model, SetLogLevel
                    SetLogLevel(-1)
                    self.recognizer_type = KaldiRecognizer
                    self.model = Model(str(MODELS / VOSK_MODEL))

        # A fresh recognizer owns just this recording.
        recognizer = self.recognizer_type(self.model, SAMPLE_RATE)
        recognizer.SetWords(True)
        words = []
        for offset in range(0, len(audio), 8000):
            if recognizer.AcceptWaveform(audio[offset:offset + 8000]):
                words.extend(json.loads(recognizer.Result()).get("result", []))
        words.extend(json.loads(recognizer.FinalResult()).get("result", []))
        if not words or sum(word["conf"] for word in words) / len(words) < 0.68:
            return ""
        transcript = " ".join(word["word"] for word in words)
        return transcript[:MAX_QUESTION_LENGTH]

    def speak(self, entry):
        # The cache only contains audio generated from static directory entries.
        with self.voice_lock:
            entry_id = entry["id"]
            if entry_id not in self.voice_cache:
                if self.voice is None:
                    from piper_tts import PiperVoice
                    self.voice = PiperVoice.load(MODELS / VOICE, include_alignments=True)
                with io.BytesIO() as sound:
                    with wave.open(sound, "wb") as track:
                        alignments = self.voice.synthesize_wav(entry["answer"], track, include_alignments=True)
                    timings = []
                    samples = 0
                    for part in alignments or ():
                        if part.num_samples > 0:
                            samples += int(part.num_samples)
                            timings.append((samples / self.voice.config.sample_rate, part.phoneme))
                    self.voice_cache[entry_id] = SpokenAnswer(sound.getvalue(), timings)
            return self.voice_cache[entry_id]


class RequestError(Exception):
    def __init__(self, status, message):
        self.status = status
        self.message = message


class KioskHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "public"), **kwargs)

    def log_message(self, _format, *_args):
        # No request or visitor data goes to the console or a log file.
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; frame-ancestors 'none'")
        self.send_header("Permissions-Policy", "microphone=(self), camera=()")
        super().end_headers()

    def send_data(self, status, mime, content):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status, data):
        self.send_data(status, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode())

    def read_body(self, limit):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > limit:
            raise RequestError(400, "Неверный размер запроса.")
        data = self.rfile.read(length)
        if len(data) != length:
            raise RequestError(400, "Не удалось получить запрос целиком.")
        return data

    def do_GET(self):
        try:
            if self.path == "/api/suggestions":
                self.send_json(200, {"questions": self.server.directory.suggestions})
            elif self.path == "/api/questions":
                self.send_json(200, {"questions": self.server.directory.questions})
            elif self.path.startswith("/api/avatar/"):
                entry_id = self.path.removeprefix("/api/avatar/")
                entry = self.server.directory.by_id.get(entry_id)
                if entry is None:
                    raise RequestError(404, "Реплика не найдена.")
                clip = avatar_clip(entry["answer"], self.server.photo_revision)
                try:
                    video = clip.read_bytes()
                except FileNotFoundError:
                    if not self.server.avatar_jobs.prepare(entry_id):
                        raise RequestError(404, "Видео для этой реплики пока не подготовлено.") from None
                    self.send_json(202, {"status": "rendering"})
                else:
                    self.send_data(200, "video/mp4", video)
            elif self.path.startswith(("/api/voice/", "/api/voice-timing/")):
                _, _api, route, entry_id = self.path.split("/", 3)
                entry = self.server.directory.by_id.get(entry_id)
                if entry is None:
                    raise RequestError(404, "Реплика не найдена.")
                speech = self.server.speech.speak(entry)
                if route == "voice":
                    self.send_data(200, "audio/wav", speech.audio)
                else:
                    self.send_json(200, {"timings": speech.timings})
            else:
                super().do_GET()
        except RequestError as error:
            self.send_json(error.status, {"error": error.message})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ImportError, OSError, RuntimeError, ValueError):
            self.send_json(503, {"error": "Озвучка сейчас недоступна."})

    def do_POST(self):
        try:
            if self.path == "/api/transcribe":
                audio = self.read_body(MAX_AUDIO_BYTES)
                if len(audio) % 2:
                    raise RequestError(400, "Неверный формат записи.")
                transcript = self.server.speech.transcribe(audio)
                self.send_json(200, {"text": transcript})
            elif self.path == "/api/answer":
                payload = json.loads(self.read_body(2048))
                question = payload.get("question") if isinstance(payload, dict) else None
                if not isinstance(question, str) or not 1 <= len(question.strip()) <= MAX_QUESTION_LENGTH:
                    raise RequestError(400, "Введите вопрос длиной до 240 символов.")
                self.send_json(200, self.server.directory.lookup(question))
            else:
                raise RequestError(404, "Запрос не найден.")
        except RequestError as error:
            self.send_json(error.status, {"error": error.message})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.send_json(400, {"error": "Неверный формат запроса."})
        except (ImportError, OSError, RuntimeError, ValueError):
            self.send_json(503, {"error": "Сервис сейчас недоступен. Попробуйте ещё раз."})


def main():
    parser = argparse.ArgumentParser(description="Локальный киоск «Живой портрет»")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), KioskHandler) as server:
        server.directory = CollegeDirectory(ROOT / "data" / "college.json")
        server.speech = SpeechService()
        server.photo_revision = portrait_revision()
        server.avatar_jobs = AvatarJobs(ROOT, weights_available())
        print(f"Живой портрет открыт на http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.avatar_jobs.close()


if __name__ == "__main__":
    main()
