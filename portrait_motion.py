import math
import subprocess
from contextlib import contextmanager
from hashlib import sha256

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image

OUTER_LIP = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
INNER_LIP = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)
EYES = (
    ((33, 161, 160, 159, 158, 157, 133), (33, 163, 144, 145, 153, 154, 133)),
    ((362, 384, 385, 386, 387, 388, 263), (362, 381, 380, 374, 373, 390, 263)),
)
LIP_TRIANGLES = tuple(
    triangle
    for outer, next_outer, inner, next_inner in zip(
        OUTER_LIP, OUTER_LIP[1:] + OUTER_LIP[:1], INNER_LIP, INNER_LIP[1:] + INNER_LIP[:1],
    )
    for triangle in ((outer, next_outer, inner), (inner, next_outer, next_inner))
)


def smoothstep(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def box(points, width, height, margin):
    x1, y1 = np.maximum(0, np.floor(points.min(axis=0) - margin)).astype(int)
    x2, y2 = np.minimum((width, height), np.ceil(points.max(axis=0) + margin)).astype(int)
    return slice(y1, y2), slice(x1, x2)


def landmarks(detector, bgr, timestamp=None):
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    result = detector.detect(image) if timestamp is None else detector.detect_for_video(image, timestamp)
    if not result.face_landmarks:
        return None
    height, width = bgr.shape[:2]
    return np.array([(p.x * width, p.y * height) for p in result.face_landmarks[0]], dtype=np.float32)


def triangle_area(points):
    u, v = points[1:] - points[0]
    return abs(u[0] * v[1] - u[1] * v[0])


class Eyelids:
    def __init__(self, points, outline, width, height):
        upper, lower = (points[list(curve)] for curve in outline)
        self.region = box(np.concatenate((upper, lower)), width, height, 7)
        rows, cols = self.region
        x = np.arange(cols.start, cols.stop, dtype=np.float32)
        y = np.arange(rows.start, rows.stop, dtype=np.float32)
        self.x, self.y = np.meshgrid(x - cols.start, y - rows.start)
        self.upper = np.interp(x, upper[:, 0], upper[:, 1]).astype(np.float32) - rows.start
        self.lower = np.interp(x, lower[:, 0], lower[:, 1]).astype(np.float32) - rows.start
        self.lower = np.maximum(self.lower, self.upper + 0.1)
        self.line = self.upper + 0.76 * (self.lower - self.upper)
        self.weight = smoothstep(np.minimum(x - upper[0, 0], upper[-1, 0] - x) / 5)

    def close(self, frame, amount):
        upper = self.upper + (self.line - self.upper) * amount * self.weight
        lower = self.lower + (self.line - self.lower) * amount * self.weight
        lower = np.maximum(lower, upper + 0.08)
        floor = self.y.shape[0] - 1
        y = np.where(
            self.y < upper,
            self.y * self.upper / np.maximum(upper, 0.1),
            np.where(
                self.y < lower,
                self.upper + (self.y - upper) * (self.lower - self.upper) / (lower - upper),
                self.lower + (self.y - lower) * (floor - self.lower) / np.maximum(floor - lower, 0.1),
            ),
        ).astype(np.float32)
        patch = frame[self.region]
        frame[self.region] = cv2.remap(patch, self.x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class PortraitMotion:
    def __init__(self, portrait, weights, fps, blink_file):
        self.photo = cv2.imread(str(portrait))
        if self.photo is None:
            raise OSError(f"Не удалось прочитать портрет: {portrait}")
        self.height, self.width = self.photo.shape[:2]
        self.weights = BaseOptions(model_asset_path=str(weights))
        self.fps = fps
        with vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=self.weights)) as detector:
            self.source = landmarks(detector, self.photo)
        if self.source is None:
            raise ValueError("Не удалось определить положение губ и век на портрете.")
        self.eyes = [Eyelids(self.source, eye, self.width, self.height) for eye in EYES]
        self.blink_texture = self.load_blink_texture(portrait, blink_file)

        self.lip_region = box(self.source[list(OUTER_LIP)], self.width, self.height, 26)
        lip_y, lip_x = self.lip_region
        origin = np.array([lip_x.start, lip_y.start], dtype=np.float32)
        self.lip_origin = origin
        self.lip_texture = self.photo[self.lip_region]
        self.source_lips = self.source - origin

        # Keep the original cheek and chin detail. The generated area starts at the lip contour.
        lip_shape = self.source[list(OUTER_LIP)]
        self.skin_region = box(np.concatenate((lip_shape, self.source[[152, 234, 454]])),
                               self.width, self.height, 45)
        skin_y, skin_x = self.skin_region
        self.skin_origin = np.array([skin_x.start, skin_y.start], dtype=np.float32)
        self.skin_texture = self.photo[self.skin_region]
        h, w = self.skin_texture.shape[:2]
        self.skin_x, self.skin_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        lip_center, chin = self.source[[17, 152]] - self.skin_origin
        lip_width = np.ptp(lip_shape[:, 0])
        self.jaw_weight = 1 - smoothstep(np.abs(self.skin_x - lip_center[0]) / (lip_width * 1.14))
        self.jaw_weight *= smoothstep((self.skin_y - lip_center[1]) / 19)
        self.jaw_weight *= 1 - smoothstep((self.skin_y - chin[1] + 9) / 22)
        # Limit the adjustment to the lower face and feather it back into the original render.
        skin_edge = np.minimum.reduce((self.skin_x, w - 1 - self.skin_x, self.skin_y, h - 1 - self.skin_y))
        self.skin_edge = smoothstep(skin_edge / 12)

        # Feather the deformation into the neck and background so the frame stays fixed.
        left, right = self.source[[234, 454], 0]
        top, chin = self.source[[10, 152], 1]
        span = right - left
        head = np.array([(left - span * .75, top - span * .65), (right + span * .75, chin + span * .65)])
        self.head_region = box(head, self.width, self.height, 0)
        rows, cols = self.head_region
        self.x, self.y = np.meshgrid(np.arange(cols.stop - cols.start, dtype=np.float32),
                                     np.arange(rows.stop - rows.start, dtype=np.float32))
        self.dx = self.x + cols.start - self.source[1, 0]
        self.dy = self.y + rows.start - self.source[1, 1]
        side = 1 - smoothstep((np.abs(self.dx) - span * .62) / (span * .58))
        above = smoothstep((self.y + rows.start - head[0, 1]) / (span * .21))
        below = 1 - smoothstep((self.y + rows.start - chin) / (span * .54))
        self.head_weight = side * above * below

    def load_blink_texture(self, portrait, blink_file):
        if not blink_file.is_file():
            return None
        with Image.open(blink_file) as image:
            same_photo = image.info.get("PortraitSHA256") == sha256(portrait.read_bytes()).hexdigest()
            if not same_photo or image.size != (self.width, self.height):
                return None
            pixels = np.array(image.convert("RGBA"))
        visible = cv2.findNonZero(pixels[:, :, 3])
        if visible is None:
            return None
        x, y, width, height = cv2.boundingRect(visible)
        region = np.s_[y:y + height, x:x + width]
        pixels = pixels[region].astype(np.float32)
        return region, pixels[:, :, 2::-1], pixels[:, :, 3:] / 255

    def blink(self, frame, amount):
        for eye in self.eyes:
            eye.close(frame, amount)
        if self.blink_texture is not None:
            region, texture, mask = self.blink_texture
            weight = mask * smoothstep((amount - .48) / .48)
            patch = frame[region]
            patch[:] = np.rint(patch * (1 - weight) + texture * weight).astype(np.uint8)

    def restore_lips(self, frame, target):
        patch = frame[self.lip_region]
        texture = np.zeros_like(patch)
        fill = np.zeros(patch.shape[:2], dtype=np.uint8)
        target = target - self.lip_origin
        for indices in LIP_TRIANGLES:
            a, b = self.source_lips[list(indices)], target[list(indices)]
            if triangle_area(a) < .6 or triangle_area(b) < .6:
                continue
            transform = cv2.getAffineTransform(a, b)
            warped = cv2.warpAffine(self.lip_texture, transform, (patch.shape[1], patch.shape[0]),
                                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            mask = np.zeros_like(fill)
            cv2.fillConvexPoly(mask, np.rint(b * 16).astype(np.int32), 255, shift=4)
            texture[mask != 0] = warped[mask != 0]
            fill |= mask

        aperture = np.linalg.norm(target[13] - target[14]) / max(1, np.linalg.norm(target[61] - target[291]))
        strength = .78 - .26 * float(smoothstep((aperture - .13) / .22))
        weight = cv2.GaussianBlur(fill, (3, 3), .60).astype(np.float32) * (strength / 255)
        covered = fill != 0
        patch[covered] = np.rint(patch[covered] * (1 - weight[covered, None]) +
                                  texture[covered] * weight[covered, None]).astype(np.uint8)

    def restore_skin(self, frame, target):
        patch = frame[self.skin_region]
        outline = np.rint((target[list(OUTER_LIP)] - self.skin_origin) * 16).astype(np.int32)
        outside = np.ones(patch.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(outside, cv2.convexHull(outline), 0, shift=4)
        distance = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
        weight = (self.skin_edge * smoothstep((distance - 4.0) / 17.0))[..., None]
        lower_lip_shift = np.clip((target[17, 1] - self.source[17, 1]) * .60, -3, 6)
        skin = cv2.remap(self.skin_texture, self.skin_x, self.skin_y - lower_lip_shift * self.jaw_weight,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        patch[:] = np.rint(patch * (1 - weight) + skin * weight).astype(np.uint8)

    def animate_head(self, frame, time, duration, phase, energy):
        envelope = float(smoothstep(min(time, duration - time) / .32))
        sway = math.sin(2.35 * time + phase)
        nod = .65 * math.sin(3.30 * time + .50 * phase) + .35 * math.sin(5.2 * time + phase)
        roll = envelope * math.radians(.58 * sway + .22 * math.sin(1.19 * time + phase))
        x = self.x + self.head_weight * (roll * self.dy - envelope * (2.9 * sway + .010 * sway * self.dy))
        y = self.y + self.head_weight * (-roll * self.dx - envelope * (1.7 * nod + 2.5 * energy))
        frame[self.head_region] = cv2.remap(frame[self.head_region], x, y, cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_REFLECT_101)

    @contextmanager
    def tracker(self):
        options = vision.FaceLandmarkerOptions(base_options=self.weights, running_mode=vision.RunningMode.VIDEO)
        with vision.FaceLandmarker.create_from_options(options) as detector:
            yield detector

    def frames(self, frames, count, energy, seed):
        rng = np.random.default_rng(seed)
        phase = rng.uniform(0, math.tau)
        duration = count / self.fps
        blink = min(duration * .52, rng.uniform(1.5, 2.6)) if duration >= 2.0 else math.inf
        with self.tracker() as detector:
            for index, frame in enumerate(frames):
                time = index / self.fps
                target = landmarks(detector, frame, round(1000 * time))
                if target is not None:
                    self.restore_skin(frame, target)
                    self.restore_lips(frame, target)
                # The upper lid closes quickly and reopens more slowly.
                blink_time = time - blink
                if 0 <= blink_time < .24:
                    amount = float(smoothstep(min(blink_time / .085, (.24 - blink_time) / .13)))
                    self.blink(frame, amount)
                elif blink_time >= .24:
                    blink += rng.uniform(2.4, 4.1)
                    if blink > duration - .3:
                        blink = math.inf
                self.animate_head(frame, time, duration, phase, energy[min(index, len(energy) - 1)])
                yield frame

    def render(self, ffmpeg, source, output, seed):
        capture = cv2.VideoCapture(str(source))
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            if count <= 0 or frame_size != (self.width, self.height) or not math.isclose(capture.get(cv2.CAP_PROP_FPS), self.fps):
                raise ValueError(f"Неподдерживаемые параметры видеоответа: {source}")

            def input_frames():
                for _ in range(count):
                    ready, frame = capture.read()
                    if not ready:
                        raise OSError(f"Не удалось прочитать все кадры видеоответа: {source}")
                    yield frame

            energy = audio_energy(ffmpeg, source, self.fps)
            command = [
                ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
                "-video_size", f"{self.width}x{self.height}", "-framerate", str(self.fps), "-i", "pipe:0",
                "-i", str(source), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "fast",
                "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(output),
            ]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                with encoder.stdin:
                    for frame in self.frames(input_frames(), count, energy, seed):
                        encoder.stdin.write(frame.tobytes())
                if encoder.wait():
                    raise OSError(f"Не удалось сохранить анимацию видеоответа: {output}")
        finally:
            capture.release()


def audio_energy(ffmpeg, audio, fps):
    pcm = subprocess.check_output([
        ffmpeg, "-v", "error", "-i", str(audio), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
    ])
    samples = np.frombuffer(pcm, dtype="<f4")
    step = 16000 // fps
    frames = np.pad(samples, (0, -len(samples) % step)).reshape(-1, step)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    window = np.hanning(15)
    smooth = np.convolve(np.pad(rms, (7, 7), mode="edge"), window / window.sum(), mode="valid")
    return np.clip(smooth / .12, 0, 1)
