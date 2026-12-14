import json
import subprocess
import sys

import cv2
import imageio_ffmpeg
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from avatar_media import AVATAR_WEIGHTS, MUSETALK_SOURCE

FPS = 25
BATCH_SIZE = 8


def face_box(frame):
    # MuseTalk runs DWPose over the full image and centers the crop at the nose.
    height, width = frame.shape[:2]
    model_width, model_height = 288, 384
    crop_width = max(width, height * model_width / model_height) * 1.25
    scale = model_width / crop_width
    transform = np.array([
        [scale, 0, (model_width - width * scale) / 2],
        [0, scale, (model_height - height * scale) / 2],
    ], dtype=np.float32)
    image = cv2.warpAffine(frame, transform, (model_width, model_height))
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    deviation = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    normalized = ((rgb - mean) / deviation).transpose(2, 0, 1)[None]

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    model = str(AVATAR_WEIGHTS / "dwpose/dw-ll_ucoco_384.onnx")
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    x_probs, y_probs = session.run(None, {session.get_inputs()[0].name: normalized})
    # The COCO WholeBody format stores the 68 face points after the first 23 points.
    xs = x_probs[0, 23:91].argmax(axis=-1)
    ys = y_probs[0, 23:91].argmax(axis=-1)
    points = np.column_stack((xs, ys)) / 2
    inverse = cv2.invertAffineTransform(transform)
    points = (points @ inverse[:, :2].T + inverse[:, 2]).astype(int)
    chin = int(points[:, 1].max())
    nose = int(points[29, 1])
    left = max(0, int(points[:, 0].min()))
    right = min(width, int(points[:, 0].max()))
    top = max(0, 2 * nose - chin)
    bottom = min(height, chin + 10)
    if right <= left or bottom <= top:
        raise ValueError("DWPose не удалось определить область лица на портрете.")
    return left, top, right, bottom


def load_unet(device, dtype):
    from diffusers import UNet2DConditionModel

    directory = AVATAR_WEIGHTS / "musetalkV15"
    config = json.loads((directory / "musetalk.json").read_text(encoding="utf-8"))
    with torch.device("meta"):
        model = UNet2DConditionModel(**config)
    weights = torch.load(directory / "unet.pth", map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(weights, assign=True)
    return model.to(device=device, dtype=dtype).eval()


def build_face_parser():
    from unittest.mock import patch

    from musetalk.utils.face_parsing import FaceParsing
    from musetalk.utils.face_parsing.model import BiSeNet
    from musetalk.utils.face_parsing.resnet import Resnet18

    class KioskFaceParsing(FaceParsing):
        def model_init(self):
            # The complete checkpoint also contains the ResNet backbone.
            with patch.object(Resnet18, "init_weight", return_value=None):
                network = BiSeNet(None)
            path = AVATAR_WEIGHTS / "face-parse-bisent/79999_iter.pth"
            network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            return network.cuda().eval()

    return KioskFaceParsing(left_cheek_width=90, right_cheek_width=90)


class MuseTalkRenderer:
    @torch.inference_mode()
    def __init__(self, portrait):
        sys.path.insert(0, str(MUSETALK_SOURCE))
        from transformers import WhisperModel

        from musetalk.models.unet import PositionalEncoding
        from musetalk.models.vae import VAE
        from musetalk.utils.audio_processor import AudioProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("Для MuseTalk нужна видеокарта NVIDIA с доступной CUDA.")
        self.device = torch.device("cuda:0")
        self.dtype = torch.float16
        torch.manual_seed(1024)
        torch.set_num_threads(4)
        self.frame = cv2.imread(str(portrait))
        if self.frame is None:
            raise OSError(f"Не удалось прочитать портрет: {portrait}")
        self.box = face_box(self.frame)
        x1, y1, x2, y2 = self.box
        crop = cv2.resize(self.frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
        self.vae = VAE(model_path=str(AVATAR_WEIGHTS / "sd-vae"), use_float16=True)
        self.source_latents = self.vae.get_latents_for_unet(crop)
        whisper_path = str(AVATAR_WEIGHTS / "whisper")
        self.audio_processor = AudioProcessor(whisper_path)
        self.whisper = WhisperModel.from_pretrained(whisper_path, torch_dtype=self.dtype).to(self.device).eval()
        self.model = load_unet(self.device, self.dtype)
        self.position = PositionalEncoding(d_model=384).to(device=self.device, dtype=self.dtype)
        self.timestep = torch.tensor([0], device=self.device)
        self.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        # The input photo is the same on every frame, so its mask is reusable.
        self.mask = self._face_mask()

    def _face_mask(self):
        from musetalk.utils.blending import get_crop_box

        expanded, _ = get_crop_box(self.box, 1.5)
        image = Image.fromarray(self.frame[:, :, ::-1]).crop(expanded)
        return build_face_parser()(image, mode="jaw")

    def _frames(self, audio):
        from musetalk.utils.blending import get_image
        from musetalk.utils.utils import datagen

        features, length = self.audio_processor.get_audio_feature(str(audio))
        conditions = self.audio_processor.get_whisper_chunk(
            features, self.device, self.dtype, self.whisper, length, fps=FPS,
        )
        x1, y1, x2, y2 = self.box
        batches = datagen(conditions, [self.source_latents], batch_size=BATCH_SIZE, device=self.device)
        last_frame = None
        for sound, latents in batches:
            predicted = self.model(latents, self.timestep, encoder_hidden_states=self.position(sound)).sample
            for face in self.vae.decode_latents(predicted):
                face = cv2.resize(face, (x2 - x1, y2 - y1))
                composed = get_image(self.frame, face, self.box, mode="jaw", fp=lambda _image, mode: self.mask)
                last_frame = composed.tobytes()
                yield last_frame
        if last_frame is not None and len(conditions) * 16000 < length * FPS:
            yield last_frame

    @torch.inference_mode()
    def speak(self, audio, output):
        height, width = self.frame.shape[:2]
        command = [
            self.ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", "pipe:0",
            "-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(output),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin:
                for frame in self._frames(audio):
                    encoder.stdin.write(frame)
            if encoder.wait():
                raise RuntimeError("FFmpeg не смог сохранить видеоответ.")
