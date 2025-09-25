"""changepic Voice Image Generator.

A desktop Python application that listens for the wake word "rotate" and
responds to follow-on voice prompts by generating an image with OpenAI's
image APIs. The design follows the provided Software Design Specification.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import queue
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from PIL import Image

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - dependency guard
    sd = None  # type: ignore

try:
    import vosk
except Exception:  # pragma: no cover - dependency guard
    vosk = None  # type: ignore

try:
    import webrtcvad
except Exception:  # pragma: no cover - dependency guard
    webrtcvad = None  # type: ignore

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - dependency guard
    OpenAI = None  # type: ignore

DEFAULT_OPENAI_API_KEY = "REPLACE_WITH_KEY"
DEFAULT_IMAGE_SIZE = "1024x1024"
SUPPORTED_SIZES = ("512x512", "1024x1024", "2048x2048")


@dataclass(frozen=True)
class AppConfig:
    sample_rate: int = 16_000
    frame_ms: int = 30
    vad_mode: int = 3
    silence_tail_ms: int = 600
    wake_word: str = "rotate"
    max_capture_seconds: int = 8

    @property
    def frame_bytes(self) -> int:
        return int(self.sample_rate * (self.frame_ms / 1000.0) * 2)

    @property
    def frames_per_second(self) -> int:
        return 1000 // self.frame_ms


class DependencyError(RuntimeError):
    """Raised when a required dependency is missing."""


class WakeWordListener:
    """Detects the wake word using a dedicated Vosk recognizer."""

    def __init__(self, model_path: str, config: AppConfig) -> None:
        if vosk is None:
            raise DependencyError("vosk is required for wake word detection")

        self.config = config
        self.model = vosk.Model(model_path)
        grammar = json.dumps([config.wake_word])
        self.recognizer = vosk.KaldiRecognizer(self.model, config.sample_rate, grammar)
        self.lock = threading.Lock()

    def reset(self) -> None:
        with self.lock:
            self.recognizer.Reset()

    def process_frame(self, frame: bytes) -> bool:
        with self.lock:
            detected = self.recognizer.AcceptWaveform(frame)
            if detected:
                try:
                    result = json.loads(self.recognizer.Result())
                except json.JSONDecodeError:
                    result = {}
                text = (result.get("text") or "").strip().lower()
                if self.config.wake_word in text.split():
                    logging.info("Wake word detected")
                    self.recognizer.Reset()
                    return True
                self.recognizer.Reset()
        return False


class CommandRecorder:
    """Accumulates speech audio until trailing silence or timeout."""

    def __init__(self, config: AppConfig) -> None:
        if webrtcvad is None:
            raise DependencyError("webrtcvad is required for command recording")

        self.config = config
        self.vad = webrtcvad.Vad()
        self.vad.set_mode(config.vad_mode)
        self.buffer = bytearray()
        self.reset()

    def reset(self) -> None:
        self.buffer.clear()
        self.has_speech = False
        self.silence_ms = 0
        self.total_frames = 0

    def process_frame(self, frame: bytes) -> bool:
        if len(frame) == 0:
            return False
        is_speech = self.vad.is_speech(frame, self.config.sample_rate)
        self.total_frames += 1
        if is_speech:
            self.has_speech = True
            self.silence_ms = 0
            self.buffer.extend(frame)
        else:
            if self.has_speech:
                self.silence_ms += self.config.frame_ms
                self.buffer.extend(frame)
                if self.silence_ms >= self.config.silence_tail_ms:
                    logging.debug("Silence tail reached, stopping capture")
                    return True
        max_frames = self.config.max_capture_seconds * self.config.frames_per_second
        if self.total_frames >= max_frames:
            logging.debug("Max capture window reached")
            return True
        return False

    def get_audio(self) -> bytes:
        return bytes(self.buffer)


class SpeechRecognizer:
    """Performs speech-to-text using Vosk or Whisper."""

    def __init__(self, config: AppConfig, use_local: bool, model_path: str, client: Optional[OpenAI]) -> None:
        if vosk is None:
            raise DependencyError("vosk is required for speech recognition")
        self.config = config
        self.use_local = use_local
        self.client = client
        self.model = vosk.Model(model_path)

    def recognize(self, audio: bytes) -> str:
        logging.info("Transcribing audio; use_local=%s", self.use_local)
        if self.use_local or self.client is None:
            return self._recognize_local(audio)
        return self._recognize_remote(audio)

    def _recognize_local(self, audio: bytes) -> str:
        recognizer = vosk.KaldiRecognizer(self.model, self.config.sample_rate)
        recognizer.AcceptWaveform(audio)
        result = recognizer.FinalResult()
        try:
            data = json.loads(result)
        except json.JSONDecodeError:
            data = {}
        text = (data.get("text") or "").strip()
        logging.info("Local transcription result: %s", text)
        return text

    def _recognize_remote(self, audio: bytes) -> str:
        if self.client is None:
            raise RuntimeError("OpenAI client required for remote transcription")
        logging.debug("Encoding audio for Whisper transcription")
        wav_bytes = self._to_wav(audio)
        with io.BytesIO(wav_bytes) as stream:
            stream.name = "command.wav"  # Whisper requires filename-like attribute
            response = self.client.audio.transcriptions.create(
                model="whisper-1",
                file=stream,
            )
        text = getattr(response, "text", "") or ""
        logging.info("Remote transcription result: %s", text)
        return text.strip()

    def _to_wav(self, audio: bytes) -> bytes:
        with io.BytesIO() as wav_buffer:
            with wave.open(wav_buffer, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(self.config.sample_rate)
                wav_file.writeframes(audio)
            return wav_buffer.getvalue()


class ImageGenerator:
    """Generates images using the OpenAI Images API."""

    def __init__(self, client: OpenAI, default_size: str = DEFAULT_IMAGE_SIZE) -> None:
        if client is None:
            raise DependencyError("OpenAI client is required for image generation")
        self.client = client
        self.size = default_size

    def set_size(self, size: str) -> None:
        if size not in SUPPORTED_SIZES:
            raise ValueError(f"Unsupported size {size}")
        self.size = size

    def generate(self, prompt: str) -> Image.Image:
        logging.info("Requesting image for prompt: %s", prompt)
        params = {
            "model": "gpt-image-1",
            "prompt": prompt,
            "size": self.size,
        }
        quality = os.getenv("OPENAI_IMAGE_QUALITY", "medium").strip()
        if quality:
            params["quality"] = quality
        response = self.client.images.generate(**params)
        data = getattr(response, "data", None)
        if not data:
            raise RuntimeError("No image data received from OpenAI")
        image_b64 = data[0].get("b64_json") if isinstance(data[0], dict) else getattr(data[0], "b64_json", None)
        if not image_b64:
            raise RuntimeError("Image payload missing base64 data")
        binary = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(binary))
        image.load()
        return image


class AudioManager:
    """Manages microphone streaming, wake word detection, and command capture."""

    def __init__(
        self,
        config: AppConfig,
        wake_listener: WakeWordListener,
        recorder: CommandRecorder,
        on_command: Callable[[bytes], None],
    ) -> None:
        if sd is None:
            raise DependencyError("sounddevice is required for audio capture")
        self.config = config
        self.wake_listener = wake_listener
        self.recorder = recorder
        self.on_command = on_command
        self.queue: "queue.Queue[bytes]" = queue.Queue()
        self.running = threading.Event()
        self.audio_thread = threading.Thread(target=self._process_audio, daemon=True)

    def start(self) -> None:
        self.running.set()
        self.audio_thread.start()
        self.stream = sd.RawInputStream(
            samplerate=self.config.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=int(self.config.sample_rate * self.config.frame_ms / 1000),
            callback=self._audio_callback,
        )
        self.stream.start()
        logging.info("Audio stream started")

    def stop(self) -> None:
        self.running.clear()
        if hasattr(self, "stream"):
            self.stream.stop()
            self.stream.close()
        logging.info("Audio stream stopped")

    def _audio_callback(self, indata, frames, time_info, status) -> None:  # pragma: no cover - realtime audio
        if status:
            logging.warning("Audio callback status: %s", status)
        self.queue.put(bytes(indata))

    def _process_audio(self) -> None:  # pragma: no cover - realtime audio
        logging.info("Audio processing thread running")
        capturing = False
        self.recorder.reset()
        while self.running.is_set():
            try:
                frame = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if not capturing:
                if self.wake_listener.process_frame(frame):
                    capturing = True
                    self.recorder.reset()
                    logging.info("Wake word acknowledged; capturing command")
            else:
                if self.recorder.process_frame(frame):
                    audio = self.recorder.get_audio()
                    capturing = False
                    self.wake_listener.reset()
                    logging.info("Command captured (%d bytes)", len(audio))
                    if audio:
                        self.on_command(audio)
                else:
                    # Continue accumulating speech audio
                    pass


class ImagePresenter:
    """Saves generated images and displays them with Eye of GNOME."""

    def __init__(self, output_dir: Path, fullscreen: bool = True) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fullscreen = fullscreen
        self.process: Optional[subprocess.Popen[bytes]] = None

    def show(self, image: Image.Image, prompt: str) -> Path:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        safe_prompt = "".join(ch for ch in prompt if ch.isalnum() or ch in {"_", "-"})
        filename = f"changepic_{timestamp}"
        if safe_prompt:
            filename += f"_{safe_prompt[:40]}"
        path = self.output_dir / f"{filename}.jpg"
        rgb_image = image.convert("RGB")
        rgb_image.save(path, format="JPEG")
        logging.info("Saved generated image to %s", path)
        self._launch_viewer(path)
        return path

    def close(self) -> None:
        if self.process and self.process.poll() is None:
            logging.debug("Closing existing eog process")
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logging.warning("eog did not exit in time; forcing shutdown")
                self.process.kill()
        self.process = None

    def _launch_viewer(self, path: Path) -> None:
        self.close()
        cmd = ["eog", "--fullscreen" if self.fullscreen else "--maximize", str(path)]
        try:
            self.process = subprocess.Popen(cmd)
            logging.info("Launched Eye of GNOME to display %s", path)
        except FileNotFoundError:
            logging.error("Eye of GNOME (eog) not found. Install it to view images automatically.")
        except Exception as exc:
            logging.error("Failed to launch eog: %s", exc)


class Controller:
    """Coordinates audio capture, transcription, image generation, and display."""

    def __init__(
        self,
        recognizer: SpeechRecognizer,
        image_generator: ImageGenerator,
        presenter: ImagePresenter,
    ) -> None:
        self.recognizer = recognizer
        self.image_generator = image_generator
        self.presenter = presenter

    def handle_audio(self, audio: bytes) -> None:
        def worker() -> None:
            try:
                text = self.recognizer.recognize(audio)
                if not text:
                    logging.info("Heard silence after wake word. Awaiting another command.")
                    return
                logging.info("Generating image for prompt: %s", text)
                image = self.image_generator.generate(text)
                path = self.presenter.show(image, text)
                logging.info("Displayed image for prompt '%s' at %s", text, path)
            except Exception as exc:
                logging.exception("Error handling command")

        threading.Thread(target=worker, daemon=True).start()


def build_openai_client() -> Optional[OpenAI]:
    if OpenAI is None:
        logging.warning("openai SDK is not available")
        return None
    api_key = os.getenv("OPENAI_API_KEY", DEFAULT_OPENAI_API_KEY)
    if not api_key or api_key == "REPLACE_WITH_KEY":
        logging.warning("OpenAI API key not configured; remote features disabled")
        return None
    try:
        return OpenAI(api_key=api_key)
    except Exception as exc:
        logging.error("Failed to initialize OpenAI client: %s", exc)
        return None


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def main() -> None:
    setup_logging()
    config = AppConfig()
    logging.info("changepic Voice initialized. Say '%s' followed by your prompt.", config.wake_word)

    model_path = os.getenv("VOSK_MODEL_PATH", "/home/user/vosk-model-small-en-us-0.15")
    if not os.path.isdir(model_path):
        raise FileNotFoundError(
            f"Vosk model directory not found: {model_path}. Set VOSK_MODEL_PATH environment variable."
        )

    use_local = os.getenv("USE_LOCAL_STT", "true").lower() in {"1", "true", "yes"}
    client = build_openai_client()
    if client is None:
        raise DependencyError("OpenAI client required for image generation")

    requested_size = os.getenv("CHANGEPIC_IMAGE_SIZE", DEFAULT_IMAGE_SIZE)
    if requested_size not in SUPPORTED_SIZES:
        logging.warning("Unsupported CHANGEPIC_IMAGE_SIZE '%s'; using default %s", requested_size, DEFAULT_IMAGE_SIZE)
        requested_size = DEFAULT_IMAGE_SIZE

    output_dir = Path(os.getenv("CHANGEPIC_OUTPUT_DIR", "generated_images"))
    fullscreen = os.getenv("CHANGEPIC_FULLSCREEN", "true").lower() in {"1", "true", "yes"}

    wake_listener = WakeWordListener(model_path, config)
    recorder = CommandRecorder(config)
    recognizer = SpeechRecognizer(config, use_local, model_path, client)
    image_generator = ImageGenerator(client, default_size=requested_size)
    presenter = ImagePresenter(output_dir=output_dir, fullscreen=fullscreen)
    controller = Controller(recognizer, image_generator, presenter)

    audio_manager = AudioManager(
        config=config,
        wake_listener=wake_listener,
        recorder=recorder,
        on_command=controller.handle_audio,
    )

    try:
        audio_manager.start()
        logging.info("Listening for wake word '%s'...", config.wake_word)
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logging.info("Interrupted by user; shutting down.")
    finally:
        audio_manager.stop()
        presenter.close()


if __name__ == "__main__":
    main()
