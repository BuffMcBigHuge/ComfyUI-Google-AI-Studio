"""
Google AI Studio Nodes for ComfyUI
https://github.com/BuffMcBigHuge/ComfyUI-Google-AI-Studio

Updated November 2026 for the current Gemini API:
  * Text: Gemini 4 Argon, Gemini 3.8 Flash, Gemini 3.6 Flash, 3.5 Flash-Lite, 3.1
  * Images: Nano Banana 2.1 / 2 / 2 Lite / Pro (Imagen is shut down)
  * Speech: Gemini 3.8 Flash TTS / Flash-Lite TTS
  * Vision: image understanding / tagging
  * Model listing + per-node model overrides
"""

import base64
import io
import os
import time
import wave
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    from google import genai
    from google.genai import types

    GOOGLE_AI_AVAILABLE = True
except ImportError:
    GOOGLE_AI_AVAILABLE = False
    print(
        "Google Gen AI SDK not available. Please install with: "
        "pip install google-genai>=2.25.0"
    )


# ---------------------------------------------------------------------------
# Model catalog (November 2026)
# ---------------------------------------------------------------------------

DEFAULT_TEXT_MODEL = "gemini-3.8-flash"
TEXT_MODELS = [
    "gemini-4-argon",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    # Legacy 2.5 models. 2.5 Pro/Flash are deprecated and auto-route on
    # December 1, 2026; they remain selectable so old workflows still load.
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
]

DEFAULT_IMAGE_MODEL = "gemini-nano-banana-2.1"
IMAGE_MODELS = [
    "gemini-nano-banana-2.1",       # Nano Banana 2.1 (default)
    "gemini-3.1-flash-image",       # Nano Banana 2
    "gemini-3.1-flash-lite-image",  # Nano Banana 2 Lite (1K only)
    "gemini-3-pro-image",           # Nano Banana Pro
    "gemini-2.5-flash-image",       # Nano Banana (legacy, shuts down Mar 2027)
]

DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
TTS_MODELS = [
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
    # Legacy preview models (shut down November 17, 2026).
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
    "gemini-2.5-pro-preview-tts",
]

DEFAULT_VIDEO_MODEL = "gemini-omni-1.2-flash"
VIDEO_MODELS = [
    "gemini-omni-1.2-flash",
    "gemini-omni-1.1-flash",  # routes to 1.2 on December 3, 2026
]

# 30 prebuilt studio voices (same names for 2.5 and 3.8 TTS).
VOICES = [
    "Zephyr (Bright)", "Puck (Upbeat)", "Charon (Informative)",
    "Kore (Firm)", "Fenrir (Excitable)", "Leda (Youthful)",
    "Orus (Firm)", "Aoede (Breezy)", "Callirrhoe (Easy-going)",
    "Autonoe (Bright)", "Enceladus (Breathy)", "Iapetus (Clear)",
    "Umbriel (Easy-going)", "Algieba (Smooth)", "Despina (Smooth)",
    "Erinome (Clear)", "Algenib (Gravelly)", "Rasalgethi (Informative)",
    "Laomedeia (Upbeat)", "Achernar (Soft)", "Alnilam (Firm)",
    "Schedar (Even)", "Gacrux (Mature)", "Pulcherrima (Forward)",
    "Achird (Friendly)", "Zubenelgenubi (Casual)", "Vindemiatrix (Gentle)",
    "Sadachbia (Lively)", "Sadaltager (Knowledgeable)", "Sulafat (Warm)",
]

THINKING_LEVELS = ["default", "low", "medium", "high"]

ASPECT_RATIOS_ALL = [
    "1:1", "1:4", "1:8", "2:3", "3:2", "3:4", "4:1",
    "4:3", "4:5", "5:4", "8:1", "9:16", "16:9", "21:9",
]
ASPECT_RATIOS_STANDARD = [
    "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9",
]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _resolve_api_key(api_key: str) -> str:
    key = (api_key or "").strip()
    if key:
        return key
    for env_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        env_value = os.environ.get(env_name, "").strip()
        if env_value:
            return env_value
    raise ValueError(
        "API key is required. Enter one in the node or set the "
        "GOOGLE_API_KEY / GEMINI_API_KEY environment variable. "
        "Get a key from https://aistudio.google.com/"
    )


def _get_client(api_key: str):
    if not GOOGLE_AI_AVAILABLE:
        raise RuntimeError(
            "Google Gen AI SDK is not installed. Run "
            "'pip install -r requirements.txt' (google-genai>=2.25.0)."
        )
    # Pass the key per client instead of mutating os.environ, so multiple
    # nodes with different keys can run in the same process. Disable the SDK's
    # own retries: a 429 with a server-provided multi-hour delay would
    # otherwise leave a ComfyUI job hanging. Our helpers retry 5xx briefly.
    return genai.Client(
        api_key=_resolve_api_key(api_key),
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )


def _resolve_model(model: str, override: str = "") -> str:
    override = (override or "").strip()
    return override or model


def _format_error(exc: Exception) -> str:
    message = str(exc) or exc.__class__.__name__
    for attr in ("code", "status", "details"):
        value = getattr(exc, attr, None)
        if value and str(value) not in message:
            message += f" [{attr}: {value}]"
    if len(message) > 2000:
        message = message[:2000] + "..."
    return message


def _thinking_config(level: str):
    if not level or level == "default":
        return None
    return types.ThinkingConfig(thinking_level=level.upper())


def _generate_config(**kwargs) -> "types.GenerateContentConfig":
    # These nodes never use function calling; disable the SDK's automatic
    # function calling so it does not add extra round trips or warnings.
    kwargs.setdefault(
        "automatic_function_calling",
        types.AutomaticFunctionCallingConfig(disable=True),
    )
    return types.GenerateContentConfig(**kwargs)


def _is_transient_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    return code in (500, 502, 503, 504) or status in (
        "INTERNAL",
        "UNAVAILABLE",
        "DEADLINE_EXCEEDED",
    )


def _generate_content_with_retry(client, attempts: int = 3, **kwargs):
    delay = 2.0
    for attempt in range(1, attempts + 1):
        try:
            return client.models.generate_content(**kwargs)
        except Exception as exc:
            if attempt >= attempts or not _is_transient_error(exc):
                raise
            print(
                "[Google AI Studio] Transient API error "
                f"({_format_error(exc)[:200]}); retrying in {delay:.0f}s "
                f"({attempt}/{attempts})..."
            )
            time.sleep(delay)
            delay *= 2


def _require_speech_metadata() -> None:
    if not hasattr(types, "SpeechMetadata"):
        raise RuntimeError(
            "Gemini 3.8 TTS requires google-genai >= 2.25.0. "
            "Upgrade with: pip install --upgrade \"google-genai>=2.25.0\""
        )


def _create_interaction_with_retry(client, attempts: int = 3, **kwargs):
    delay = 2.0
    for attempt in range(1, attempts + 1):
        try:
            return client.interactions.create(**kwargs)
        except Exception as exc:
            if attempt >= attempts or not _is_transient_error(exc):
                raise
            print(
                "[Google AI Studio] Transient API error "
                f"({_format_error(exc)[:200]}); retrying in {delay:.0f}s "
                f"({attempt}/{attempts})..."
            )
            time.sleep(delay)
            delay *= 2


def _supports_temperature(model: str) -> bool:
    # temperature/top_p/top_k are deprecated from Gemini 3.6 onward and are
    # ignored (soon rejected). Only send them to legacy 1.x/2.x models.
    return model.startswith(("gemini-1.", "gemini-2."))


def _voice_name(voice: str) -> str:
    return voice.split(" (")[0] if " (" in voice else voice


def _voice_config(voice: str, custom_voice_id: str = ""):
    custom_voice_id = (custom_voice_id or "").strip()
    if custom_voice_id:
        return types.VoiceConfig(voice=custom_voice_id)
    return types.VoiceConfig(
        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=_voice_name(voice))
    )


def _response_text(response) -> str:
    text = getattr(response, "text", None)
    if text:
        return text
    chunks: List[str] = []
    for candidate in response.candidates or []:
        if not candidate.content or not candidate.content.parts:
            continue
        for part in candidate.content.parts:
            if part.text and not part.thought:
                chunks.append(part.text)
    return "".join(chunks)


def _blocked_message(response) -> str:
    feedback = getattr(response, "prompt_feedback", None)
    if feedback:
        block_reason = getattr(feedback, "block_reason", None)
        if block_reason:
            return f"Request blocked: {block_reason}"
        ratings = getattr(feedback, "safety_ratings", None) or []
        blocked = [str(r.category) for r in ratings if getattr(r, "blocked", False)]
        if blocked:
            return "Content blocked by safety filters: " + ", ".join(blocked)
    return "No candidates were returned by the model."


def _extract_audio_bytes(response) -> bytes:
    if not response.candidates:
        raise RuntimeError(_blocked_message(response))
    for candidate in response.candidates:
        if not candidate.content or not candidate.content.parts:
            continue
        for part in candidate.content.parts:
            if part.inline_data and part.inline_data.data:
                return part.inline_data.data
    raise RuntimeError(
        "The model returned no audio. Finish reason: "
        f"{getattr(response.candidates[0], 'finish_reason', 'unknown')}"
    )


def _tensor_batch_to_png_bytes(image_tensor) -> List[bytes]:
    """Convert a ComfyUI IMAGE tensor [B,H,W,C] to a list of PNG byte strings."""
    from PIL import Image

    if image_tensor is None:
        return []
    if len(image_tensor.shape) == 3:
        image_tensor = image_tensor.unsqueeze(0)

    encoded: List[bytes] = []
    for index in range(image_tensor.shape[0]):
        array = (
            image_tensor[index].detach().cpu().numpy() * 255.0
        ).clip(0, 255).astype(np.uint8)
        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)
        elif array.shape[-1] == 4:
            array = array[..., :3]
        buffer = io.BytesIO()
        Image.fromarray(array, "RGB").save(buffer, format="PNG")
        encoded.append(buffer.getvalue())
    return encoded


def _image_bytes_to_tensor(data: bytes):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        array = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def _decode_audio(data: bytes) -> Tuple[np.ndarray, int]:
    """Decode WAV (3.8 TTS) or raw 24 kHz/16-bit PCM (legacy TTS) to mono float32."""
    if data[:4] == b"RIFF":
        with wave.open(io.BytesIO(data), "rb") as wav_file:
            channels = wav_file.getnchannels()
            rate = wav_file.getframerate()
            width = wav_file.getsampwidth()
            frames = wav_file.readframes(wav_file.getnframes())
    else:
        channels, rate, width, frames = 1, 24000, 2, data

    if width == 1:
        samples = (
            np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0
        ) / 128.0
    elif width == 2:
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
        values = np.where(values & 0x800000, values - 0x1000000, values)
        samples = values.astype(np.float32) / 8388608.0
    else:
        samples = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0

    if channels > 1:
        usable = (samples.size // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)
    return samples.astype(np.float32, copy=False), int(rate)


def _audio_dict_from_samples(samples: np.ndarray, rate: int) -> Dict[str, Any]:
    waveform = torch.from_numpy(
        np.array(samples, dtype=np.float32, copy=True)
    ).reshape(1, 1, -1)
    return {"waveform": waveform, "sample_rate": int(rate)}


def _audio_frame_to_float(frame) -> np.ndarray:
    """Convert a PyAV AudioFrame to a float32 (channels, samples) array."""
    array = frame.to_ndarray()
    fmt_name = frame.format.name
    if fmt_name.startswith("s16"):
        array = array.astype(np.float32) / 32768.0
    elif fmt_name.startswith("s32"):
        array = array.astype(np.float32) / 2147483648.0
    elif fmt_name.startswith("u8"):
        array = (array.astype(np.float32) - 128.0) / 128.0
    else:
        array = array.astype(np.float32)

    channels = frame.layout.nb_channels
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if frame.format.is_planar:
        if array.shape[0] != channels:
            array = array.reshape(channels, -1)
    else:
        array = array.reshape(-1, channels).T
    return array


def _decode_video_bytes(
    data: bytes, frame_step: int = 1, max_side: int = 0
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Decode an MP4 to a ComfyUI IMAGE batch [F,H,W,C] and an AUDIO dict."""
    try:
        import av
    except ImportError as exc:
        raise RuntimeError(
            "PyAV is required to decode generated video. Install it with: pip install av"
        ) from exc

    from PIL import Image

    container = av.open(io.BytesIO(data))
    if not container.streams.video:
        container.close()
        raise RuntimeError("The generated file contains no video stream.")

    video_stream = container.streams.video[0]
    audio_stream = container.streams.audio[0] if container.streams.audio else None
    fps = float(video_stream.average_rate or 24)
    frame_step = max(1, int(frame_step))

    frames: List[np.ndarray] = []
    audio_chunks: List[np.ndarray] = []
    audio_rate = 24000
    total_video_frames = 0

    streams = [stream for stream in (video_stream, audio_stream) if stream is not None]
    try:
        for packet in container.demux(*streams):
            for frame in packet.decode():
                if isinstance(frame, av.VideoFrame):
                    index = total_video_frames
                    total_video_frames += 1
                    if index % frame_step != 0:
                        continue
                    array = frame.to_ndarray(format="rgb24")
                    if max_side and max(array.shape[:2]) > max_side:
                        height, width = array.shape[:2]
                        scale = max_side / float(max(height, width))
                        array = np.array(
                            Image.fromarray(array).resize(
                                (
                                    max(1, round(width * scale)),
                                    max(1, round(height * scale)),
                                ),
                                Image.LANCZOS,
                            )
                        )
                    frames.append(array)
                elif isinstance(frame, av.AudioFrame):
                    audio_chunks.append(_audio_frame_to_float(frame))
                    audio_rate = int(frame.sample_rate or audio_rate)
    finally:
        container.close()

    if not frames:
        raise RuntimeError("The generated video contained no decodable frames.")

    frame_tensor = torch.from_numpy(
        np.stack(frames).astype(np.float32) / 255.0
    )

    if audio_chunks:
        samples = np.concatenate(audio_chunks, axis=1)
        waveform = torch.from_numpy(
            np.array(samples, dtype=np.float32, copy=True)
        ).unsqueeze(0)
    else:
        duration_seconds = total_video_frames / fps if fps else 0.0
        waveform = torch.zeros(1, 1, max(1, int(duration_seconds * audio_rate)))

    return frame_tensor, {"waveform": waveform, "sample_rate": int(audio_rate)}


def _download_file_uri(client, uri: str, timeout_seconds: int = 600) -> bytes:
    """Poll a generated Files API URI until ACTIVE, then download its bytes."""
    file_name = uri.split("?")[0].rstrip("/").split("/")[-1]
    name = file_name if file_name.startswith("files/") else f"files/{file_name}"
    deadline = time.time() + timeout_seconds

    while True:
        info = client.files.get(name=name)
        state = getattr(info, "state", None)
        state_name = getattr(state, "name", None) or str(state or "")
        if state_name == "ACTIVE":
            break
        if state_name == "FAILED":
            raise RuntimeError("Video processing failed on Google's side.")
        if time.time() >= deadline:
            raise RuntimeError(
                "Timed out waiting for the generated video to become ACTIVE."
            )
        time.sleep(5)

    data = client.files.download(file=uri)
    if not data:
        raise RuntimeError("Downloading the generated video returned no data.")
    return data


def _extract_video_bytes(client, interaction) -> bytes:
    video = getattr(interaction, "output_video", None)
    if video is not None:
        data = getattr(video, "data", None)
        if data:
            return base64.b64decode(data)
        uri = getattr(video, "uri", None)
        if uri:
            return _download_file_uri(client, uri)

    for step in getattr(interaction, "steps", None) or []:
        for block in getattr(step, "content", None) or []:
            if getattr(block, "type", None) != "video":
                continue
            data = getattr(block, "data", None)
            if data:
                return base64.b64decode(data)
            uri = getattr(block, "uri", None)
            if uri:
                return _download_file_uri(client, uri)

    raise RuntimeError("The model returned no video.")


def _parse_transcript(transcript: str, speaker_names: List[str]) -> List[Dict[str, str]]:
    """Split a 'Name: line' transcript into per-speaker turns."""
    turns: List[Dict[str, str]] = []
    lookup = {name.lower(): name for name in speaker_names}
    for raw_line in (transcript or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        speaker = None
        for name_lower, name in lookup.items():
            prefix = name_lower + ":"
            if line.lower().startswith(prefix):
                speaker = name
                line = line[len(prefix):].strip()
                break
        if speaker:
            turns.append({"speaker": speaker, "text": line})
        elif turns:
            turns[-1]["text"] = f"{turns[-1]['text']} {line}".strip()
        else:
            turns.append({"speaker": speaker_names[0], "text": line})
    return [turn for turn in turns if turn["text"]]


def _supported_aspect_ratios(model: str) -> Optional[List[str]]:
    if model.startswith(
        ("gemini-nano-banana-2.1", "gemini-3.1-flash-image", "gemini-3.1-flash-lite-image")
    ):
        return ASPECT_RATIOS_ALL
    if model.startswith(("gemini-3-pro-image", "gemini-2.5-flash-image")):
        return ASPECT_RATIOS_STANDARD
    return None  # Unknown override: let the API decide.


def _validate_image_options(model: str, aspect_ratio: str, image_size: str) -> None:
    ratios = _supported_aspect_ratios(model)
    if ratios and aspect_ratio not in ratios:
        raise ValueError(
            f"{model} does not support aspect ratio {aspect_ratio}. "
            f"Supported: {', '.join(ratios)}"
        )
    if model.startswith("gemini-3.1-flash-lite-image") and image_size != "1K":
        raise ValueError(
            "gemini-3.1-flash-lite-image only supports image_size '1K'."
        )


def _model_supports_image_size(model: str) -> bool:
    # Gemini 2.5 Flash Image always outputs 1K; omit image_size for it.
    return not model.startswith("gemini-2.5")


# ---------------------------------------------------------------------------
# Text-to-speech (single speaker)
# ---------------------------------------------------------------------------

class GoogleAIStudioTTSNode:
    """Converts text to speech using Gemini TTS models."""

    VOICES = VOICES
    MODELS = TTS_MODELS

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {
                    "multiline": True,
                    "default": "Hello! This is a test of Google AI Studio text-to-speech.",
                }),
                "api_key": ("STRING", {
                    "default": "",
                    "tooltip": "Google AI Studio API key. Leave empty to use GOOGLE_API_KEY / GEMINI_API_KEY.",
                }),
                "model": (cls.MODELS, {"default": DEFAULT_TTS_MODEL}),
                "voice": (cls.VOICES, {"default": "Kore (Firm)"}),
            },
            "optional": {
                "style": ("STRING", {
                    "default": "",
                    "tooltip": "Delivery style, e.g. 'cheerful and friendly' or 'whispered urgently'. "
                               "Gemini 3.8 TTS applies this as speech_metadata.style instead of reading it aloud.",
                }),
                "custom_voice_id": ("STRING", {
                    "default": "",
                    "tooltip": "Optional voice_... ID from Voice design / Voice replication. Overrides the voice dropdown.",
                }),
                "model_override": ("STRING", {
                    "default": "",
                    "tooltip": "Optional model ID that overrides the dropdown (for brand-new models).",
                }),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate_speech"
    CATEGORY = "Google AI Studio"
    DESCRIPTION = "Convert text to speech using Gemini TTS models"

    def generate_speech(
        self,
        text: str,
        api_key: str,
        model: str,
        voice: str,
        style: str = "",
        custom_voice_id: str = "",
        model_override: str = "",
    ) -> Tuple[Dict[str, Any]]:
        client = _get_client(api_key)
        model = _resolve_model(model, model_override)
        style = (style or "").strip()

        if model.startswith("gemini-3.8"):
            _require_speech_metadata()
            part = types.Part(text=text)
            if style:
                part.speech_metadata = types.SpeechMetadata(style=style)
        else:
            # Legacy TTS models take style instructions inline in the text.
            spoken_text = f"{style.rstrip(':')}: {text}" if style else text
            part = types.Part(text=spoken_text)

        try:
            response = _generate_content_with_retry(
                client,
                model=model,
                contents=[types.Content(role="user", parts=[part])],
                config=_generate_config(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=_voice_config(voice, custom_voice_id)
                    ),
                ),
            )
        except Exception as exc:
            raise RuntimeError(f"TTS generation failed: {_format_error(exc)}") from exc

        samples, rate = _decode_audio(_extract_audio_bytes(response))
        return (_audio_dict_from_samples(samples, rate),)


# ---------------------------------------------------------------------------
# Text-to-speech (multi speaker)
# ---------------------------------------------------------------------------

class GoogleAIStudioMultiSpeakerTTSNode:
    """Converts a multi-speaker transcript to speech using Gemini TTS models."""

    VOICES = VOICES
    MODELS = TTS_MODELS

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transcript": ("STRING", {
                    "multiline": True,
                    "default": (
                        "Dr. Anya: Welcome to our show!\n"
                        "Liam: Thanks for having me, it's great to be here!"
                    ),
                    "tooltip": "Multi-speaker transcript with 'Speaker Name: dialogue' lines.",
                }),
                "api_key": ("STRING", {
                    "default": "",
                    "tooltip": "Google AI Studio API key. Leave empty to use GOOGLE_API_KEY / GEMINI_API_KEY.",
                }),
                "model": (cls.MODELS, {"default": DEFAULT_TTS_MODEL}),
                "speaker1_name": ("STRING", {"default": "Dr. Anya"}),
                "speaker1_voice": (cls.VOICES, {"default": "Kore (Firm)"}),
                "speaker2_name": ("STRING", {"default": "Liam"}),
                "speaker2_voice": (cls.VOICES, {"default": "Puck (Upbeat)"}),
            },
            "optional": {
                "speaker3_name": ("STRING", {"default": ""}),
                "speaker3_voice": (cls.VOICES, {"default": "Zephyr (Bright)"}),
                "speaker4_name": ("STRING", {"default": ""}),
                "speaker4_voice": (cls.VOICES, {"default": "Charon (Informative)"}),
                "style": ("STRING", {
                    "default": "",
                    "tooltip": "Optional delivery style applied to every turn, e.g. 'warm and conversational'.",
                }),
                "model_override": ("STRING", {
                    "default": "",
                    "tooltip": "Optional model ID that overrides the dropdown (for brand-new models).",
                }),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate_multispeaker_speech"
    CATEGORY = "Google AI Studio"
    DESCRIPTION = (
        "Convert a multi-speaker transcript to speech. Up to 2 speakers use one "
        "native multi-speaker request; 3-4 speakers are synthesized turn by turn."
    )

    def generate_multispeaker_speech(
        self,
        transcript: str,
        api_key: str,
        model: str,
        speaker1_name: str,
        speaker1_voice: str,
        speaker2_name: str,
        speaker2_voice: str,
        speaker3_name: str = "",
        speaker3_voice: str = "Zephyr (Bright)",
        speaker4_name: str = "",
        speaker4_voice: str = "Charon (Informative)",
        style: str = "",
        model_override: str = "",
    ) -> Tuple[Dict[str, Any]]:
        client = _get_client(api_key)
        model = _resolve_model(model, model_override)
        style = (style or "").strip()
        if model.startswith("gemini-3.8"):
            _require_speech_metadata()

        speakers = [
            (speaker1_name.strip(), speaker1_voice),
            (speaker2_name.strip(), speaker2_voice),
        ]
        if speaker3_name.strip():
            speakers.append((speaker3_name.strip(), speaker3_voice))
        if speaker4_name.strip():
            speakers.append((speaker4_name.strip(), speaker4_voice))
        speakers = [(name, voice) for name, voice in speakers if name]
        if len(speakers) < 2:
            raise ValueError("At least two named speakers are required.")

        voice_map = {name: voice for name, voice in speakers}
        turns = _parse_transcript(transcript, list(voice_map))
        if not turns:
            turns = [{"speaker": speakers[0][0], "text": transcript.strip()}]
        active_speakers = {turn["speaker"] for turn in turns}

        try:
            if len(active_speakers) <= 2:
                samples, rate = self._generate_native(
                    client, model, turns, voice_map, active_speakers, style
                )
            else:
                samples, rate = self._generate_per_turn(
                    client, model, turns, voice_map, style
                )
        except Exception as exc:
            raise RuntimeError(
                f"Multi-speaker TTS generation failed: {_format_error(exc)}"
            ) from exc

        return (_audio_dict_from_samples(samples, rate),)

    def _generate_native(self, client, model, turns, voice_map, active_speakers, style):
        parts = []
        for turn in turns:
            if model.startswith("gemini-3.8"):
                part = types.Part(text=turn["text"])
                part.speech_metadata = types.SpeechMetadata(
                    speaker=turn["speaker"], style=style or None
                )
            else:
                part = types.Part(text=f"{turn['speaker']}: {turn['text']}")
            parts.append(part)

        speaker_configs = [
            types.SpeakerVoiceConfig(
                speaker=name,
                voice_config=_voice_config(voice),
            )
            for name, voice in voice_map.items()
            if name in active_speakers
        ]

        response = _generate_content_with_retry(
            client,
            model=model,
            contents=[types.Content(role="user", parts=parts)],
            config=_generate_config(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                        speaker_voice_configs=speaker_configs
                    )
                ),
            ),
        )
        return _decode_audio(_extract_audio_bytes(response))

    def _generate_per_turn(self, client, model, turns, voice_map, style):
        # Gemini 3.8 TTS supports at most 2 speakers per request. For 3-4
        # speakers, synthesize each turn separately and concatenate the PCM.
        chunks: List[np.ndarray] = []
        rate = 24000
        for turn in turns:
            if model.startswith("gemini-3.8"):
                part = types.Part(text=turn["text"])
                if style:
                    part.speech_metadata = types.SpeechMetadata(style=style)
            else:
                part = types.Part(text=turn["text"])

            response = _generate_content_with_retry(
                client,
                model=model,
                contents=[types.Content(role="user", parts=[part])],
                config=_generate_config(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=_voice_config(voice_map[turn["speaker"]])
                    ),
                ),
            )
            samples, rate = _decode_audio(_extract_audio_bytes(response))
            chunks.append(samples)
            chunks.append(np.zeros(int(rate * 0.12), dtype=np.float32))

        if not chunks:
            raise RuntimeError("The transcript did not contain any spoken turns.")
        return np.concatenate(chunks[:-1]), rate


# ---------------------------------------------------------------------------
# Text generation
# ---------------------------------------------------------------------------

class GoogleAIStudioTextGenNode:
    """Generates text using Gemini models."""

    TEXT_MODELS = TEXT_MODELS

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "Write a creative short story about artificial intelligence.",
                }),
                "api_key": ("STRING", {
                    "default": "",
                    "tooltip": "Google AI Studio API key. Leave empty to use GOOGLE_API_KEY / GEMINI_API_KEY.",
                }),
                "model": (cls.TEXT_MODELS, {"default": DEFAULT_TEXT_MODEL}),
            },
            "optional": {
                "system_instruction": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "System instruction to guide the model's behavior.",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.1,
                    "tooltip": "Legacy Gemini 1.x/2.x only. Sampling parameters are removed "
                               "from Gemini 3.6+ and are ignored there.",
                }),
                "max_output_tokens": ("INT", {
                    "default": 4096,
                    "min": 1,
                    "max": 65536,
                    "step": 1,
                    "tooltip": "Maximum output tokens, including thinking tokens.",
                }),
                "thinking_level": (THINKING_LEVELS, {
                    "default": "default",
                    "tooltip": "Reasoning depth. 'default' lets the model decide "
                               "(usually medium). Gemini 3.8 Flash / 4 Argon support low, medium, high.",
                }),
                "model_override": ("STRING", {
                    "default": "",
                    "tooltip": "Optional model ID that overrides the dropdown (for brand-new models).",
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "generate_text"
    CATEGORY = "Google AI Studio"
    DESCRIPTION = "Generate text using Gemini models"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def generate_text(
        self,
        prompt: str,
        api_key: str,
        model: str,
        system_instruction: str = "",
        temperature: float = 0.7,
        max_output_tokens: int = 4096,
        thinking_level: str = "default",
        model_override: str = "",
    ) -> tuple:
        client = _get_client(api_key)
        model = _resolve_model(model, model_override)

        config_kwargs: Dict[str, Any] = {"max_output_tokens": max_output_tokens}
        if system_instruction.strip():
            config_kwargs["system_instruction"] = system_instruction.strip()
        if _supports_temperature(model):
            config_kwargs["temperature"] = temperature
        thinking = _thinking_config(thinking_level)
        if thinking is not None:
            config_kwargs["thinking_config"] = thinking

        try:
            response = _generate_content_with_retry(
                client,
                model=model,
                contents=prompt,
                config=_generate_config(**config_kwargs),
            )
        except Exception as exc:
            raise RuntimeError(f"Text generation failed: {_format_error(exc)}") from exc

        return (_response_text(response),)


# ---------------------------------------------------------------------------
# Image generation / editing
# ---------------------------------------------------------------------------

class GoogleAIStudioImageGenNode:
    """Generates and edits images with Nano Banana (Gemini image) models."""

    IMAGE_MODELS = IMAGE_MODELS
    ASPECT_RATIOS = ASPECT_RATIOS_ALL

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "A beautiful landscape with mountains and a lake at sunset",
                }),
                "api_key": ("STRING", {
                    "default": "",
                    "tooltip": "Google AI Studio API key. Leave empty to use GOOGLE_API_KEY / GEMINI_API_KEY.",
                }),
                "model": (cls.IMAGE_MODELS, {"default": DEFAULT_IMAGE_MODEL}),
            },
            "optional": {
                "input_image": ("IMAGE", {
                    "tooltip": "Reference image(s) for editing or multi-image fusion (up to 14).",
                }),
                "negative_prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Things to avoid. Appended to the prompt (Gemini has no separate negative prompt field).",
                }),
                "aspect_ratio": (cls.ASPECT_RATIOS, {
                    "default": "1:1",
                    "tooltip": "Output aspect ratio. Supported values vary by model.",
                }),
                "image_size": (["1K", "2K", "4K"], {
                    "default": "1K",
                    "tooltip": "Output resolution. 3.1 Flash-Lite Image supports 1K only; 2.5 Flash Image ignores this.",
                }),
                "model_override": ("STRING", {
                    "default": "",
                    "tooltip": "Optional model ID that overrides the dropdown (for brand-new models).",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate_image"
    CATEGORY = "Google AI Studio"
    DESCRIPTION = "Generate or edit images with Gemini Nano Banana models"

    def generate_image(
        self,
        prompt: str,
        api_key: str,
        model: str,
        input_image=None,
        negative_prompt: str = "",
        aspect_ratio: str = "1:1",
        image_size: str = "1K",
        model_override: str = "",
    ) -> tuple:
        client = _get_client(api_key)
        model = _resolve_model(model, model_override)
        _validate_image_options(model, aspect_ratio, image_size)

        parts = []
        if input_image is not None:
            for png_bytes in _tensor_batch_to_png_bytes(input_image)[:14]:
                parts.append(types.Part.from_bytes(data=png_bytes, mime_type="image/png"))

        full_prompt = prompt
        if negative_prompt.strip():
            full_prompt += f"\n\nAvoid: {negative_prompt.strip()}"
        parts.append(types.Part.from_text(text=full_prompt))

        image_config_kwargs: Dict[str, Any] = {"aspect_ratio": aspect_ratio}
        if _model_supports_image_size(model):
            image_config_kwargs["image_size"] = image_size

        try:
            response = _generate_content_with_retry(
                client,
                model=model,
                contents=[types.Content(role="user", parts=parts)],
                config=_generate_config(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(**image_config_kwargs),
                ),
            )
        except Exception as exc:
            raise RuntimeError(f"Image generation failed: {_format_error(exc)}") from exc

        if not response.candidates:
            raise RuntimeError(f"Image generation failed: {_blocked_message(response)}")

        images = []
        for candidate in response.candidates:
            if not candidate.content or not candidate.content.parts:
                continue
            for part in candidate.content.parts:
                # Skip interim "thought" images; keep only the final render(s).
                if part.thought:
                    continue
                if part.inline_data and part.inline_data.data:
                    images.append(_image_bytes_to_tensor(part.inline_data.data))

        if not images:
            finish_reason = getattr(response.candidates[0], "finish_reason", "unknown")
            raise RuntimeError(
                "Image generation failed: the model returned no image. "
                f"Finish reason: {finish_reason}"
            )

        if len(images) == 1:
            return (images[0],)
        if len({tuple(image.shape) for image in images}) == 1:
            return (torch.cat(images, dim=0),)
        # Different sizes cannot be batched; return the final rendered image.
        return (images[-1],)


# ---------------------------------------------------------------------------
# Vision / image recognition
# ---------------------------------------------------------------------------

class GoogleAIStudioVisionNode:
    """Describes images or generates tagging prompts with Gemini vision models."""

    MODELS = TEXT_MODELS
    MODES = ["Describe", "Tags", "Custom prompt"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "api_key": ("STRING", {
                    "default": "",
                    "tooltip": "Google AI Studio API key. Leave empty to use GOOGLE_API_KEY / GEMINI_API_KEY.",
                }),
                "model": (cls.MODELS, {"default": DEFAULT_TEXT_MODEL}),
                "mode": (cls.MODES, {"default": "Describe"}),
            },
            "optional": {
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Used as-is for 'Custom prompt', or appended as extra instructions "
                               "for 'Describe' / 'Tags'.",
                }),
                "system_instruction": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Optional system instruction.",
                }),
                "max_output_tokens": ("INT", {
                    "default": 2048,
                    "min": 1,
                    "max": 65536,
                    "step": 1,
                }),
                "thinking_level": (THINKING_LEVELS, {"default": "default"}),
                "model_override": ("STRING", {
                    "default": "",
                    "tooltip": "Optional model ID that overrides the dropdown (for brand-new models).",
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "analyze_image"
    CATEGORY = "Google AI Studio"
    DESCRIPTION = "Describe images, generate tags, or answer a custom prompt about an image"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def analyze_image(
        self,
        image,
        api_key: str,
        model: str,
        mode: str = "Describe",
        prompt: str = "",
        system_instruction: str = "",
        max_output_tokens: int = 2048,
        thinking_level: str = "default",
        model_override: str = "",
    ) -> tuple:
        client = _get_client(api_key)
        model = _resolve_model(model, model_override)
        png_images = _tensor_batch_to_png_bytes(image)
        if not png_images:
            raise ValueError("No input image provided.")

        instruction = self._build_instruction(mode, prompt)
        config_kwargs: Dict[str, Any] = {"max_output_tokens": max_output_tokens}
        if system_instruction.strip():
            config_kwargs["system_instruction"] = system_instruction.strip()
        thinking = _thinking_config(thinking_level)
        if thinking is not None:
            config_kwargs["thinking_config"] = thinking

        outputs: List[str] = []
        for png_bytes in png_images:
            try:
                response = _generate_content_with_retry(
                client,
                    model=model,
                    contents=[
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                                types.Part.from_text(text=instruction),
                            ],
                        )
                    ],
                    config=_generate_config(**config_kwargs),
                )
            except Exception as exc:
                raise RuntimeError(f"Image analysis failed: {_format_error(exc)}") from exc
            outputs.append(_response_text(response).strip())

        if len(outputs) == 1:
            return (outputs[0],)
        return (
            "\n\n".join(
                f"Image {index + 1}:\n{text}" for index, text in enumerate(outputs)
            ),
        )

    @staticmethod
    def _build_instruction(mode: str, prompt: str) -> str:
        prompt = (prompt or "").strip()
        if mode == "Tags":
            instruction = (
                "Generate a comma-separated list of concise descriptive tags for this "
                "image, suitable for use as an image-generation prompt. Include the "
                "subject, character details, clothing, pose, expression, setting, "
                "composition, style, lighting, and camera angle. Output only the tags, "
                "with no commentary."
            )
        elif mode == "Describe":
            instruction = (
                "Describe this image in detail. Cover the subject, setting, composition, "
                "lighting, colors, mood, and artistic style."
            )
        else:
            return prompt or "Describe this image."
        if prompt:
            instruction += "\n\nAdditional instructions: " + prompt
        return instruction


# ---------------------------------------------------------------------------
# Video generation / editing (Gemini Omni Flash)
# ---------------------------------------------------------------------------

class GoogleAIStudioVideoGenNode:
    """Generates and edits videos with Gemini Omni Flash (with native audio)."""

    MODELS = VIDEO_MODELS
    ASPECT_RATIOS = ["16:9", "9:16"]
    RESOLUTIONS = ["360p", "720p", "1080p", "4k"]
    TASKS = [
        "auto",
        "text_to_video",
        "image_to_video",
        "reference_to_video",
        "edit",
        "extend",
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": (
                        "A continuous, unbroken handheld shot of a fluffy tabby cat "
                        "sitting on a sunny windowsill, looking out into a leafy garden. "
                        "The cat's tail twitches slowly. Sound design: gentle breeze, "
                        "distant bird chirps. No dialogue."
                    ),
                }),
                "api_key": ("STRING", {
                    "default": "",
                    "tooltip": "Google AI Studio API key. Leave empty to use GOOGLE_API_KEY / GEMINI_API_KEY.",
                }),
                "model": (cls.MODELS, {"default": DEFAULT_VIDEO_MODEL}),
            },
            "optional": {
                "first_frame": ("IMAGE", {
                    "tooltip": "Optional starting image. With last_frame, creates an interpolation.",
                }),
                "last_frame": ("IMAGE", {
                    "tooltip": "Optional ending image for first/last-frame interpolation (duration must be 3-10s).",
                }),
                "reference_images": ("IMAGE", {
                    "tooltip": "Optional reference image batch (up to 6) for character/object consistency.",
                }),
                "aspect_ratio": (cls.ASPECT_RATIOS, {"default": "16:9"}),
                "resolution": (cls.RESOLUTIONS, {
                    "default": "720p",
                    "tooltip": "1080p and 4k are upscaled by the API.",
                }),
                "duration": ("INT", {
                    "default": 10,
                    "min": 3,
                    "max": 15,
                    "step": 1,
                    "tooltip": "Video length in seconds. First/last frame interpolation supports 3-10s.",
                }),
                "task": (cls.TASKS, {
                    "default": "auto",
                    "tooltip": "Usually leave on 'auto'. 'edit'/'extend' require a previous_interaction_id.",
                }),
                "previous_interaction_id": ("STRING", {
                    "default": "",
                    "tooltip": "Interaction ID from an earlier Omni run, for conversational editing or extension.",
                }),
                "delivery": (["inline", "uri"], {
                    "default": "inline",
                    "tooltip": "Use 'uri' for videos larger than ~4 MB (720p and above).",
                }),
                "frame_step": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 10,
                    "step": 1,
                    "tooltip": "Keep every Nth frame to reduce memory. 1 keeps all frames (24 fps); "
                               "N>1 returns 24/N fps, so set VHS frame_rate to 24/N.",
                }),
                "max_side": ("INT", {
                    "default": 1280,
                    "min": 0,
                    "max": 8192,
                    "step": 1,
                    "tooltip": "Longest side of the returned frames in pixels. 0 keeps the original resolution.",
                }),
                "model_override": ("STRING", {
                    "default": "",
                    "tooltip": "Optional model ID that overrides the dropdown (for brand-new models).",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("frames", "audio", "interaction_id")
    FUNCTION = "generate_video"
    CATEGORY = "Google AI Studio"
    DESCRIPTION = (
        "Generate or edit videos with Gemini Omni Flash. Returns a 24 fps IMAGE "
        "batch, the native audio track, and the interaction ID for follow-up edits."
    )

    def generate_video(
        self,
        prompt: str,
        api_key: str,
        model: str,
        first_frame=None,
        last_frame=None,
        reference_images=None,
        aspect_ratio: str = "16:9",
        resolution: str = "720p",
        duration: int = 10,
        task: str = "auto",
        previous_interaction_id: str = "",
        delivery: str = "inline",
        frame_step: int = 1,
        max_side: int = 1280,
        model_override: str = "",
    ) -> tuple:
        client = _get_client(api_key)
        model = _resolve_model(model, model_override)
        previous_interaction_id = (previous_interaction_id or "").strip()

        if first_frame is not None and last_frame is not None and duration > 10:
            raise ValueError(
                "First/last-frame interpolation supports a maximum duration of 10 seconds."
            )
        if task in ("edit", "extend") and not previous_interaction_id:
            raise ValueError(
                f"task '{task}' requires a previous_interaction_id from an earlier Omni run."
            )

        input_items = []
        image_count = 0
        for label, image_input in (
            ("first frame", first_frame),
            ("last frame", last_frame),
            ("reference images", reference_images),
        ):
            if image_input is None:
                continue
            for png_bytes in _tensor_batch_to_png_bytes(image_input):
                if image_count >= 6:
                    print(
                        f"[Google AI Studio] Omni accepts at most 6 images; "
                        f"ignoring the rest of the {label}."
                    )
                    break
                input_items.append({
                    "type": "image",
                    "data": base64.b64encode(png_bytes).decode("ascii"),
                    "mime_type": "image/png",
                })
                image_count += 1

        input_items.append({"type": "text", "text": prompt})

        response_format: Dict[str, Any] = {
            "type": "video",
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "duration": f"{int(duration)}s",
        }
        if delivery == "uri":
            response_format["delivery"] = "uri"

        request: Dict[str, Any] = {
            "model": model,
            "input": input_items,
            "response_format": response_format,
            # Store the interaction so the returned ID can be used for edits.
            "store": True,
            "background": False,
            "stream": False,
        }
        if task != "auto":
            request["generation_config"] = {"video_config": {"task": task}}
        if previous_interaction_id:
            request["previous_interaction_id"] = previous_interaction_id

        try:
            interaction = _create_interaction_with_retry(
                client, timeout=900, **request
            )
        except Exception as exc:
            raise RuntimeError(f"Video generation failed: {_format_error(exc)}") from exc

        try:
            video_bytes = _extract_video_bytes(client, interaction)
            frames, audio = _decode_video_bytes(
                video_bytes, frame_step=frame_step, max_side=max_side
            )
        except Exception as exc:
            raise RuntimeError(f"Video decoding failed: {_format_error(exc)}") from exc

        return (frames, audio, getattr(interaction, "id", "") or "")


# ---------------------------------------------------------------------------
# Model list helper
# ---------------------------------------------------------------------------

class GoogleAIStudioModelListNode:
    """Lists the model IDs available to the supplied API key."""

    FILTERS = ["All", "Text", "Image", "TTS", "Video"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "tooltip": "Google AI Studio API key. Leave empty to use GOOGLE_API_KEY / GEMINI_API_KEY.",
                }),
                "filter": (cls.FILTERS, {"default": "All"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("models",)
    FUNCTION = "list_models"
    CATEGORY = "Google AI Studio"
    DESCRIPTION = "List available Gemini model IDs (one per line)"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def list_models(self, api_key: str, filter: str = "All") -> tuple:
        client = _get_client(api_key)
        image_markers = ("image", "imagen", "banana")
        non_text_markers = (
            "image", "imagen", "banana", "tts", "embedding", "live",
            "transcribe", "robotics", "omni", "lyria", "veo",
        )

        model_ids = set()
        try:
            for model in client.models.list():
                name = (model.name or "").split("/")[-1]
                if not name:
                    continue
                if filter == "TTS" and "tts" not in name:
                    continue
                if filter == "Image" and not any(m in name for m in image_markers):
                    continue
                if filter == "Video" and not any(m in name for m in ("omni", "veo")):
                    continue
                if filter == "Text" and any(m in name for m in non_text_markers):
                    continue
                model_ids.add(name)
        except Exception as exc:
            raise RuntimeError(f"Model listing failed: {_format_error(exc)}") from exc

        return ("\n".join(sorted(model_ids)),)


# ---------------------------------------------------------------------------
# Node mappings
# ---------------------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "GoogleAIStudioTTS": GoogleAIStudioTTSNode,
    "GoogleAIStudioMultiSpeakerTTS": GoogleAIStudioMultiSpeakerTTSNode,
    "GoogleAIStudioTextGen": GoogleAIStudioTextGenNode,
    "GoogleAIStudioImageGen": GoogleAIStudioImageGenNode,
    "GoogleAIStudioVision": GoogleAIStudioVisionNode,
    "GoogleAIStudioVideoGen": GoogleAIStudioVideoGenNode,
    "GoogleAIStudioModelList": GoogleAIStudioModelListNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GoogleAIStudioTTS": "Google AI Studio TTS",
    "GoogleAIStudioMultiSpeakerTTS": "Google AI Studio Multi-Speaker TTS",
    "GoogleAIStudioTextGen": "Google AI Studio Text Generator",
    "GoogleAIStudioImageGen": "Google AI Studio Image Generator",
    "GoogleAIStudioVision": "Google AI Studio Vision",
    "GoogleAIStudioVideoGen": "Google AI Studio Omni Video",
    "GoogleAIStudioModelList": "Google AI Studio Model List",
}
