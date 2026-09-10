from __future__ import annotations

import base64
import json
import logging
import os
import sys
from typing import Any, Dict, List, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tongflow.node_slots import NodeSlots
from tongflow.slots import current_params, node_slot


def _adv(name: str, default):
    """Advanced-section override (``TONGFLOW_SLOT_PARAMS``) or the plugin default."""
    v = current_params().get(name)
    if v is None:
        return default
    if isinstance(default, bool):
        return bool(v)
    if isinstance(default, int):
        return int(v)
    if isinstance(default, float):
        return float(v)
    return v

# Per-run knobs offered under the node's collapsed "Advanced" section.
# Pure literal (the platform scanner reads it by AST, never imports this
# module). Values reach the handlers via current_params(); an untouched
# control is absent there and falls back to the plugin default.
TONGFLOW_SLOT_PARAMS = {
    "gen-text": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Passed as OpenRouter's unified `reasoning.effort`; default = the model's own."},
    },
    "split-text": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Passed as OpenRouter's unified `reasoning.effort`; default = the model's own."},
    },
    "combine-text": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Passed as OpenRouter's unified `reasoning.effort`; default = the model's own."},
    },
    "image-describe": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Passed as OpenRouter's unified `reasoning.effort`; default = the model's own."},
    },
    "video-describe": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Passed as OpenRouter's unified `reasoning.effort`; default = the model's own."},
    },
    "audio-describe": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Passed as OpenRouter's unified `reasoning.effort`; default = the model's own."},
    },
    "image-gen-text": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Passed as OpenRouter's unified `reasoning.effort`; default = the model's own."},
    },
    "video-gen-text": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Passed as OpenRouter's unified `reasoning.effort`; default = the model's own."},
    },
}
from tongflow.protocol import asset, prompt_media_to_bytes
from tongflow.models.gen_text import GenTextInput, GenTextOutput
from tongflow.models.split_text import SplitTextInput, SplitTextOutput
from tongflow.models.combine_text import CombineTextInput, CombineTextOutput
from tongflow.models.image_gen import ImageGenInput, ImageGenOutput
from tongflow.models.image_edit import ImageEditInput, ImageEditOutput
from tongflow.models.image_gen_text import ImageGenTextInput, ImageGenTextOutput
from tongflow.models.image_describe import ImageDescribeInput, ImageDescribeOutput
from tongflow.models.video_gen_text import VideoGenTextInput, VideoGenTextOutput
from tongflow.models.video_describe import VideoDescribeInput, VideoDescribeOutput
from tongflow.models.audio_describe import AudioDescribeInput, AudioDescribeOutput
from tongflow.models.transcribe import TranscribeInput, TranscribeOutput
from tongflow.models.transcribe_timestamp import (
    TranscribeTimestampInput,
    TranscribeTimestampOutput,
    TranscribeTimestampOutputRootTimeStampsItem,
)
from tongflow.models.drop_video import DropVideoInput, DropVideoOutput
from tongflow.models.arrange_group import ArrangeGroupInput, ArrangeGroupOutput
from tongflow.llm_batch_handlers import arrange_group_output, drop_video_output

# Plugin logs go to stderr — stdout is reserved for the ABI JSON response.
logging.basicConfig(
    level=os.environ.get("TONGFLOW_PLUGIN_LOG_LEVEL", "INFO").upper(),
    stream=sys.stderr,
    format="[openrouter] %(levelname)s %(message)s",
)
log = logging.getLogger("tongflow.plugins.openrouter")


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# ── Per-node model picker ───────────────────────────────────────────────────
# Pure dict literal read by the platform scanner via AST. First entry = default.
# Text slots default to a FREE model to honour the plugin's "free" identity and
# avoid surprise billing; paid frontier models are offered as options. OpenRouter
# rotates point-versions weekly — re-check `/api/v1/models` before release.
# NOTE: the scanner reads this by AST without importing the module, so every
# value MUST be a pure list-of-string literal — no variable references. The
# text-slot list is repeated verbatim for that reason.
TONGFLOW_SLOT_MODELS = {
    "gen-text": ["nvidia/nemotron-3-super-120b-a12b:free", "google/gemma-4-31b-it:free", "openai/gpt-oss-20b:free", "google/gemini-3.5-flash", "openai/gpt-5.5", "anthropic/claude-opus-4.8", "anthropic/claude-sonnet-4.6", "x-ai/grok-4.5", "deepseek/deepseek-v4-pro", "deepseek/deepseek-r1", "qwen/qwen3.7-plus", "moonshotai/kimi-k3", "z-ai/glm-5.2", "meta-llama/llama-3.3-70b-instruct"],
    "split-text": ["nvidia/nemotron-3-super-120b-a12b:free", "google/gemma-4-31b-it:free", "openai/gpt-oss-20b:free", "google/gemini-3.5-flash", "openai/gpt-5.5", "anthropic/claude-opus-4.8", "anthropic/claude-sonnet-4.6", "x-ai/grok-4.5", "deepseek/deepseek-v4-pro", "deepseek/deepseek-r1", "qwen/qwen3.7-plus", "moonshotai/kimi-k3", "z-ai/glm-5.2", "meta-llama/llama-3.3-70b-instruct"],
    "combine-text": ["nvidia/nemotron-3-super-120b-a12b:free", "google/gemma-4-31b-it:free", "openai/gpt-oss-20b:free", "google/gemini-3.5-flash", "openai/gpt-5.5", "anthropic/claude-opus-4.8", "anthropic/claude-sonnet-4.6", "x-ai/grok-4.5", "deepseek/deepseek-v4-pro", "deepseek/deepseek-r1", "qwen/qwen3.7-plus", "moonshotai/kimi-k3", "z-ai/glm-5.2", "meta-llama/llama-3.3-70b-instruct"],
    "image-gen-text": ["google/gemini-3.5-flash", "nvidia/nemotron-nano-12b-v2-vl:free", "google/gemma-4-31b-it:free", "openai/gpt-5.5", "anthropic/claude-opus-4.8", "x-ai/grok-4.5", "qwen/qwen3.6-plus"],
    "image-describe": ["google/gemini-3.5-flash", "nvidia/nemotron-nano-12b-v2-vl:free", "openai/gpt-5.5", "anthropic/claude-opus-4.8", "qwen/qwen3.6-plus"],
    "video-gen-text": ["google/gemini-3.5-flash", "google/gemini-3.6-flash", "qwen/qwen3.6-plus", "minimax/minimax-m3", "bytedance-seed/seed-2.0-mini", "z-ai/glm-4.6v"],
    "video-describe": ["google/gemini-3.5-flash", "google/gemini-3.6-flash", "qwen/qwen3.6-plus", "minimax/minimax-m3", "z-ai/glm-4.6v"],
    "audio-describe": ["google/gemini-3.5-flash", "openai/gpt-audio", "openai/gpt-audio-mini", "mistralai/voxtral-small-24b-2507"],
    "image-gen": ["google/gemini-3.1-flash-image", "google/gemini-3-pro-image", "openai/gpt-5-image", "bytedance-seed/seedream-4.5", "black-forest-labs/flux.2-pro", "x-ai/grok-imagine-image-quality"],
    "image-edit": ["google/gemini-3.1-flash-image", "google/gemini-3-pro-image", "bytedance-seed/seedream-4.5", "openai/gpt-image-2", "black-forest-labs/flux.2-pro", "x-ai/grok-imagine-image-quality"],
    "transcribe": ["openai/gpt-4o-transcribe", "openai/gpt-4o-mini-transcribe", "openai/whisper-large-v3-turbo", "deepgram/nova-3", "google/chirp-3", "qwen/qwen3-asr-flash-2026-02-10"],
    "transcribe-timestamp": ["openai/gpt-4o-transcribe", "openai/whisper-large-v3-turbo", "openai/gpt-4o-mini-transcribe"],
}

# Set from the request envelope's top-level `model` field in main().
_REQUEST_MODEL: str = ""


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _model_override() -> str:
    # OPENROUTER_MODEL is the current name; OPENROUTER_FREE_MODEL is accepted for
    # backwards compatibility with the old plugin id.
    return _env("OPENROUTER_MODEL") or _env("OPENROUTER_FREE_MODEL")


# Cached live catalog of OpenRouter model ids (fetched once per process). The
# picker list is only a curated shortlist — OpenRouter rotates models weekly, so
# a picked id outside the shortlist is accepted as long as the live catalog
# knows it, rather than hard-failing on a fresh id.
_CATALOG_IDS: set[str] | None = None


def _catalog_ids() -> set[str]:
    global _CATALOG_IDS
    if _CATALOG_IDS is None:
        ids: set[str] = set()
        try:
            obj = json.loads(
                urlopen(f"{OPENROUTER_BASE_URL}/models", timeout=15).read().decode("utf-8", errors="replace")  # noqa: S310
            )
            for m in obj.get("data") or []:
                mid = m.get("id") if isinstance(m, dict) else None
                if isinstance(mid, str) and mid:
                    ids.add(mid)
        except (HTTPError, URLError, ValueError, TimeoutError) as e:
            log.warning("could not fetch OpenRouter catalog: %s", e)
        _CATALOG_IDS = ids
    return _CATALOG_IDS


def _active_model(slot: str, env_override: str = "") -> str:
    models = TONGFLOW_SLOT_MODELS[slot]
    if _REQUEST_MODEL:
        if _REQUEST_MODEL in models or _REQUEST_MODEL in _catalog_ids():
            return _REQUEST_MODEL
        raise RuntimeError(
            f"unknown model {_REQUEST_MODEL!r} for {slot} (not in the picker list "
            f"or the live OpenRouter catalog)"
        )
    if env_override:
        return env_override
    return models[0]


def _require_api_key() -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    return api_key


def _headers(api_key: str) -> Dict[str, str]:
    headers: Dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    referer = _env("OPENROUTER_HTTP_REFERER")
    title = _env("OPENROUTER_APP_TITLE")
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title
    return headers


def _data_url(a: Any, *, default_mime: str) -> str:
    mime = (a.mime or default_mime).strip() or default_mime
    return f"data:{mime};base64,{a.bytesBase64}"


def _post(path: str, *, data: bytes, headers: Dict[str, str], timeout: int = 180) -> bytes:
    url = f"{OPENROUTER_BASE_URL}{path}"
    log.info("POST %s", url)
    req = Request(url, data=data, headers=headers, method="POST")
    try:
        resp = urlopen(req, timeout=timeout)  # noqa: S310
    except HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(f"HTTP {e.code} from OpenRouter: {err_body or e.reason}") from e
    except URLError as e:
        raise RuntimeError(f"Network error: {e.reason}") from e
    return resp.read()


def _chat(
    *, model: str, messages: List[Dict[str, Any]], modalities: List[str] | None = None
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"model": model, "messages": messages}
    adv = current_params()
    if adv.get("temperature") is not None:
        payload["temperature"] = float(adv["temperature"])
    if adv.get("reasoning_effort"):
        payload["reasoning"] = {"effort": str(adv["reasoning_effort"])}
    if modalities:
        payload["modalities"] = modalities
    body = _post(
        "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers(_require_api_key()),
    ).decode("utf-8", errors="replace")
    return json.loads(body)


def _chat_text(*, model: str, user_message: str, system: str | None = None) -> str:
    messages: List[Dict[str, Any]] = []
    messages.append(
        {
            "role": "system",
            "content": system
            or "You are a versatile assistant. Follow the user's instructions strictly and respond in the same language as the user.",
        }
    )
    messages.append({"role": "user", "content": user_message})
    obj = _chat(model=model, messages=messages)
    return _text_from_choice(obj)


def _text_from_choice(obj: Dict[str, Any]) -> str:
    choices = obj.get("choices") or []
    if not choices:
        raise RuntimeError("OpenRouter response missing choices")
    content = ((choices[0] or {}).get("message") or {}).get("content")
    if isinstance(content, list):  # some models return content parts
        parts: List[str] = []
        for p in content:
            if isinstance(p, dict):
                piece = p.get("text")
                if isinstance(piece, str):
                    parts.append(piece)
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("OpenRouter response missing message.content")
    return content.strip()


def _download(url: str) -> Tuple[bytes, str]:
    try:
        resp = urlopen(url, timeout=180)  # noqa: S310
    except (HTTPError, URLError) as e:
        raise RuntimeError(f"Failed to download image: {e}") from e
    return resp.read(), resp.headers.get_content_type() or "image/png"


def _image_from_choice(obj: Dict[str, Any]):
    # OpenRouter returns generated images on message.images[].image_url.url,
    # each a data: URI (or occasionally a plain URL).
    msg = ((obj.get("choices") or [{}])[0] or {}).get("message") or {}
    for im in msg.get("images") or []:
        url = ((im or {}).get("image_url") or {}).get("url") if isinstance(im, dict) else None
        if not isinstance(url, str) or not url:
            continue
        if url.startswith("data:"):
            header, _, b64 = url.partition(",")
            mime = header[5:].split(";", 1)[0] or "image/png"
            return asset(base64.b64decode(b64), mime=mime)
        raw, mime = _download(url)
        return asset(raw, mime=mime)
    raise RuntimeError("OpenRouter response contained no generated image")


# ── multipart (transcription) ───────────────────────────────────────────────


def _multipart(fields: Dict[str, str], files: List[Tuple[str, str, str, bytes]]) -> Tuple[bytes, str]:
    boundary = "----tongflow" + os.urandom(16).hex()
    line = boundary.encode()
    parts: List[bytes] = []
    for name, value in fields.items():
        parts.append(b"--" + line)
        parts.append(f'Content-Disposition: form-data; name="{name}"'.encode())
        parts.append(b"")
        parts.append(value.encode("utf-8"))
    for field, filename, mime, content in files:
        parts.append(b"--" + line)
        parts.append(f'Content-Disposition: form-data; name="{field}"; filename="{filename}"'.encode())
        parts.append(f"Content-Type: {mime}".encode())
        parts.append(b"")
        parts.append(content)
    parts.append(b"--" + line + b"--")
    parts.append(b"")
    return b"\r\n".join(parts), f"multipart/form-data; boundary={boundary}"


def _transcribe_request(*, model: str, audio: Any, response_format: str, extra: Dict[str, str]) -> Dict[str, Any]:
    content = base64.b64decode(audio.bytesBase64)
    mime = (audio.mime or "audio/mpeg").strip() or "audio/mpeg"
    ext = mime.rsplit("/", 1)[-1] or "mp3"
    fields = {"model": model, "response_format": response_format}
    fields.update(extra)
    data, content_type = _multipart(fields, [("file", audio.filename or f"audio.{ext}", mime, content)])
    headers = _headers(_require_api_key())
    headers["Content-Type"] = content_type
    body = _post("/audio/transcriptions", data=data, headers=headers, timeout=300)
    return json.loads(body.decode("utf-8", errors="replace"))


# ── Text slots ──────────────────────────────────────────────────────────────


@node_slot(NodeSlots.GEN_TEXT)
def gen_text(input: GenTextInput) -> GenTextOutput:
    user_message = (
        f"{input.userPrompt or ''}\n\nUser input: {input.text}\n\n"
        "Note: output only the requested answer. Do not include any other content."
    )
    answer = _chat_text(model=_active_model("gen-text", _model_override()), user_message=user_message)
    return GenTextOutput(success=True, text=answer)


def _parse_split_texts(raw: str) -> list[str]:
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if "\n" in s:
            _, _, s = s.partition("\n")
        s = s.strip()
        if s.endswith("```"):
            s = s[:-3].strip()
    obj = json.loads(s)
    if isinstance(obj, list):
        items = obj
    elif isinstance(obj, dict):
        raw_items = obj.get("texts")
        items = raw_items if isinstance(raw_items, list) else None
    else:
        items = None
    if items is None or not all(isinstance(x, str) for x in items):
        raise ValueError("LLM did not return a JSON array of strings")
    cleaned = [x.strip() for x in items if x.strip()]
    if not cleaned:
        raise ValueError("LLM returned an empty split")
    return cleaned


def _build_split_user_message(input: SplitTextInput) -> str:
    instruction = (input.userPrompt or "").strip() or "Split into natural, coherent segments."
    return (
        f"Split the following text into multiple segments according to this instruction:\n"
        f"{instruction}\n\n"
        f"Return ONLY a JSON array of strings — no prose, no markdown, no keys, no code fences. "
        f"Each array element is one segment. Preserve the original wording; do not summarize.\n\n"
        f"TEXT:\n{input.text}"
    )


@node_slot(NodeSlots.SPLIT_TEXT)
def split_text(input: SplitTextInput) -> SplitTextOutput:
    raw = _chat_text(
        model=_active_model("split-text", _model_override()),
        user_message=_build_split_user_message(input),
    )
    try:
        texts = _parse_split_texts(raw)
    except (ValueError, json.JSONDecodeError) as e:
        return SplitTextOutput(success=False, error=str(e))
    return SplitTextOutput(success=True, texts=texts)


@node_slot(NodeSlots.COMBINE_TEXT)
def combine_text(input: CombineTextInput) -> CombineTextOutput:
    joined = "\n\n".join(input.texts)
    user_message = (
        f"{input.userPrompt or ''}\n\nUser input: {joined}\n\n"
        "Note: output only the requested answer. Do not include any other content."
    )
    answer = _chat_text(model=_active_model("combine-text", _model_override()), user_message=user_message)
    return CombineTextOutput(success=True, text=answer)


# ── Vision / audio → text slots ─────────────────────────────────────────────


@node_slot(NodeSlots.IMAGE_GEN_TEXT)
def image_gen_text(input: ImageGenTextInput) -> ImageGenTextOutput:
    content: List[Dict[str, Any]] = [{"type": "text", "text": input.text}]
    if input.image is not None:
        content.append({"type": "image_url", "image_url": {"url": _data_url(input.image, default_mime="image/png")}})
    messages: List[Dict[str, Any]] = []
    if input.system:
        messages.append({"role": "system", "content": input.system})
    messages.append({"role": "user", "content": content})
    obj = _chat(model=_active_model("image-gen-text"), messages=messages)
    return ImageGenTextOutput(success=True, text=_text_from_choice(obj))


@node_slot(NodeSlots.IMAGE_DESCRIBE)
def image_describe(input: ImageDescribeInput) -> ImageDescribeOutput:
    instruction = (input.userPrompt or "").strip() or (input.text or "").strip() or "Describe this image in detail."
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "image_url", "image_url": {"url": _data_url(input.image, default_mime="image/png")}},
            ],
        }
    ]
    obj = _chat(model=_active_model("image-describe"), messages=messages)
    return ImageDescribeOutput(success=True, text=_text_from_choice(obj))


@node_slot(NodeSlots.VIDEO_GEN_TEXT)
def video_gen_text(input: VideoGenTextInput) -> VideoGenTextOutput:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": input.text},
                {"type": "video_url", "video_url": {"url": _data_url(input.video, default_mime="video/mp4")}},
            ],
        }
    ]
    obj = _chat(model=_active_model("video-gen-text"), messages=messages)
    return VideoGenTextOutput(success=True, text=_text_from_choice(obj))


@node_slot(NodeSlots.VIDEO_DESCRIBE)
def video_describe(input: VideoDescribeInput) -> VideoDescribeOutput:
    instruction = (input.text or "").strip() or "Describe this video in detail."
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "video_url", "video_url": {"url": _data_url(input.video, default_mime="video/mp4")}},
            ],
        }
    ]
    obj = _chat(model=_active_model("video-describe"), messages=messages)
    return VideoDescribeOutput(success=True, text=_text_from_choice(obj))


_AUDIO_FORMATS = {"audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/wav": "wav", "audio/x-wav": "wav"}


@node_slot(NodeSlots.AUDIO_DESCRIBE)
def audio_describe(input: AudioDescribeInput) -> AudioDescribeOutput:
    instruction = (
        (input.userPrompt or "").strip()
        or (input.text or "").strip()
        or "Describe this audio in detail (genre, mood, instruments, vocals, notable events)."
    )
    mime = (input.audio.mime or "audio/wav").strip().lower()
    fmt = _AUDIO_FORMATS.get(mime) or mime.removeprefix("audio/") or "wav"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "input_audio", "input_audio": {"data": input.audio.bytesBase64, "format": fmt}},
            ],
        }
    ]
    obj = _chat(model=_active_model("audio-describe"), messages=messages)
    return AudioDescribeOutput(success=True, text=_text_from_choice(obj))


# ── Image generation slots (chat/completions image output) ──────────────────


@node_slot(NodeSlots.IMAGE_GEN)
def image_gen(input: ImageGenInput) -> ImageGenOutput:
    prompt = (input.text or "").strip()
    if not prompt:
        return ImageGenOutput(success=False, error="image-gen requires a text prompt")
    messages = [{"role": "user", "content": prompt}]
    obj = _chat(model=_active_model("image-gen"), messages=messages, modalities=["image", "text"])
    return ImageGenOutput(success=True, image=_image_from_choice(obj))


@node_slot(NodeSlots.IMAGE_EDIT)
def image_edit(input: ImageEditInput) -> ImageEditOutput:
    content: List[Dict[str, Any]] = [
        {"type": "text", "text": input.text},
        {"type": "image_url", "image_url": {"url": _data_url(input.image, default_mime="image/png")}},
    ]
    obj = _chat(
        model=_active_model("image-edit"),
        messages=[{"role": "user", "content": content}],
        modalities=["image", "text"],
    )
    return ImageEditOutput(success=True, image=_image_from_choice(obj))


# ── Transcription slots (/audio/transcriptions) ─────────────────────────────


@node_slot(NodeSlots.TRANSCRIBE)
def transcribe(input: TranscribeInput) -> TranscribeOutput:
    extra: Dict[str, str] = {}
    if input.language:
        extra["language"] = input.language
    if input.context:
        extra["prompt"] = input.context
    obj = _transcribe_request(
        model=_active_model("transcribe"), audio=input.audio, response_format="json", extra=extra
    )
    text = obj.get("text") if isinstance(obj, dict) else None
    if not isinstance(text, str):
        return TranscribeOutput(success=False, error="transcription response missing 'text'")
    return TranscribeOutput(success=True, text=text.strip())


@node_slot(NodeSlots.TRANSCRIBE_TIMESTAMP)
def transcribe_timestamp(input: TranscribeTimestampInput) -> TranscribeTimestampOutput:
    extra: Dict[str, str] = {"timestamp_granularities[]": "segment"}
    if input.language:
        extra["language"] = input.language
    obj = _transcribe_request(
        model=_active_model("transcribe-timestamp"),
        audio=input.audio,
        response_format="verbose_json",
        extra=extra,
    )
    text = obj.get("text") if isinstance(obj, dict) else None
    if not isinstance(text, str):
        return TranscribeTimestampOutput(success=False, error="transcription response missing 'text'")
    stamps: List[TranscribeTimestampOutputRootTimeStampsItem] = []
    for seg in obj.get("segments") or []:
        if not isinstance(seg, dict) or not isinstance(seg.get("text"), str):
            continue
        stamps.append(
            TranscribeTimestampOutputRootTimeStampsItem(
                start=float(seg.get("start") or 0.0),
                end=float(seg.get("end") or 0.0),
                text=seg["text"].strip(),
            )
        )
    return TranscribeTimestampOutput(success=True, text=text.strip(), time_stamps=stamps)


# ── Deterministic batch slots (no model) ────────────────────────────────────


@node_slot(NodeSlots.DROP_VIDEO)
def drop_video(input: DropVideoInput) -> DropVideoOutput:
    result = drop_video_output(input.model_dump())
    return DropVideoOutput.model_construct(**result)


@node_slot(NodeSlots.ARRANGE_GROUP)
def arrange_group(input: ArrangeGroupInput) -> ArrangeGroupOutput:
    result = arrange_group_output(input.model_dump())
    return ArrangeGroupOutput.model_construct(**result)


# Runtime dispatcher. The @node_slot wrapper accepts a raw dict here (it
# deep-constructs the typed BaseModel internally) and dumps the BaseModel
# return to a dict. `Any` reflects the I/O boundary, not the plugin contract.
_SLOT_HANDLERS: Dict[str, Any] = {
    NodeSlots.GEN_TEXT: gen_text,
    NodeSlots.SPLIT_TEXT: split_text,
    NodeSlots.COMBINE_TEXT: combine_text,
    NodeSlots.IMAGE_GEN_TEXT: image_gen_text,
    NodeSlots.IMAGE_DESCRIBE: image_describe,
    NodeSlots.VIDEO_GEN_TEXT: video_gen_text,
    NodeSlots.VIDEO_DESCRIBE: video_describe,
    NodeSlots.AUDIO_DESCRIBE: audio_describe,
    NodeSlots.IMAGE_GEN: image_gen,
    NodeSlots.IMAGE_EDIT: image_edit,
    NodeSlots.TRANSCRIBE: transcribe,
    NodeSlots.TRANSCRIBE_TIMESTAMP: transcribe_timestamp,
    NodeSlots.DROP_VIDEO: drop_video,
    NodeSlots.ARRANGE_GROUP: arrange_group,
}


def _write(out: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()


def main() -> int:
    global _REQUEST_MODEL
    try:
        raw = sys.stdin.read()
        req = json.loads(raw) if raw.strip() else {}
        prompt = req.get("prompt") if isinstance(req, dict) else {}
        if not isinstance(prompt, dict):
            prompt = {}
        slot = str(req.get("nodeSlot") or "") if isinstance(req, dict) else ""
        _REQUEST_MODEL = str(req.get("model") or "").strip() if isinstance(req, dict) else ""

        handler = _SLOT_HANDLERS.get(slot)
        if handler is None:
            raise RuntimeError(f"unsupported nodeSlot: {slot!r}")
        out = handler(prompt)
    except Exception as e:  # noqa: BLE001 — surfaced as ABI failure
        _write({"success": False, "error": str(e)})
        return 1

    _write(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
