import io
import os
import sys
import logging
import traceback
from typing import Optional, List, AsyncGenerator

import numpy as np
import soundfile as sf
from fastapi import FastAPI, Response, HTTPException, UploadFile, File, Form, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from melo.api import TTS
from melo import split_utils  # provides text splitting utilities
import whisper
from pydub import AudioSegment
import tempfile

# Set up global error logging
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
def log_exception(exc):
    logging.error('Exception occurred:', exc_info=exc)
    traceback.print_exc()

# ---------------------------------------------------------------------------
# MeloTTS + Whisper API
#
# This FastAPI server wraps the MeloTTS text‑to‑speech engine and OpenAI Whisper
# speech‑to‑text model behind endpoints that mirror the OpenAI API.  The
# implementation supports chunking of long input text, multi‑language
# generation, optional streaming of audio, and automatic model downloads.
#
# MeloTTS supports multiple languages out of the box.  Example usage of the
# underlying CLI shows how to select languages and speakers【232196675641365†L340-L360】.  During
# container build a morphological dictionary and all language models are
# downloaded ahead of time to avoid the first‑call latency【9954541684480†L455-L464】.
# ---------------------------------------------------------------------------

app = FastAPI()

# Cache for loaded TTS models per language.  Instantiating a TTS model
# automatically downloads the corresponding language model if it has not been
# downloaded previously.  This dictionary avoids re‑loading the same model
# repeatedly during the life of the server.
_tts_models: dict[str, TTS] = {}

# Load Whisper once at startup.  You can choose a larger model here if you
# require higher accuracy; "tiny" provides a good speed/accuracy trade‑off.
_whisper_model = whisper.load_model("tiny")


class SpeechRequest(BaseModel):
    """
    Schema for the `/v1/audio/speech` endpoint.  Parameters mirror the
    OpenAI API where possible.  The `language` field corresponds to the
    two‑letter language codes used by MeloTTS (e.g. EN, ES, FR, ZH, JP, KR).

    The optional `chunk_size` field specifies the desired approximate
    character length of each TTS chunk.  Chunking allows generation of very
    long passages of text by splitting them into manageable pieces.  When
    `stream` is true the server will stream each chunk as soon as it is
    generated.
    """

    model: str = "melo"
    input: str
    voice: Optional[str] = None
    response_format: str = "wav"  # supported: wav or mp3
    speed: float = 1.0
    language: Optional[str] = None
    chunk_size: Optional[int] = None


def _normalize_language(language: Optional[str], voice: Optional[str]) -> str:
    """
    Determine the language code to use for a given request.

    If a language is explicitly provided it will be used.  Otherwise the
    language is inferred from the beginning of the voice name (e.g. "en_US.json"
    yields "EN").  If neither is supplied the default is English ("EN").
    """
    if language:
        return language.upper()
    if voice:
        # Extract language prefix from voice filename (before _ or - or .)
        prefix = voice.split("_")[0].split("-")[0].split(".")[0]
        return prefix.upper()
    return "EN"


def _get_tts_model(lang: str) -> TTS:
    """
    Retrieve a cached TTS model for the specified language or load a new
    instance if this language has not been used yet.  Instantiating the
    model automatically downloads the relevant weights if needed.
    """
    if lang not in _tts_models:
        # device='auto' allows MeloTTS to use GPU if available
        _tts_models[lang] = TTS(language=lang, device="auto")
    return _tts_models[lang]


def _audio_to_bytes(wav_array: np.ndarray, sample_rate: int, fmt: str) -> bytes:
    """
    Convert a numpy waveform into the requested audio format and return
    bytes.  Supported formats are wav and mp3.
    """
    fmt = fmt.lower()
    buf = io.BytesIO()
    # Always encode to WAV first
    sf.write(buf, wav_array, sample_rate, format="WAV")
    if fmt == "wav":
        return buf.getvalue()
    # Convert WAV to MP3 via pydub
    buf.seek(0)
    segment = AudioSegment.from_wav(buf)
    mp3_io = io.BytesIO()
    segment.export(mp3_io, format="mp3")
    return mp3_io.getvalue()


def _split_text(text: str, language: str, chunk_size: Optional[int]) -> List[str]:
    """
    Split the input text into a list of smaller segments suitable for TTS.

    When `chunk_size` is provided it will be used as the desired length for
    each chunk.  Otherwise the default sizes from `txtsplit` are used.  The
    MeloTTS `split_utils.txtsplit` helper preserves sentence boundaries and
    handles quotes and punctuation appropriately【137216935362772†L99-L161】.
    """
    # Use txtsplit with default parameters if chunk_size is not provided
    desired = chunk_size or 1500
    max_len = desired * 2
    # Ensure minimum boundaries to avoid zero or negative values
    desired = max(50, desired)
    max_len = max(desired + 50, max_len)
    return split_utils.txtsplit(text, desired_length=desired, max_length=max_len)


@app.post("/v1/audio/speech")
async def tts_openai(
    req: SpeechRequest,
    stream: bool = Query(False, description="Return a streaming response if true"),
):
    """
    Text‑to‑speech endpoint compatible with the OpenAI API.

    To enable streaming, set the query parameter `stream=true`.  When
    streaming is enabled the response will be a `StreamingResponse` yielding
    audio chunks sequentially.  Without streaming the returned content is a
    single complete audio file.
    """

    fmt = req.response_format.lower()
    if fmt not in {"wav", "mp3"}:
        raise HTTPException(400, "Unsupported response_format: use 'wav' or 'mp3'")

    # Determine language
    lang = _normalize_language(req.language, req.voice)

    # Retrieve or load the TTS model
    model = _get_tts_model(lang)

    # Determine speaker parameter: if a voice file (.json) is provided use it
    speaker_param = None
    if req.voice:
        # If the voice is a string and matches a known speaker, map to ID using model.hps.data.spk2id
        if not req.voice.lower().endswith('.json'):
            speaker_ids = model.hps.data.spk2id
            if req.voice in speaker_ids:
                speaker_param = int(speaker_ids[req.voice])
            else:
                raise HTTPException(400, f"Unknown speaker: {req.voice}")
        else:
            speaker_param = req.voice
    # Split the input text into manageable chunks
    chunks = _split_text(req.input, lang, req.chunk_size)

    async def generate_stream() -> AsyncGenerator[bytes, None]:
        """Asynchronous generator to stream audio chunks one by one."""
        for segment in chunks:
            try:
                print(f"DEBUG: segment={segment}")
                print(f"DEBUG: speaker_param={speaker_param} type={type(speaker_param)}")
                # Use tts_to_file to generate audio and read it back
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=True) as tmp_wav:
                    model.tts_to_file(segment, speaker_param, tmp_wav.name, speed=req.speed)
                    tmp_wav.seek(0)
                    wav_data, sr = sf.read(tmp_wav)
                yield _audio_to_bytes(wav_data, sr, fmt)
            except Exception as e:
                print(f"DEBUG: Exception in generate_stream: {e}")
                # Surface the error to the client and stop streaming
                raise HTTPException(500, f"TTS generation failed: {e}") from e

    if stream:
        # For streaming return a StreamingResponse with the correct media type
        media_type = "audio/wav" if fmt == "wav" else "audio/mpeg"
        return StreamingResponse(generate_stream(), media_type=media_type)

    # Non streaming: generate all chunks then concatenate them
    audio_arrays: List[np.ndarray] = []
    sample_rate: int = 0
    for segment in chunks:
        try:
            print(f"DEBUG: segment={segment}")
            print(f"DEBUG: speaker_param={speaker_param} type={type(speaker_param)}")
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=True) as tmp_wav:
                model.tts_to_file(segment, speaker_param, tmp_wav.name, speed=req.speed)
                tmp_wav.seek(0)
                wav_data, sr = sf.read(tmp_wav)
            audio_arrays.append(wav_data)
            # Keep track of sample_rate to use for concatenated audio
            if sample_rate == 0:
                sample_rate = sr
        except Exception as e:
            print(f"DEBUG: Exception in non-stream TTS: {e}")
            log_exception(e)
            raise HTTPException(500, f"TTS generation failed: {e}") from e

    # Concatenate all chunks along the time axis
    full_audio = np.concatenate(audio_arrays) if len(audio_arrays) > 1 else audio_arrays[0]
    content = _audio_to_bytes(full_audio, sample_rate, fmt)
    media_type = "audio/wav" if fmt == "wav" else "audio/mpeg"
    return Response(content=content, media_type=media_type)


@app.post("/v1/audio/transcriptions")
async def stt_transcribe(
    file: UploadFile = File(...),
    model: str = Form("whisper-tiny"),
    language: Optional[str] = Form(None),
):
    """
    Speech‑to‑text endpoint using Whisper.  Accepts an uploaded audio file
    and returns the transcribed text.  The optional `language` form field
    specifies the language of the input audio; if omitted Whisper will
    automatically detect it.
    """
    try:
        # Save the uploaded file to a temporary location
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        # Run Whisper transcription
        result = _whisper_model.transcribe(tmp_path, language=language)
        os.remove(tmp_path)
        return {"text": result["text"]}
    except Exception as e:
        raise HTTPException(500, f"Transcription failed: {e}") from e


@app.post("/v1/audio/translations")
async def stt_translate(
    file: UploadFile = File(...),
    model: str = Form("whisper-tiny"),
):
    """
    Translate speech to English using Whisper.  The uploaded file is
    automatically translated; Whisper uses the `task="translate"` flag for this
    purpose.
    """
    try:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        result = _whisper_model.transcribe(tmp_path, task="translate")
        os.remove(tmp_path)
        return {"text": result["text"]}
    except Exception as e:
        raise HTTPException(500, f"Translation failed: {e}") from e


@app.get("/voices")
def list_voices() -> dict[str, List[str]]:
    """
    List all available voice JSON files shipped with MeloTTS.  Custom voice
    definitions can be added by placing a `.json` file into the `melo/voices`
    directory within the container and restarting the service.  Voice names
    correspond to the speaker identifiers used by the TTS API.
    """
    try:
        import melo
        voices_dir = os.path.join(os.path.dirname(melo.__file__), "voices")
        voices: List[str] = []
        for root, _dirs, files in os.walk(voices_dir):
            for fname in files:
                if fname.lower().endswith(".json"):
                    voices.append(fname)
        return {"voices": sorted(voices)}
    except Exception as e:
        raise HTTPException(500, f"Unable to list voices: {e}") from e


@app.get("/health")
def health() -> dict[str, str]:
    """Simple health check endpoint."""
    return {"status": "ok"}