"""
Receives recorded audio from the app (Flutter recordings, or a shared
WhatsApp voice note) and forwards it to Speechmatics' REAL-TIME ASR API
over a WebSocket. Single streaming session: open socket -> stream the file
straight in -> read back the final transcript as it's produced.

The public contract is unchanged: POST /api/transcribe with a multipart
'audio' file + 'language' field, returns { "text": "..." }.
"""

import asyncio
import json
import logging
import os
import sys
from array import array

import websockets
from fastapi import APIRouter, BackgroundTasks, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from routes.recording_store import save_recording

logger = logging.getLogger("speechmatics-backend")

router = APIRouter()

# 25 MB covers even long WhatsApp voice notes comfortably.
MAX_FILE_SIZE = 25 * 1024 * 1024

# Real-time endpoints live on a different host to the Batch ones
# (eu2.rt.speechmatics.com / us2.rt.speechmatics.com), not the
# asr.api.speechmatics.com hosts used for Batch jobs. Override with
# SPEECHMATICS_RT_HOST in your .env if you're on the US contract
# (us2.rt.speechmatics.com) or want to pin a specific region.
SPEECHMATICS_RT_HOST = os.environ.get("SPEECHMATICS_RT_HOST", "eu2.rt.speechmatics.com")
RT_URL = f"wss://{SPEECHMATICS_RT_HOST}/v2"

# 'enhanced' is Speechmatics' most accurate model - noticeably better than
# 'standard' for Urdu specifically (harder language, more benefit from the
# bigger model). Override with SPEECHMATICS_OPERATING_POINT=standard in
# your .env if you want to trade some accuracy back for raw speed.
OPERATING_POINT = os.environ.get("SPEECHMATICS_OPERATING_POINT", "enhanced")

# How long Speechmatics waits after a word ends before finalizing it. Using
# the maximum (4s) in 'flexible' mode gives the model the most context to
# get words, punctuation, and smart formatting right. Override with
# SPEECHMATICS_MAX_DELAY in your .env (0.7-4, lower = faster/less accurate).
MAX_DELAY = float(os.environ.get("SPEECHMATICS_MAX_DELAY", 4))

# How big a slice of the file we send per AddAudio message.
CHUNK_SIZE = 16 * 1024

# Safety net: if Speechmatics never finishes (bad network, stuck session),
# don't hang the request forever. The limit grows with the recording,
# because Speechmatics needs roughly 1/3 of the audio length to process it:
# a fixed 30s cap made every recording longer than ~1.5 min (most stories)
# fail with "session timed out".
SESSION_TIMEOUT_MIN_S = 30
SESSION_TIMEOUT_MAX_S = 240
# Used when the length can't be read from the file (non-WAV, e.g. a
# WhatsApp voice note).
SESSION_TIMEOUT_UNKNOWN_S = 180


def _wav_duration_seconds(file_bytes: bytes) -> float | None:
    """Duration of a PCM WAV from its header, or None if it isn't a WAV."""
    if len(file_bytes) < 44 or file_bytes[:4] != b"RIFF" or file_bytes[8:12] != b"WAVE":
        return None
    pos = 12
    byte_rate = None
    while pos + 8 <= len(file_bytes):
        chunk_id = file_bytes[pos:pos + 4]
        chunk_size = int.from_bytes(file_bytes[pos + 4:pos + 8], "little")
        if chunk_id == b"fmt " and pos + 20 <= len(file_bytes):
            byte_rate = int.from_bytes(file_bytes[pos + 16:pos + 20], "little")
        elif chunk_id == b"data":
            if not byte_rate:
                return None
            # Some recorders write a 0/oversized data size; fall back to
            # whatever bytes are actually there.
            data_len = min(chunk_size, len(file_bytes) - pos - 8) or len(file_bytes) - pos - 8
            return data_len / byte_rate
        pos += 8 + chunk_size + (chunk_size & 1)
    return None


class UnsupportedAudioError(ValueError):
    """The upload is not a WAV this server can turn into raw PCM."""


def wav_to_pcm16_mono(file_bytes: bytes) -> tuple[bytes, int]:
    """Raw 16-bit little-endian mono samples and the sample rate of a WAV.

    Speechmatics' real-time API only accepts raw audio now
    ("file audio is not allowed"), so the WAV header must be removed and
    the format told to Speechmatics instead.
    """
    if len(file_bytes) < 44 or file_bytes[:4] != b"RIFF" or file_bytes[8:12] != b"WAVE":
        raise UnsupportedAudioError("Only WAV recordings are supported.")
    pos = 12
    fmt = None
    while pos + 8 <= len(file_bytes):
        chunk_id = file_bytes[pos:pos + 4]
        chunk_size = int.from_bytes(file_bytes[pos + 4:pos + 8], "little")
        body = pos + 8
        if chunk_id == b"fmt " and body + 16 <= len(file_bytes):
            tag = int.from_bytes(file_bytes[body:body + 2], "little")
            channels = int.from_bytes(file_bytes[body + 2:body + 4], "little")
            rate = int.from_bytes(file_bytes[body + 4:body + 8], "little")
            bits = int.from_bytes(file_bytes[body + 14:body + 16], "little")
            if tag == 0xFFFE and chunk_size >= 40:  # WAVE_FORMAT_EXTENSIBLE
                tag = int.from_bytes(file_bytes[body + 24:body + 26], "little")
            fmt = (tag, channels, rate, bits)
        elif chunk_id == b"data":
            if fmt is None:
                break
            # Some recorders write a 0/oversized data size; use what is there.
            size = min(chunk_size, len(file_bytes) - body) or len(file_bytes) - body
            data = file_bytes[body:body + size]
            tag, channels, rate, bits = fmt
            if tag == 1 and bits == 16:
                samples = array("h")
            elif tag == 3 and bits == 32:
                samples = array("f")
            else:
                raise UnsupportedAudioError("Only 16-bit PCM or 32-bit float WAV is supported.")
            data = data[:len(data) - len(data) % (samples.itemsize * max(channels, 1))]
            samples.frombytes(data)
            if sys.byteorder == "big":
                samples.byteswap()
            if samples.typecode == "f":
                samples = array("h", (int(max(-1.0, min(1.0, v)) * 32767) for v in samples))
            if channels > 1:
                samples = array("h", (
                    sum(samples[i:i + channels]) // channels
                    for i in range(0, len(samples), channels)
                ))
            if sys.byteorder == "big":
                samples.byteswap()
            return samples.tobytes(), rate
        pos = body + chunk_size + (chunk_size & 1)
    raise UnsupportedAudioError("The WAV recording has no audio data.")


def session_timeout_for(file_bytes: bytes) -> float:
    duration = _wav_duration_seconds(file_bytes)
    if duration is None:
        return SESSION_TIMEOUT_UNKNOWN_S
    return max(SESSION_TIMEOUT_MIN_S, min(SESSION_TIMEOUT_MAX_S, 30 + duration * 0.75))


class QuotaExceededError(RuntimeError):
    """Speechmatics refused a new session because too many are open."""


# The Speechmatics plan only allows a few real-time sessions at once, and a
# just-closed session takes a moment to be released. Back-to-back recordings
# (a quick retry, or two people using the app together) then fail with
# "Concurrent Quota Exceeded". Wait briefly and try again instead.
QUOTA_RETRY_DELAYS_S = (2, 3, 5)


async def transcribe_with_retry(
    file_bytes: bytes, language: str | None, vocab: list[str] | None = None
) -> dict:
    for delay in QUOTA_RETRY_DELAYS_S:
        try:
            return await transcribe_realtime(file_bytes, language, vocab)
        except QuotaExceededError as exc:
            logger.warning(f"[transcribe] {exc} - retrying in {delay}s")
            await asyncio.sleep(delay)
    return await transcribe_realtime(file_bytes, language, vocab)


# Speechmatics tends to "correct" a mispronounced word into the real word it
# is closest to (a child saying "تتاب" comes back as "کتاب"). The app can send
# the expected word plus its typical mispronunciations as additional vocab, so
# the recogniser is allowed to write what the child actually said.
MAX_VOCAB_WORDS = 60
MAX_VOCAB_WORD_LEN = 40


def parse_vocab(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except ValueError:
        return []
    if not isinstance(items, list):
        return []
    vocab: list[str] = []
    for item in items:
        if isinstance(item, str):
            word = item.strip()
            if word and len(word) <= MAX_VOCAB_WORD_LEN and word not in vocab:
                vocab.append(word)
        if len(vocab) >= MAX_VOCAB_WORDS:
            break
    return vocab


async def transcribe_realtime(
    file_bytes: bytes, language: str | None, vocab: list[str] | None = None
) -> dict:
    api_key = os.environ.get("SPEECHMATICS_API_KEY")
    final_chunks: list[str] = []
    # Every recognised word with Speechmatics' confidence (0-1), so the app
    # can treat an unsure match on the practised word as "say it again".
    words: list[dict] = []
    sent_chunks = 0
    offset = 0
    pcm, sample_rate = wav_to_pcm16_mono(file_bytes)

    transcription_config = {
        "language": language or "ur",
        "operating_point": OPERATING_POINT,
        "enable_partials": False,
        "max_delay": MAX_DELAY,
        "max_delay_mode": "flexible",
    }
    if vocab:
        transcription_config["additional_vocab"] = [{"content": w} for w in vocab]

    async def run() -> dict:
        nonlocal offset, sent_chunks

        async with websockets.connect(
            RT_URL,
            extra_headers={"Authorization": f"Bearer {api_key}"},
            max_size=None,
        ) as ws:

            async def send_next_chunk():
                nonlocal offset, sent_chunks
                if offset >= len(pcm):
                    # Every AddAudio has been sent and acked - tell the
                    # server we're done.
                    await ws.send(json.dumps({"message": "EndOfStream", "last_seq_no": sent_chunks}))
                    return
                chunk = pcm[offset:offset + CHUNK_SIZE]
                offset += len(chunk)
                sent_chunks += 1
                await ws.send(chunk)

            await ws.send(json.dumps({
                "message": "StartRecognition",
                "audio_format": {
                    "type": "raw",
                    "encoding": "pcm_s16le",
                    "sample_rate": sample_rate,
                },
                "transcription_config": transcription_config,
            }))

            async for raw in ws:
                if isinstance(raw, (bytes, bytearray)):
                    continue  # server never sends binary back, but be safe
                try:
                    data = json.loads(raw)
                except ValueError:
                    continue  # ignore anything that isn't JSON

                msg = data.get("message")

                if msg == "RecognitionStarted":
                    # Kick off streaming; server acks each chunk with
                    # AudioAdded, which drives send_next_chunk - this keeps
                    # us from ever flooding the socket faster than the
                    # server can read.
                    await send_next_chunk()
                elif msg == "AudioAdded":
                    await send_next_chunk()
                elif msg == "AddTranscript":
                    metadata = data.get("metadata") or {}
                    transcript = metadata.get("transcript")
                    if transcript:
                        final_chunks.append(transcript)
                    for result in data.get("results") or []:
                        if result.get("type") != "word":
                            continue
                        alts = result.get("alternatives") or []
                        if alts:
                            words.append({
                                "content": alts[0].get("content", ""),
                                "confidence": alts[0].get("confidence"),
                            })
                elif msg == "EndOfTranscript":
                    return {"text": " ".join(final_chunks).strip(), "words": words}
                elif msg == "Error":
                    error_cls = (
                        QuotaExceededError
                        if data.get("type") == "quota_exceeded"
                        else RuntimeError
                    )
                    raise error_cls(
                        f"Speechmatics real-time error ({data.get('type')}): {data.get('reason')}"
                    )
                # Info / Warning messages are safe to ignore.

            # Socket closed without EndOfTranscript.
            raise RuntimeError("Speechmatics WebSocket closed before finishing")

    try:
        return await asyncio.wait_for(run(), timeout=session_timeout_for(file_bytes))
    except asyncio.TimeoutError:
        raise RuntimeError("Speechmatics real-time session timed out")
    except websockets.exceptions.WebSocketException as exc:
        raise RuntimeError(f"Speechmatics WebSocket error: {exc}")


@router.post("/api/transcribe")
async def transcribe(
    background: BackgroundTasks,
    audio: UploadFile | None = None,
    language: str = Form(default=None),
    vocab: str = Form(default=None),
):
    if audio is None:
        raise HTTPException(status_code=400, detail="No audio file received")

    file_bytes = await audio.read()

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Audio file too large (max 25 MB)")

    logger.info(f"[transcribe] received file: {audio.filename}, size: {len(file_bytes)} bytes")
    logger.info(f"[transcribe] streaming to Speechmatics real-time ({RT_URL})")

    vocab_words = parse_vocab(vocab)

    # A copy of the recording is kept after the reply is sent (only when
    # storage is configured; see recording_store.py), so it never slows
    # down the child's result.
    def keep(result: dict | None = None, error: str | None = None) -> None:
        background.add_task(
            save_recording, file_bytes,
            language=language, vocab=vocab_words, result=result, error=error,
        )

    try:
        if vocab_words:
            logger.info(f"[transcribe] additional vocab: {len(vocab_words)} words")
        result = await transcribe_with_retry(file_bytes, language, vocab_words)
        keep(result)
        # "text" is unchanged for older app versions; "words" is new.
        return {"text": result["text"], "words": result["words"]}
    except UnsupportedAudioError as exc:
        return JSONResponse(status_code=415, content={"error": str(exc)})
    except Exception as exc:
        logger.error(f"Transcription error: {exc}")
        keep(error=str(exc))
        return JSONResponse(status_code=500, content={"error": str(exc)}, background=background)
