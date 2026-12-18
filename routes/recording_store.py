"""
Keeps a copy of every recording (and what Speechmatics heard) in a private
Supabase Storage bucket, so the project owner builds up their own dataset.

Nothing here identifies the child: the app sends only the audio, the language
and the expected word(s), and that is all that is stored.

Turned on by setting, on the server (Render -> Environment):
    RECORDINGS_SUPABASE_URL      https://<project>.supabase.co
    RECORDINGS_SUPABASE_KEY      a Supabase secret key ("sb_secret_...")
                                 or the legacy service_role key
    RECORDINGS_BUCKET            optional, default "recordings" (make it private)
If the URL or key is missing, recordings are simply not stored.

Each recording becomes two files in the bucket:
    YYYY-MM-DD/HHMMSS_<id>.wav   the audio exactly as the app sent it
    YYYY-MM-DD/HHMMSS_<id>.json  text, words + confidence, expected words, ...
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone

logger = logging.getLogger("uvicorn.error")

UPLOAD_TIMEOUT_S = 20


def _settings() -> tuple[str, str, str] | None:
    url = (os.environ.get("RECORDINGS_SUPABASE_URL") or "").strip().rstrip("/")
    key = (os.environ.get("RECORDINGS_SUPABASE_KEY") or "").strip()
    bucket = (os.environ.get("RECORDINGS_BUCKET") or "recordings").strip()
    if not url or not key or not bucket:
        return None
    return url, key, bucket


def is_enabled() -> bool:
    return _settings() is not None


def recording_paths(now: datetime | None = None, rec_id: str | None = None) -> tuple[str, str]:
    """Bucket paths of one recording's audio and its details."""
    now = now or datetime.now(timezone.utc)
    rec_id = rec_id or uuid.uuid4().hex[:12]
    base = f"{now:%Y-%m-%d}/{now:%H%M%S}_{rec_id}"
    return f"{base}.wav", f"{base}.json"


def _upload(url: str, key: str, bucket: str, path: str, body: bytes, content_type: str) -> None:
    quoted = urllib.parse.quote(path)
    headers = {
        "apikey": key,
        "Content-Type": content_type,
        "x-upsert": "false",
    }
    # Legacy service_role keys are JWTs and also go in Authorization. The
    # newer "sb_secret_..." keys are not JWTs: Supabase wants them only in
    # the apikey header and refuses them as a Bearer token.
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"{url}/storage/v1/object/{bucket}/{quoted}",
        data=body,
        method="POST",
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=UPLOAD_TIMEOUT_S) as res:
        res.read()


def save_recording(
    audio: bytes,
    *,
    language: str | None,
    vocab: list[str] | None,
    result: dict | None,
    error: str | None = None,
) -> bool:
    """Stores one recording. Never raises: a storage problem must not affect
    the child's result. Returns True when both files were saved."""
    settings = _settings()
    if settings is None or not audio:
        return False
    url, key, bucket = settings
    now = datetime.now(timezone.utc)
    wav_path, json_path = recording_paths(now)
    details = {
        "saved_at": now.isoformat(),
        "language": language or "ur",
        "expected": vocab or [],
        "text": (result or {}).get("text", ""),
        "words": (result or {}).get("words", []),
        "error": error,
        "audio_bytes": len(audio),
        "audio_file": wav_path,
    }
    try:
        _upload(url, key, bucket, wav_path, audio, "audio/wav")
        _upload(
            url, key, bucket, json_path,
            json.dumps(details, ensure_ascii=False, indent=2).encode("utf-8"),
            "application/json",
        )
        logger.info(f"[recordings] saved {wav_path}")
        return True
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:200].decode("utf-8", "replace")
        logger.warning(f"[recordings] save failed {exc.code}: {detail}")
    except Exception as exc:  # network, timeout, ...
        logger.warning(f"[recordings] save failed: {exc}")
    return False
