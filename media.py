"""Fictional audio transcription and bounded document integrity checks."""
import hashlib
import io
import os
import tempfile
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def whisper_model():
    from faster_whisper import WhisperModel
    return WhisperModel(os.getenv("WHISPER_MODEL","base"),device=os.getenv("WHISPER_DEVICE","cpu"),
                        compute_type=os.getenv("WHISPER_COMPUTE_TYPE","int8"),
                        download_root=os.getenv("WHISPER_CACHE") or None)

def transcribe_audio(data: bytes, suffix: str):
    if suffix.lower() not in {".wav",".mp3",".m4a",".ogg",".webm",".flac"}:
        raise ValueError("Unsupported audio extension")
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/("consultation"+suffix.lower())
        path.write_bytes(data)
        # Decode a bounded duration to avoid large compressed-audio expansion.
        import av
        import numpy as np
        chunks=[]
        count=0
        with av.open(str(path)) as container:
            stream=next((s for s in container.streams if s.type=="audio"),None)
            if stream is None:
                raise ValueError("No audio stream")
            resampler=av.AudioResampler(format="s16",layout="mono",rate=16000)
            for frame in container.decode(stream):
                for converted in resampler.resample(frame):
                    chunk=converted.to_ndarray().reshape(-1)
                    count+=len(chunk)
                    if count>16000*600:
                        raise ValueError("Audio exceeds ten-minute demo limit")
                    chunks.append(chunk)
            for converted in resampler.resample(None):
                chunk=converted.to_ndarray().reshape(-1)
                count+=len(chunk)
                if count>16000*600:
                    raise ValueError("Audio exceeds ten-minute demo limit")
                chunks.append(chunk)
        if not chunks:
            raise ValueError("Audio is empty")
        audio=np.concatenate(chunks).astype("float32")/32768
        segments,info=whisper_model().transcribe(audio,beam_size=3,vad_filter=True,condition_on_previous_text=False)
        items=[{"start":s.start,"end":s.end,"text":s.text.strip()} for s in segments if s.text.strip()]
        return {"transcript":" ".join(s["text"] for s in items),"segments":items,"language":info.language,
                "status":"pending_clinician_review","warning":"Verify against the recording; transcription can omit or alter words. Audio is not retained."}

def inspect_document(data: bytes, filename: str):
    suffix=Path(filename).suffix.lower()
    if not data or len(data)>5*1024*1024:
        raise ValueError("Document must be between 1 byte and 5 MiB")
    if suffix==".pdf":
        if not data.startswith(b"%PDF-"):
            raise ValueError("Invalid PDF signature")
        from pypdf import PdfReader
        reader=PdfReader(io.BytesIO(data),strict=True)
        if reader.is_encrypted:
            raise ValueError("Encrypted PDF not supported")
        pages=len(reader.pages)
        if not 1<=pages<=50:
            raise ValueError("PDF must contain 1–50 pages")
        # Parse structure only: no rendering, JavaScript execution or content trust.
        kind="pdf"
    elif suffix==".txt":
        decoded=data.decode("utf-8")
        if not decoded.strip() or "\x00" in decoded:
            raise ValueError("Invalid or empty text document")
        kind="text"
        pages=None
    else:
        raise ValueError("Only PDF and UTF-8 TXT documents are accepted")
    return {"sha256":hashlib.sha256(data).hexdigest(),"size_bytes":len(data),"kind":kind,"pages":pages,
            "integrity_checked":True,"content_verified":False,
            "warning":"Format and hash checked only. Not malware scanning, authenticity or clinical verification."}
