"""Dublagy dubbing engine.

Paste a video link (or upload a file) -> fetch -> transcribe with
faster-whisper -> translate to Arabic -> Egyptianize the wording ->
speak it with an ar-EG voice (Salma / Shakir) -> mux over the video
with the original audio lowered -> downloadable MP4 + SRT.

Long videos are accepted (MAX_SECONDS, default one hour) and handled
one job at a time; transcription streams from disk instead of loading
the whole audio track into memory, so length costs waiting time, not
a rejection. Mark explicitly rejected capping video length (2026-12-15).
"""
import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

import edge_tts
from deep_translator import GoogleTranslator, MyMemoryTranslator
from gtts import gTTS
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

MAX_SECONDS = int(os.environ.get("MAX_SECONDS", "3600"))
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")
WORK = Path(tempfile.gettempdir()) / "dublagy-jobs"
WORK.mkdir(parents=True, exist_ok=True)

VOICES = {"female": "ar-EG-SalmaNeural", "male": "ar-EG-ShakirNeural"}
LANGUAGES = {
    "auto": None, "en": "en", "es": "es", "it": "it", "tl": "tl",
    "fr": "fr", "de": "de", "pt": "pt", "nl": "nl",
}

app = FastAPI(title="Dublagy Engine")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

jobs: dict[str, dict] = {}
lock = threading.Lock()
_model = None


def get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        _model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    return _model


# --- Egyptianizing -------------------------------------------------------
# Google Translate returns Modern Standard Arabic. These swaps push the
# wording toward Egyptian dialect; the ar-EG voice does the rest.
EGYPTIAN_SWAPS = [
    (r"\bالآن\b", "دلوقتي"), (r"\bماذا\b", "إيه"), (r"\bلماذا\b", "ليه"),
    (r"\bكيف\b", "إزاي"), (r"\bأين\b", "فين"), (r"\bمتى\b", "إمتى"),
    (r"\bهذا\b", "ده"), (r"\bهذه\b", "دي"), (r"\bذلك\b", "ده"),
    (r"\bأريد\b", "عايز"), (r"\bتريد\b", "عايز"), (r"\bيريد\b", "عايز"),
    (r"\bلا أستطيع\b", "مش قادر"), (r"\bلا يمكنني\b", "مش قادر"),
    (r"\bسوف\b", "هـ"), (r"\bجداً\b", "أوي"), (r"\bكثيراً\b", "كتير"),
    (r"\bأيضاً\b", "كمان"), (r"\bفقط\b", "بس"), (r"\bحسناً\b", "تمام"),
    (r"\bنعم\b", "أيوه"), (r"\bلا بأس\b", "معلش"), (r"\bآسف\b", "معلش"),
    (r"\bرجل\b", "راجل"), (r"\bامرأة\b", "ست"), (r"\bفتاة\b", "بنت"),
    (r"\bالمال\b", "الفلوس"), (r"\bنقود\b", "فلوس"),
    (r"\bأحبك\b", "بحبك"), (r"\bأعرف\b", "عارف"), (r"\bلا أعرف\b", "مش عارف"),
    (r"\bانتظر\b", "استنى"), (r"\bتعال\b", "تعالى"), (r"\bاذهب\b", "روح"),
    (r"\bانظر\b", "بص"), (r"\bاستمع\b", "اسمع"), (r"\bقل لي\b", "قولي"),
    (r"\bما اسمك\b", "اسمك إيه"), (r"\bشكراً لك\b", "شكراً ليك"),
    (r"\bمن فضلك\b", "لو سمحت"), (r"\bبالفعل\b", "فعلاً"),
    (r"\bربما\b", "يمكن"), (r"\bيجب أن\b", "لازم"),
    (r"\bليس\b", "مش"), (r"\bلست\b", "مش"), (r"\bليست\b", "مش"),
    (r"\bسأذهب\b", "هروح"), (r"\bسأفعل\b", "هعمل"), (r"\bأفعل\b", "بعمل"),
    (r"\bأذهب\b", "بروح"), (r"\bأرى\b", "شايف"), (r"\bأشعر\b", "حاسس"),
    (r"\bأعتقد\b", "أظن"), (r"\bلأنني\b", "عشان أنا"), (r"\bلأن\b", "عشان"),
    (r"\bلكن\b", "بس"), (r"\bولكن\b", "بس"), (r"\bعندما\b", "لما"),
    (r"\bإذا\b", "لو"), (r"\bلن\b", "مش هـ"), (r"\bلم\b", "ما"),
    (r"\bالذي\b", "اللي"), (r"\bالتي\b", "اللي"), (r"\bالذين\b", "اللي"),
    (r"\bشيء\b", "حاجة"), (r"\bأشياء\b", "حاجات"), (r"\bشخص\b", "واحد"),
    (r"\bالناس\b", "الناس"), (r"\bالعمل\b", "الشغل"), (r"\bأعمل\b", "بشتغل"),
    (r"\bسعيد\b", "مبسوط"), (r"\bحزين\b", "زعلان"), (r"\bجميل\b", "حلو"),
    (r"\bرائع\b", "تحفة"), (r"\bمذهل\b", "رهيب"), (r"\bبالتأكيد\b", "أكيد"),
    (r"\bطبعاً\b", "طبعاً"), (r"\bأبداً\b", "أبداً"), (r"\bدائماً\b", "دايماً"),
    (r"\bقليلاً\b", "شوية"), (r"\bالآن\b", "دلوقتي"), (r"\bغداً\b", "بكرة"),
    (r"\bأمس\b", "امبارح"), (r"\bاليوم\b", "النهارده"), (r"\bهنا\b", "هنا"),
    (r"\bهناك\b", "هناك"), (r"\bمعاً\b", "مع بعض"), (r"\bوحده\b", "لوحده"),
    (r"\bنفسي\b", "نفسي"), (r"\bحقاً\b", "بجد"), (r"\bفعلاً\b", "فعلاً"),
]


def egyptianize(text: str) -> str:
    for pattern, replacement in EGYPTIAN_SWAPS:
        text = re.sub(pattern, replacement, text)
    return text


MYMEMORY_LOCALES = {
    "en": "en-GB", "es": "es-ES", "it": "it-IT", "tl": "tl-PH",
    "fr": "fr-FR", "de": "de-DE", "pt": "pt-PT", "nl": "nl-NL",
}


def translate_to_egyptian(text: str, source: str) -> str:
    # Free translation endpoints rate-limit shared IPs, so try Google
    # (twice, with a pause), then MyMemory (which can target Egyptian
    # Arabic directly). MyMemory caps requests at ~500 chars, so long
    # chunks go sentence by sentence there.
    import time

    for attempt in range(2):
        try:
            translated = GoogleTranslator(
                source=source or "auto", target="ar").translate(text)
            if translated:
                return egyptianize(translated)
        except Exception:
            if attempt == 0:
                time.sleep(2)
    locale = MYMEMORY_LOCALES.get(source)
    if locale:
        parts = [text] if len(text) <= 450 else re.split(r"(?<=[.!؟?])\s+", text)
        out = []
        for part in parts:
            if not part.strip():
                continue
            translated = MyMemoryTranslator(
                source=locale, target="ar-EG").translate(part[:450])
            if not translated or "MYMEMORY WARNING" in translated:
                break
            out.append(translated)
        if out:
            return egyptianize(" ".join(out))
    raise RuntimeError("translation service is busy, try again in a few minutes")


# --- Pipeline ------------------------------------------------------------
def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[-500:] or "command failed")


def fetch_video(url: str, dest_dir: Path) -> Path:
    out = dest_dir / "source.%(ext)s"
    run([
        "yt-dlp", "--no-playlist",
        # Some sites (Facebook especially) refuse yt-dlp's default
        # user-agent from datacenter IPs; a browser UA gets through.
        "--user-agent",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "--download-sections", f"*0-{MAX_SECONDS}",
        # Cap width too: vertical videos are 1080 wide at 720p height.
        "-f", "best[width<=720][height<=1280]/best[height<=720]/best",
        "-o", str(out), "--", url,
    ])
    files = [p for p in dest_dir.glob("source.*") if p.suffix != ".part"]
    if not files:
        raise RuntimeError("could not fetch the video from this link")
    return files[0]


def transcribe(video: Path, language: str | None) -> tuple[list[dict], str]:
    wav = video.with_suffix(".wav")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn",
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)])
    # Hand faster-whisper the file path, not an in-memory array: an hour
    # of 16 kHz float32 audio is ~230 MB before the model even starts,
    # which is exactly how long videos would OOM a small free host.
    segments, info = get_model().transcribe(str(wav), language=language, vad_filter=True)
    out = [{"start": s.start, "end": s.end, "text": s.text.strip()}
           for s in segments if s.text.strip()]
    return out, info.language


def segment_voice(wav: Path, start: float, end: float, fallback: str) -> str:
    """Pick male/female ar-EG voice from the speaker's pitch (autocorrelation).

    Median fundamental frequency below ~165 Hz reads male, above reads
    female. This gives the site engine the two-voice behaviour of the
    hand-made dubs without a diarization model (too heavy for 512 MB).
    """
    try:
        import numpy as np
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(max(end-start,0.3)),
             "-i", str(wav), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
            capture_output=True)
        audio = np.frombuffer(proc.stdout, dtype=np.float32)
        if len(audio) < 4000:
            return fallback
        pitches = []
        frame, hop = 1024, 512
        for i in range(0, len(audio) - frame, hop):
            chunk = audio[i:i+frame]
            if float(np.sqrt(np.mean(chunk**2))) < 0.02:
                continue
            corr = np.correlate(chunk, chunk, mode="full")[frame-1:]
            lo, hi = int(16000/400), int(16000/70)
            lag = lo + int(np.argmax(corr[lo:hi]))
            if corr[lag] > 0.3 * corr[0]:
                pitches.append(16000 / lag)
        if len(pitches) < 3:
            return fallback
        median = float(np.median(pitches))
        return VOICES["male"] if median < 165 else VOICES["female"]
    except Exception:
        return fallback


async def speak(text: str, voice: str, out: Path) -> None:
    # Verify each attempt actually produced audio: both services can
    # fail quietly and leave an empty file, which used to surface as
    # silent stretches in the dubbed video.
    try:
        await edge_tts.Communicate(text, voice).save(str(out))
        if out.exists() and out.stat().st_size > 0:
            return
    except Exception:
        pass
    # Fallback Arabic voice if the ar-EG service is unreachable.
    gTTS(text, lang="ar").save(str(out))
    if not out.exists() or out.stat().st_size == 0:
        raise RuntimeError("voice service is busy, try again in a few minutes")


def duration_of(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return float(proc.stdout.strip() or 0)


def group_segments(segments: list[dict], max_len: float = 12, max_chars: int = 180) -> list[dict]:
    """Merge whisper's short fragments into natural spoken chunks.

    Speaking fragment by fragment sounds choppy; grouping neighbours
    separated by a short pause (up to ~12s / 180 chars per chunk) is
    what made the hand-made sample sound natural.
    """
    groups: list[dict] = []
    for seg in segments:
        if (groups and seg["start"] - groups[-1]["end"] < 0.4
                and seg["end"] - groups[-1]["start"] <= max_len
                and len(groups[-1]["text"]) + len(seg["text"]) <= max_chars):
            groups[-1]["end"] = seg["end"]
            groups[-1]["text"] += " " + seg["text"]
        else:
            groups.append(dict(seg))
    return groups


def srt_time(seconds: float) -> str:
    ms = int(seconds * 1000)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def dub(job_id: str, url: str | None, upload: Path | None,
        language: str, voice_key: str) -> None:
    job = jobs[job_id]
    job_dir = WORK / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        with lock:  # one job at a time on a free host
            job["status"] = "fetching"
            video = fetch_video(url, job_dir) if url else upload
            job["status"] = "transcribing"
            segments, detected = transcribe(video, LANGUAGES.get(language))
            wav = video.with_suffix(".wav")
            if not segments:
                raise RuntimeError("no speech found in this video")
            job["detected_language"] = detected

            job["status"] = "dubbing"
            auto_voice = voice_key == "auto"
            voice = VOICES.get(voice_key, VOICES["female"])
            segments = group_segments(segments, 5, 90) if auto_voice else group_segments(segments)
            clips, srt_lines = [], []
            for i, seg in enumerate(segments):
                arabic = translate_to_egyptian(seg["text"], detected)
                seg["arabic"] = arabic
                clip = job_dir / f"seg-{i:03d}.mp3"
                seg_voice = segment_voice(wav, seg["start"], seg["end"], voice) if auto_voice else voice
                seg["voice"] = seg_voice
                asyncio.run(speak(arabic, seg_voice, clip))
                clips.append((seg["start"], seg["end"], clip))
                srt_lines.append(
                    f"{i + 1}\n{srt_time(seg['start'])} --> {srt_time(seg['end'])}\n{arabic}\n")
            (job_dir / "dubbed.srt").write_text("\n".join(srt_lines), encoding="utf-8")

            job["status"] = "mixing"
            inputs, filters, labels = ["-i", str(video)], ["[0:a]volume=0.07[bg]"], ["[bg]"]
            cursor = 0.0  # when the previous dubbed clip finishes
            for i, (start, end, clip) in enumerate(clips, start=1):
                inputs += ["-i", str(clip)]
                slot = max(end - start, 0.5)
                # Natural pace matters more than exact lip timing:
                # cap speed-up at 1.15x (faster sounded rushed and was
                # rejected) and let a clip run into the next pause,
                # delaying the following clip instead of overlapping.
                clip_len = duration_of(clip)
                speed = min(max(clip_len / slot, 1.0), 1.15)
                place = max(start, cursor)
                cursor = place + clip_len / speed
                filters.append(
                    f"[{i}:a]atempo={speed:.2f},adelay={int(place * 1000)}:all=1[a{i}]")
                labels.append(f"[a{i}]")
            filters.append(
                "".join(labels)
                + f"amix=inputs={len(labels)}:duration=first:dropout_transition=0:normalize=0,"
                + "alimiter=limit=0.95[aout]")
            out = job_dir / "dubbed.mp4"
            run(["ffmpeg", "-y", "-v", "error", *inputs,
                 "-filter_complex", ";".join(filters),
                 "-map", "0:v", "-map", "[aout]",
                 "-vf", "scale='min(720,iw)':-2",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
                 "-c:a", "aac", "-b:a", "128k", "-t", str(MAX_SECONDS),
                 "-movflags", "+faststart", str(out)])
            job["segments"] = segments
            job["status"] = "done"
    except Exception as exc:  # noqa: BLE001 - reported to the user as-is
        job["status"] = "error"
        job["error"] = str(exc)[-500:]


# --- API -----------------------------------------------------------------
class DubRequest(BaseModel):
    url: str
    language: str = "auto"
    voice: str = "auto"


@app.get("/health")
def health():
    return {"ok": True, "max_seconds": MAX_SECONDS, "model": WHISPER_MODEL}


@app.post("/dub")
def dub_from_link(req: DubRequest):
    if not req.url.startswith(("http://", "https://")):
        raise HTTPException(400, "invalid link")
    job_id = uuid.uuid4().hex[:12]
    jobs[job_id] = {"status": "queued"}
    threading.Thread(
        target=dub, args=(job_id, req.url, None, req.language, req.voice),
        daemon=True).start()
    return {"job_id": job_id}


@app.post("/dub/upload")
async def dub_from_upload(file: UploadFile = File(...),
                          language: str = Form("auto"),
                          voice: str = Form("auto")):
    job_id = uuid.uuid4().hex[:12]
    job_dir = WORK / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    dest = job_dir / f"source{Path(file.filename or 'video.mp4').suffix}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    jobs[job_id] = {"status": "queued"}
    threading.Thread(
        target=dub, args=(job_id, None, dest, language, voice), daemon=True).start()
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job")
    return job


@app.get("/jobs/{job_id}/video")
def job_video(job_id: str):
    path = WORK / job_id / "dubbed.mp4"
    if not path.exists():
        raise HTTPException(404, "not ready")
    return FileResponse(path, media_type="video/mp4", filename="dublagy.mp4")


@app.get("/jobs/{job_id}/subtitles")
def job_subtitles(job_id: str):
    path = WORK / job_id / "dubbed.srt"
    if not path.exists():
        raise HTTPException(404, "not ready")
    return FileResponse(path, media_type="text/plain", filename="dublagy.srt")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
