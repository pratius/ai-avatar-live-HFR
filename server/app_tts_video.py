#!/usr/bin/env python3
"""
LivePortrait / SadTalker TTS Avatar API - minimal, synchronous version (FULLY LOCAL)

Default:
- LivePortrait base animation (cached per avatar)
- Piper TTS (local, English + Arabic)
- Audio merged into base video with loud AAC track
- Returns JSON with a playable video URL for the frontend

Optional:
- SadTalker pipeline (engine='sadtalker') for higher-quality lip-sync (slower)
"""

import uuid
import sys
import os
import subprocess
import hashlib
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Form, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
CURRENT_FILE = Path(__file__).resolve()
BASE_DIR = CURRENT_FILE.parent              # /Users/admin/Downloads/ai-avatar/server
ROOT_DIR = BASE_DIR.parent                  # /Users/admin/Downloads/ai-avatar

LP_DIR = ROOT_DIR / "LivePortrait"          # /Users/admin/Downloads/ai-avatar/LivePortrait
SADTALKER_DIR = ROOT_DIR / "SadTalker"      # /Users/admin/Downloads/ai-avatar/SadTalker

SERVER_DIR = BASE_DIR                       # /Users/admin/Downloads/ai-avatar/server

ASSETS_DIR = LP_DIR / "assets" / "examples"
DEFAULT_SOURCE = ASSETS_DIR / "source" / "s9.jpg"

OUTPUT_DIR = SERVER_DIR / "outputs"
AUDIO_DIR = SERVER_DIR / "audio"
STATIC_DIR = SERVER_DIR / "static"
UPLOADS_DIR = SERVER_DIR / "uploads"

# driving files (LivePortrait)
DRIVING_DIR = ASSETS_DIR / "driving"
DRIVING_MP4 = DRIVING_DIR / "d0.mp4"
DRIVING_PKL = DRIVING_DIR / "d0.pkl"   # created after first heavy run

for d in [OUTPUT_DIR, AUDIO_DIR, STATIC_DIR, UPLOADS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------
# Piper paths & models
# -------------------------------------------------------------------

# We assume you installed Piper in THIS conda env (sadtalker),
# so its binary lives next to python, e.g.:
# /opt/homebrew/Caskroom/miniforge/base/envs/sadtalker/bin/piper
PIPER_BIN = Path(os.environ.get("PIPER_BIN", Path(sys.executable).parent / "piper"))

PIPER_MODELS = {
    "en": SERVER_DIR / "piper_voices" / "en_US-amy-low.onnx",
    "ar": SERVER_DIR / "piper_voices" / "ar_JO-kareem-low.onnx",
}
PIPER_DEFAULT_LANG = "en"

# -------------------------------------------------------------------
# FastAPI app
# -------------------------------------------------------------------
app = FastAPI(title="Avatar TTS API (LivePortrait + SadTalker + Piper)")

# CORS so your HTML fetch() works from file:// or :5500 etc.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # for dev; tighten later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static assets (optional)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Serve generated videos from /outputs
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def avatar_cache_key(source_img: Path) -> str:
    """Create a stable key from the avatar image bytes."""
    h = hashlib.md5()
    with source_img.open("rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]


async def tts_to_wav(text: str, out_path: Path, language: str = "en") -> None:
    """
    Use local Piper to generate a WAV file in the current (sadtalker) env.
    """
    language = language or PIPER_DEFAULT_LANG
    if language not in PIPER_MODELS:
        language = PIPER_DEFAULT_LANG

    model_path = PIPER_MODELS[language]
    if not Path(model_path).exists():
        raise RuntimeError(
            f"Piper model not found: {model_path}. "
            f"Update PIPER_MODELS in app_tts_video.py to point to your .onnx voices."
        )

    if len(text) > 2000:
        text = text[:1997] + "..."

    if not PIPER_BIN.exists():
        raise RuntimeError(
            f"Piper binary not found at {PIPER_BIN}. "
            f"Make sure this env has piper installed, or set PIPER_BIN env var."
        )

    cmd = [
        str(PIPER_BIN),
        "--model", str(model_path),
        "--output_file", str(out_path),
    ]

    print("[tts_to_wav] CMD:", " ".join(cmd))

    # PATH mostly irrelevant since we use PIPER_BIN, but we keep it:
    env = os.environ.copy()
    env["PATH"] = "/opt/homebrew/bin:" + env.get("PATH", "")

    proc = subprocess.run(
        cmd,
        input=text.encode("utf-8"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=env,
    )

    if proc.returncode != 0 or not out_path.exists():
        err_msg = proc.stderr.decode("utf-8", errors="ignore")
        raise RuntimeError(f"Piper TTS failed (code {proc.returncode}): {err_msg}")

    print(f"[tts_to_wav] Wrote audio: {out_path} ({out_path.stat().st_size} bytes)")


def run_liveportrait(source_img: Path, audio_wav: Path) -> Path:
    """
    1. Use (or create) cached base animation for this avatar.
    2. Replace the base video's audio with our Piper TTS WAV
       (up-sampled to 44.1 kHz stereo + heavy volume boost).
    """
    session_id = uuid.uuid4().hex[:8]
    final_video = OUTPUT_DIR / f"avatar_{session_id}.mp4"

    animations_dir = LP_DIR / "animations"
    animations_dir.mkdir(exist_ok=True)

    # ---------- 1) Base animation cache per avatar ----------
    key = avatar_cache_key(source_img)
    base_anim = animations_dir / f"{key}__base.mp4"

    if not base_anim.exists():
        driving_input = DRIVING_PKL if DRIVING_PKL.exists() else DRIVING_MP4
        print(f"[run_liveportrait] driving_input = {driving_input.name}")

        cmd = [
            sys.executable,
            "inference.py",
            "-s", str(source_img),
            "-d", str(driving_input),
            "--flag-force-cpu",
        ]
        print("[run_liveportrait] CMD:", " ".join(cmd))

        env = os.environ.copy()
        env["PYTORCH_NO_MPS"] = "1"
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""

        before = set(animations_dir.glob("*.mp4"))
        result = subprocess.run(cmd, cwd=str(LP_DIR), env=env)
        if result.returncode != 0:
            raise RuntimeError(f"inference.py failed with code {result.returncode}")

        after = set(animations_dir.glob("*.mp4"))
        new_files = sorted(list(after - before), key=lambda p: p.stat().st_mtime)
        if not new_files:
            raise RuntimeError(f"No .mp4 found in {animations_dir} after inference")

        lp_video = new_files[-1]
        print("[run_liveportrait] Using generated video:", lp_video)

        lp_video.replace(base_anim)
        print("[run_liveportrait] Cached base animation:", base_anim)
    else:
        print("[run_liveportrait] Using cached base animation:", base_anim)

    # ---------- 2) Replace audio with our TTS WAV ----------
    print(f"[run_liveportrait] Using TTS WAV: {audio_wav} (size={audio_wav.stat().st_size} bytes)")
    tmp_out = OUTPUT_DIR / f"tmp_{session_id}.mp4"

    cmd2 = [
        "ffmpeg", "-y",
        "-i", str(base_anim),        # 0:v
        "-i", str(audio_wav),        # 1:a
        "-filter_complex",
        "[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
        "volume=15[aud]",
        "-map", "0:v:0",
        "-map", "[aud]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "160k",
        "-shortest",
        "-movflags", "+faststart",
        str(tmp_out),
    ]
    print("[run_liveportrait] ffmpeg replace-audio CMD:", " ".join(cmd2))

    proc = subprocess.run(
        cmd2,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        print("[run_liveportrait] ffmpeg stdout:", proc.stdout)
        print("[run_liveportrait] ffmpeg stderr:", proc.stderr)
        raise RuntimeError(f"ffmpeg failed with code {proc.returncode}")

    tmp_out.rename(final_video)
    print(f"[run_liveportrait] Final video: {final_video} (size={final_video.stat().st_size} bytes)")

    try:
        insp = subprocess.run(
            ["ffmpeg", "-i", str(final_video)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        print("[run_liveportrait] Final video streams:")
        print(insp.stderr)
    except Exception as e:
        print("[run_liveportrait] Could not inspect final video:", e)

    return final_video


def run_sadtalker(source_img: Path, audio_wav: Path) -> Path:
    """
    Run SadTalker to create a high-quality lip-sync video.
    NOTE: This is slow on CPU; best to run on GPU.
    """
    if not SADTALKER_DIR.exists():
        raise RuntimeError(f"SadTalker directory not found: {SADTALKER_DIR}")

    result_dir = SADTALKER_DIR / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    session_id = uuid.uuid4().hex[:8]

    cmd = [
        sys.executable,
        "inference.py",
        "--source_image", str(source_img),
        "--driven_audio", str(audio_wav),
        "--result_dir", str(result_dir),
        "--still",
        "--preprocess", "full",
    ]

    print("[run_sadtalker] CMD:", " ".join(cmd))

    env = os.environ.copy()
    # If you have GPU, adjust this:
    env["CUDA_VISIBLE_DEVICES"] = ""  # force CPU
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    before = set(result_dir.glob("*.mp4"))
    proc = subprocess.run(
        cmd,
        cwd=str(SADTALKER_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if proc.returncode != 0:
        print("[run_sadtalker] stdout:", proc.stdout)
        print("[run_sadtalker] stderr:", proc.stderr)
        raise RuntimeError(f"SadTalker inference failed with code {proc.returncode}")

    after = set(result_dir.glob("*.mp4"))
    new_files = sorted(list(after - before), key=lambda p: p.stat().st_mtime)

    if not new_files:
        all_mp4 = sorted(result_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        if not all_mp4:
            raise RuntimeError(f"No mp4 found in SadTalker results: {result_dir}")
        video_path = all_mp4[-1]
    else:
        video_path = new_files[-1]

    print(f"[run_sadtalker] Final video: {video_path} (size={video_path.stat().st_size} bytes)")

    final_video = OUTPUT_DIR / f"sadtalker_{session_id}.mp4"
    final_video.write_bytes(video_path.read_bytes())
    return final_video


def save_uploaded_avatar(upload: UploadFile) -> Optional[Path]:
    """
    Save uploaded avatar image to server/uploads and return path.
    """
    try:
        ext = Path(upload.filename).suffix or ".jpg"
        avatar_path = UPLOADS_DIR / f"avatar_{uuid.uuid4().hex}{ext}"
        with avatar_path.open("wb") as f:
            f.write(upload.file.read())
        print(f"[save_uploaded_avatar] saved -> {avatar_path}")
        return avatar_path
    except Exception as e:
        print(f"[save_uploaded_avatar] error: {e}")
        return None


# -------------------------------------------------------------------
# API endpoints
# -------------------------------------------------------------------
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "liveportrait_dir": str(LP_DIR),
        "liveportrait_exists": LP_DIR.exists(),
        "default_source_exists": DEFAULT_SOURCE.exists(),
        "driving_mp4_exists": DRIVING_MP4.exists(),
        "driving_pkl_exists": DRIVING_PKL.exists(),
        "sadtalker_dir": str(SADTALKER_DIR),
        "sadtalker_exists": SADTALKER_DIR.exists(),
        "piper_bin": str(PIPER_BIN),
        "piper_bin_exists": PIPER_BIN.exists(),
    }


@app.post("/talk")
async def talk(
    text: str = Form(...),
    language: str = Form("en"),          # "en" or "ar"
    avatar: Optional[UploadFile] = File(None),
    engine: str = Form("liveportrait"),  # "liveportrait" or "sadtalker"
):
    """
    1) Piper TTS -> WAV
    2) LivePortrait or SadTalker
    3) Return { video_url, engine }
    """
    if not text.strip():
        return JSONResponse({"error": "Text is empty"}, status_code=400)

    engine = engine.lower().strip()
    if engine not in ("liveportrait", "sadtalker"):
        engine = "liveportrait"

    audio_path: Optional[Path] = None
    avatar_path: Optional[Path] = None

    try:
        # 1) TTS
        audio_path = AUDIO_DIR / f"tts_{uuid.uuid4().hex}.wav"
        await tts_to_wav(text, audio_path, language=language)

        # 2) avatar selection
        if avatar and avatar.filename:
            avatar_path = save_uploaded_avatar(avatar) or DEFAULT_SOURCE
        else:
            avatar_path = DEFAULT_SOURCE

        # 3) engine
        if engine == "sadtalker":
            print("[/talk] Using SadTalker engine (HQ, slow)")
            video_path = run_sadtalker(avatar_path, audio_path)
        else:
            print("[/talk] Using LivePortrait engine (fast)")
            video_path = run_liveportrait(avatar_path, audio_path)

        video_url = f"/outputs/{video_path.name}"
        return JSONResponse({"video_url": video_url, "engine": engine})

    except Exception as e:
        err = str(e)
        print("[/talk] ERROR:", err)
        return JSONResponse({"error": err}, status_code=500)
    finally:
        # keep WAVs for debugging for now
        pass


@app.get("/")
async def root():
    return {
        "message": "Avatar TTS API (LivePortrait + SadTalker + Piper)",
        "usage": (
            "POST /talk (form-data: text, language=[en|ar], "
            "avatar(optional image), engine=[liveportrait|sadtalker]) "
            "-> { video_url: '/outputs/xxx.mp4', engine: 'liveportrait' }"
        ),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server.app_tts_video:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )