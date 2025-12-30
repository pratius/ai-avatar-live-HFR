import os
import uuid
import shutil
import subprocess
from pathlib import Path
from typing import Literal
import sys  # 👈 add this

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ============================================================================
# PATHS – adapted to your AI-AVATAR structure
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MUSE_TALK_DIR = PROJECT_ROOT / "MuseTalk"

# 🔴 IMPORTANT: set this to the actual piper binary
#  - If you installed piper via `pip install piper-tts` and it is on PATH, "piper" is fine.
#  - Otherwise set full path, e.g. "/Users/admin/.local/bin/piper"
PIPER_BIN = "piper"

PIPER_MODELS_DIR = PROJECT_ROOT / "piper_models"

# 🔴 IMPORTANT: replace these with the real ONNX filenames you downloaded
#   e.g. "en_US-lessac-medium.onnx", "ar_JO-kareem-medium.onnx"
PIPER_MODELS_DIR = PROJECT_ROOT / "piper_models"
PIPER_MODEL_EN = PIPER_MODELS_DIR / "en_US-lessac-medium.onnx"
PIPER_MODEL_AR = PIPER_MODELS_DIR / "ar_JO-kareem-medium.onnx"

AVATAR_DIR = PROJECT_ROOT / "avatars"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TMP_DIR = PROJECT_ROOT / "tmp"

AVATAR_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
TMP_DIR.mkdir(exist_ok=True)

# simple demo registry – you can replace with DB logic
# make sure avatars/default.mp4 exists
AVATAR_REGISTRY = {
    "default": AVATAR_DIR / "default.mp4",
    "user1": AVATAR_DIR / "user1.mp4",
    "user2": AVATAR_DIR / "user2.mp4",
}

print("=== MuseTalk CONFIG ===")
print("PROJECT_ROOT:", PROJECT_ROOT)
print("MUSE_TALK_DIR:", MUSE_TALK_DIR)
print("PIPER_BIN:", PIPER_BIN)
print("PIPER_MODEL_EN:", PIPER_MODEL_EN)
print("PIPER_MODEL_AR:", PIPER_MODEL_AR)
print("AVATAR_DIR:", AVATAR_DIR)
print("AVATAR_REGISTRY:", AVATAR_REGISTRY)
print("=======================")

# ============================================================================
# MODELS
# ============================================================================

class GenerateAvatarRequest(BaseModel):
    text: str
    language: Literal["en", "ar"] = "en"
    avatar_id: str


class GenerateAvatarResponse(BaseModel):
    request_id: str
    video_url: str


router = APIRouter(prefix="/musetalk", tags=["MuseTalk"])


# ============================================================================
# HELPERS
# ============================================================================

def _ensure_avatar(avatar_id: str) -> Path:
    """
    Try requested avatar first; if missing, fall back to 'default'.
    """
    path = AVATAR_REGISTRY.get(avatar_id)
    if path and path.exists():
        return path

    default_path = AVATAR_REGISTRY.get("default")
    if default_path and default_path.exists():
        print(f"[MuseTalk] Avatar '{avatar_id}' not found, using default avatar.")
        return default_path

    raise HTTPException(
        status_code=404,
        detail=f"Avatar video not found for id={avatar_id} and no default avatar is configured",
    )


def _run_piper(text: str, language: str, out_wav: Path) -> None:
    if language == "en":
        model_path = PIPER_MODEL_EN
    else:
        model_path = PIPER_MODEL_AR

    if not model_path.exists():
        msg = f"Piper model not found for language={language}: {model_path}"
        print("[PIPER ERROR]", msg)
        raise HTTPException(status_code=500, detail=msg)

    cmd = [
        str(PIPER_BIN),
        "--model",
        str(model_path),
        "--text",
        text,
        "--output_file",
        str(out_wav),
    ]

    print("[PIPER] Running:", " ".join(cmd))
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        msg = f"Piper binary not found. Check PIPER_BIN path: {PIPER_BIN}"
        print("[PIPER ERROR]", msg)
        raise HTTPException(status_code=500, detail=msg)

    if result.returncode != 0:
        msg = f"Piper failed (code {result.returncode}). STDERR:\n{result.stderr}"
        print("[PIPER ERROR]", msg)
        raise HTTPException(status_code=500, detail=msg)

    print("[PIPER] OK, wrote wav to", out_wav)


def _run_musetalk(input_video: Path, input_audio: Path, out_video: Path) -> None:
    """
    Wrap MuseTalk CLI.

    Adjust this to match how you actually run MuseTalk.
    """
    if not MUSE_TALK_DIR.exists():
        msg = f"MuseTalk repo not found at {MUSE_TALK_DIR}"
        print("[MUSE ERROR]", msg)
        raise HTTPException(status_code=500, detail=msg)

    env = os.environ.copy()
    env["MUSE_IN_VIDEO"] = str(input_video)
    env["MUSE_IN_AUDIO"] = str(input_audio)
    env["MUSE_OUT_VIDEO"] = str(out_video)

    cmd = [
        sys.executable,        # 👈 use the venv python, not bare "python3"
        "-m",
        "scripts.inference",
        "--inference_config",
        "configs/inference/test.yaml",
        "--result_dir",
        "results/api_run",
        "--version",
        "v1.5",
    ]

    print("[MUSE] CWD:", MUSE_TALK_DIR)
    print("[MUSE] Running:", " ".join(cmd))
    result = subprocess.run(
        cmd,
        cwd=str(MUSE_TALK_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )

    print("[MUSE] STDOUT:\n", result.stdout)
    print("[MUSE] STDERR:\n", result.stderr)

    if result.returncode != 0:
        msg = (
            f"MuseTalk failed (code {result.returncode}).\n"
            f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
        )
        print("[MUSE ERROR]", msg)
        raise HTTPException(status_code=500, detail=msg)

    print("[MUSE] OK, expected video at", out_video)


# ============================================================================
# ROUTES
# ============================================================================

@router.post("/generate", response_model=GenerateAvatarResponse)
def generate_musetalk_avatar(req: GenerateAvatarRequest):
    print(f"[API] /musetalk/generate textLen={len(req.text)} lang={req.language} avatar={req.avatar_id}")
    avatar_src = _ensure_avatar(req.avatar_id)

    request_id = str(uuid.uuid4())
    work_dir = TMP_DIR / request_id
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        local_avatar = work_dir / "avatar.mp4"
        shutil.copy(avatar_src, local_avatar)
        print("[API] Using avatar:", local_avatar)

        audio_path = work_dir / "tts.wav"
        _run_piper(req.text, req.language, audio_path)

        out_video = OUTPUT_DIR / f"{request_id}.mp4"
        _run_musetalk(local_avatar, audio_path, out_video)

        video_url = f"/musetalk/videos/{out_video.name}"
        print("[API] Done, video_url:", video_url)
        return GenerateAvatarResponse(request_id=request_id, video_url=video_url)

    finally:
        # keep tmp for now for debugging
        # shutil.rmtree(work_dir, ignore_errors=True)
        pass


@router.get("/videos/{filename}")
def get_musetalk_video(filename: str):
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(str(path), media_type="video/mp4")
