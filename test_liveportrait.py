#!/usr/bin/env python3
# test_liveportrait.py
import subprocess
import sys
from pathlib import Path

# Set paths based on your screenshot
BASE_PATH = Path("/Users/p.dubey/Documents/My-Work/ai-avatar")
LIVEPORTRAIT_PATH = BASE_PATH / "LivePortrait"
INFERENCE_SCRIPT = LIVEPORTRAIT_PATH / "inference.py"
DRIVING_VIDEO = LIVEPORTRAIT_PATH / "assets" / "examples" / "driving" / "d0.mp4"
DEFAULT_AVATAR = LIVEPORTRAIT_PATH / "assets" / "examples" / "source" / "s9.jpg"

print("Testing LivePortrait installation...")
print(f"LivePortrait path: {LIVEPORTRAIT_PATH}")
print(f"Inference script exists: {INFERENCE_SCRIPT.exists()}")
print(f"Driving video exists: {DRIVING_VIDEO.exists()}")
print(f"Default avatar exists: {DEFAULT_AVATAR.exists()}")

# Test 1: Check if inference.py runs
print("\nTest 1: Running inference.py --help")
try:
    result = subprocess.run(
        [sys.executable, str(INFERENCE_SCRIPT), "--help"],
        cwd=str(LIVEPORTRAIT_PATH),
        capture_output=True,
        text=True,
        timeout=30
    )
    print(f"Exit code: {result.returncode}")
    print(f"Output (first 500 chars):\n{result.stdout[:500]}")
    if result.stderr:
        print(f"Error: {result.stderr[:500]}")
except Exception as e:
    print(f"Error running test: {e}")

# Test 2: Try a simple inference
print("\nTest 2: Trying to run actual inference...")
try:
    cmd = [
        sys.executable,
        str(INFERENCE_SCRIPT),
        "-s", str(DEFAULT_AVATAR),
        "-d", str(DRIVING_VIDEO),
        "--output", str(LIVEPORTRAIT_PATH / "test_output.mp4")
    ]
    print(f"Command: {' '.join(cmd)}")
    
    result = subprocess.run(
        cmd,
        cwd=str(LIVEPORTRAIT_PATH),
        capture_output=True,
        text=True,
        timeout=120
    )
    print(f"Exit code: {result.returncode}")
    if result.stdout:
        print(f"Output: {result.stdout[:1000]}")
    if result.stderr:
        print(f"Error: {result.stderr[:1000]}")
        
except Exception as e:
    print(f"Error running inference: {e}")