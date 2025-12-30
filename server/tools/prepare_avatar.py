#!/usr/bin/env python3
import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]  # ai-avatar/
SRC = BASE_DIR / "new_avatar.jpeg"  # put your avatar here
OUT = BASE_DIR / "LivePortrait" / "assets" / "examples" / "source" / "uae_avatar.png"

OUT.parent.mkdir(parents=True, exist_ok=True)

img = cv2.imread(str(SRC))
if img is None:
    raise RuntimeError(f"Cannot read {SRC}")

h, w = img.shape[:2]

# Focus on upper-middle where the face is
cx = w // 2
cy = int(h * 0.4)

# Big box around that area (strong zoom into face/upper body)
box_w = int(min(w, h) * 0.6)
box_h = int(min(w, h) * 0.8)

half_w = box_w // 2
half_h = box_h // 2

x1 = max(0, cx - half_w)
y1 = max(0, cy - half_h)
x2 = min(w, cx + half_w)
y2 = min(h, cy + half_h)

crop = img[y1:y2, x1:x2]

# Pad to square
ch, cw = crop.shape[:2]
size = max(ch, cw)
pad_top = (size - ch) // 2
pad_bottom = size - ch - pad_top
pad_left = (size - cw) // 2
pad_right = size - cw - pad_left

crop_square = cv2.copyMakeBorder(
    crop,
    pad_top, pad_bottom, pad_left, pad_right,
    borderType=cv2.BORDER_CONSTANT,
    value=[255, 255, 255],  # white padding
)

# Final 512x512
crop_square = cv2.resize(crop_square, (512, 512), interpolation=cv2.INTER_AREA)

cv2.imwrite(str(OUT), crop_square)
print("Saved cropped avatar to:", OUT)
