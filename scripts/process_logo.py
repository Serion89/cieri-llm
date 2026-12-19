import os
import shutil
import numpy as np
from PIL import Image
import cv2

SRC = r"C:\Users\sahil\.gemini\antigravity-ide\brain\62b92f59-4af2-4463-a0c8-b84b4b4fbb58\.user_uploaded\media_1791117320527.png"
ASSETS_DIR = r"C:\Cieri-llm-main\frontend\assets"
FRONTEND_DIR = r"C:\Cieri-llm-main\frontend"
os.makedirs(ASSETS_DIR, exist_ok=True)

# 1. Copy source
shutil.copy2(SRC, os.path.join(ASSETS_DIR, "cieri-logo-original.png"))

# 2. Transparent PNGs
im_src = Image.open(SRC).convert("L")
arr = np.array(im_src, dtype=np.float32)

alpha = np.clip(255.0 - arr, 0, 255).astype(np.uint8)

black_rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
black_rgba[..., 3] = alpha
img_black = Image.fromarray(black_rgba)
img_black.save(os.path.join(ASSETS_DIR, "cieri-logo-black.png"))
img_black.save(os.path.join(ASSETS_DIR, "cieri-logo-transparent.png"))

white_rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
white_rgba[..., 0:3] = 255
white_rgba[..., 3] = alpha
img_white = Image.fromarray(white_rgba)
img_white.save(os.path.join(ASSETS_DIR, "cieri-logo-white.png"))

# 3. Square centered icons
y_idx, x_idx = np.where(alpha > 15)
min_x, max_x = int(x_idx.min()), int(x_idx.max())
min_y, max_y = int(y_idx.min()), int(y_idx.max())
cx = (min_x + max_x) // 2
cy = (min_y + max_y) // 2
bbox_w = max_x - min_x
bbox_h = max_y - min_y
dim = max(bbox_w, bbox_h)
size = int(dim * 1.15) # 15% breathing room

x0 = max(0, cx - size // 2)
y0 = max(0, cy - size // 2)
x1 = min(arr.shape[1], x0 + size)
y1 = min(arr.shape[0], y0 + size)

crop_white = img_white.crop((x0, y0, x1, y1))
crop_black = img_black.crop((x0, y0, x1, y1))

for sz in [16, 32, 48, 64, 128, 192, 256, 512]:
    crop_white.resize((sz, sz), Image.Resampling.LANCZOS).save(os.path.join(ASSETS_DIR, f"cieri-icon-{sz}.png"))
    crop_black.resize((sz, sz), Image.Resampling.LANCZOS).save(os.path.join(ASSETS_DIR, f"cieri-icon-black-{sz}.png"))

fav_sizes = [(16, 16), (32, 32), (48, 48), (64, 64)]
crop_white.save(os.path.join(ASSETS_DIR, "favicon.ico"), format="ICO", sizes=fav_sizes)
crop_white.save(os.path.join(FRONTEND_DIR, "favicon.ico"), format="ICO", sizes=fav_sizes)
crop_white.resize((32, 32), Image.Resampling.LANCZOS).save(os.path.join(ASSETS_DIR, "favicon.png"))
crop_white.resize((32, 32), Image.Resampling.LANCZOS).save(os.path.join(FRONTEND_DIR, "favicon.png"))

# 4. Vector SVG Generation
# 2x supersampling for high fidelity contour extraction
W, H = im_src.size
up = im_src.resize((W * 2, H * 2), Image.Resampling.LANCZOS)
up_arr = np.array(up)
_, bin_img = cv2.threshold(up_arr, 128, 255, cv2.THRESH_BINARY_INV)
contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)

# Sort contours by area descending
valid_contours = [c for c in contours if cv2.contourArea(c) > 400]
valid_contours.sort(key=lambda c: cv2.contourArea(c), reverse=True)

# Generate smoothed SVG paths
# We generate two versions:
# A. Original coordinates (viewBox 0 0 638 623)
# B. Centered 512x512 square coordinates (viewBox 0 0 512 512)
def generate_svg_d(scale_fn):
    paths = []
    for c in valid_contours:
        approx = cv2.approxPolyDP(c, epsilon=1.0, closed=True)
        pts = [scale_fn(p[0][0] / 2.0, p[0][1] / 2.0) for p in approx]
        N = len(pts)
        if N < 3:
            continue
        d_parts = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
        for i in range(N):
            p0 = np.array(pts[(i - 1) % N])
            p1 = np.array(pts[i])
            p2 = np.array(pts[(i + 1) % N])
            p3 = np.array(pts[(i + 2) % N])
            c1 = p1 + (p2 - p0) / 6.0
            c2 = p2 - (p3 - p1) / 6.0
            d_parts.append(f"C {c1[0]:.1f} {c1[1]:.1f}, {c2[0]:.1f} {c2[1]:.1f}, {p2[0]:.1f} {p2[1]:.1f}")
        d_parts.append("Z")
        paths.append(" ".join(d_parts))
    return " ".join(paths)

# Original aspect ratio
path_orig = generate_svg_d(lambda x, y: (x, y))
svg_orig = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" fill="currentColor">
  <path fill-rule="evenodd" d="{path_orig}" />
</svg>'''

with open(os.path.join(ASSETS_DIR, "cieri-logo.svg"), "w", encoding="utf-8") as f:
    f.write(svg_orig)

# Centered 512x512 icon
# Target bounding box on 512x512 canvas: inner width/height ~420, centered at (256, 256)
target_dim = 420.0
s = target_dim / dim
target_cx = 256.0
target_cy = 256.0

def square_transform(x, y):
    nx = target_cx + (x - cx) * s
    ny = target_cy + (y - cy) * s
    return (nx, ny)

path_square = generate_svg_d(square_transform)
svg_square = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" fill="currentColor">
  <path fill-rule="evenodd" d="{path_square}" />
</svg>'''

with open(os.path.join(ASSETS_DIR, "cieri-icon.svg"), "w", encoding="utf-8") as f:
    f.write(svg_square)
with open(os.path.join(ASSETS_DIR, "favicon.svg"), "w", encoding="utf-8") as f:
    f.write(svg_square)
with open(os.path.join(FRONTEND_DIR, "favicon.svg"), "w", encoding="utf-8") as f:
    f.write(svg_square)

print("All logo, icon, SVG, and favicon assets generated successfully.")
