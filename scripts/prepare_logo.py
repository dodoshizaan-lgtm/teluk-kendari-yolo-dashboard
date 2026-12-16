"""Bersihkan latar checkerboard dari Logo Kota Kendari menjadi PNG transparan rapi."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_LOGO = Path(
    r"C:/Users/ramad/.gemini/antigravity/brain/dad8e0d5-370a-43e7-93ee-f57906d5ac25/.user_uploaded/media_1797434700862_d65ae4cf.png"
)
OUT_LOGO = ROOT_DIR / "assets" / "branding" / "logo_kota_kendari.png"


def clean_logo() -> Path:
    im = Image.open(SRC_LOGO).convert("RGBA")
    arr = np.array(im)
    h, w = arr.shape[:2]

    rgb = arr[:, :, :3].astype(np.int16)
    min_c = rgb.min(axis=2)
    max_c = rgb.max(axis=2)
    is_neutral_light = (min_c > 155) & ((max_c - min_c) < 28)

    # Edge-seeded BFS flood-fill agar bagian putih di dalam perisai tetap utuh
    visited = np.zeros((h, w), dtype=bool)
    bg_mask = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    for x in range(w):
        for y in (0, h - 1):
            if is_neutral_light[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_neutral_light[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))

    while q:
        cy, cx = q.popleft()
        bg_mask[cy, cx] = True
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_neutral_light[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    arr[bg_mask, 3] = 0

    # Defringe 1 piksel ringan untuk halo terang tepat di tepi batas luar
    alpha = arr[:, :, 3]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if alpha[y, x] > 0:
                has_trans_neighbor = (
                    alpha[y - 1, x] == 0
                    or alpha[y + 1, x] == 0
                    or alpha[y, x - 1] == 0
                    or alpha[y, x + 1] == 0
                )
                if has_trans_neighbor:
                    r, g, b = int(arr[y, x, 0]), int(arr[y, x, 1]), int(arr[y, x, 2])
                    if min(r, g, b) > 175 and (max(r, g, b) - min(r, g, b)) < 25:
                        arr[y, x, 3] = 0

    # Tight crop dengan margin 4 px
    ys, xs = np.where(arr[:, :, 3] > 0)
    pad = 4
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)

    cropped = Image.fromarray(arr[y0:y1, x0:x1], mode="RGBA")
    OUT_LOGO.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(OUT_LOGO)
    return OUT_LOGO


if __name__ == "__main__":
    out = clean_logo()
    with Image.open(out) as res:
        print(f"Saved clean transparent logo: {out} | size={res.size} mode={res.mode}")
