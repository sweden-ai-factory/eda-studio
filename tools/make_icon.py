"""Draws the EDA Studio app icon into a theme: icon.ico (exe, tray) and favicon.png (browser tab).

A rounded square in the theme's brand colour carrying the white "scatter + principal axis" glyph of the
app mark (src/theme/open/Brand.tsx). Pure numpy (4x4 supersampling for anti-aliasing); PNG and ICO are
written by hand, no Pillow needed.

    .venv\\Scripts\\python tools\\make_icon.py                         # open theme, #0f766e
    .venv\\Scripts\\python tools\\make_icon.py --theme <folder> --color "#123456"
"""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIZES = (256, 128, 64, 48, 40, 32, 24, 20, 16)
SS = 4  # supersampling factor
WHITE = np.array([255.0, 255.0, 255.0])
# glyph in 24x24 coordinates: the principal axis (from, to, width, opacity) and the points (x, y, r, opacity)
GLYPH_LINE = ((5.5, 18.0), (18.5, 6.3), 1.5, 0.6)
GLYPH_DOTS = [(8, 14.5, 1.8, 1.0), (11.7, 12.4, 1.45, 1.0), (15, 8.6, 2.0, 1.0), (10.6, 16.6, 1.1, 1.0), (16.8, 12, 1.1, 1.0)]


def _seg_dist(px, py, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy))


def render(size: int, colour: np.ndarray) -> np.ndarray:
    """RGBA uint8 image of the icon at `size` px."""
    n = size * SS
    c = (np.arange(n) + 0.5) / SS * 24 / size  # pixel centres in 24x24 glyph units
    x, y = np.meshgrid(c, c)
    # rounded square (corner radius 5 of 24)
    r, lo, hi = 5.0, 5.0, 19.0
    qx, qy = np.clip(x, lo, hi), np.clip(y, lo, hi)
    shape = (np.hypot(x - qx, y - qy) <= r).astype(float)
    (a, b, w, op) = GLYPH_LINE
    glyph = (_seg_dist(x, y, a, b) <= w / 2) * op
    for (dx, dy, rr, op) in GLYPH_DOTS:
        glyph = np.maximum(glyph, (np.hypot(x - dx, y - dy) <= rr) * op)
    col = colour * (1 - glyph[..., None]) + WHITE * glyph[..., None]
    pre = (col * shape[..., None]).reshape(size, SS, size, SS, 3).mean(axis=(1, 3))
    alpha = shape.reshape(size, SS, size, SS).mean(axis=(1, 3))
    rgb = np.where(alpha[..., None] > 1e-6, pre / np.maximum(alpha[..., None], 1e-6), 0)
    return np.round(np.dstack([np.clip(rgb, 0, 255), np.clip(alpha * 255, 0, 255)])).astype(np.uint8)


def png_bytes(img: np.ndarray) -> bytes:
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[i].tobytes() for i in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def ico_bytes(images: list[np.ndarray]) -> bytes:
    pngs = [png_bytes(im) for im in images]
    head = struct.pack("<HHH", 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries, blobs = b"", b""
    for im, data in zip(images, pngs):
        s = im.shape[0]
        entries += struct.pack("<BBBBHHII", 0 if s >= 256 else s, 0 if s >= 256 else s, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
        blobs += data
    return head + entries + blobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--theme", default="open", help="theme folder in frontend/src/theme/")
    ap.add_argument("--color", default="#0f766e", help="brand colour of the theme")
    args = ap.parse_args()
    colour = np.array([int(args.color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)
    out = ROOT / "frontend" / "src" / "theme" / args.theme / "public"
    out.mkdir(parents=True, exist_ok=True)
    images = [render(s, colour) for s in SIZES]
    (out / "icon.ico").write_bytes(ico_bytes(images))
    (out / "favicon.png").write_bytes(png_bytes(render(64, colour)))
    print(f"wrote {out / 'icon.ico'} ({', '.join(map(str, SIZES))} px) and favicon.png")


if __name__ == "__main__":
    main()
