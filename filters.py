"""
filters.py - kumpulan filter "lensa" untuk RetroLens.
Setiap filter menerima gambar BGR dan mengembalikan gambar BGR (ukuran sama).
"""

import time

import cv2
import numpy as np

# ==============================================================
# 1. FILTER DASAR
# ==============================================================

_rng = np.random.default_rng()


def filter_mono(img):
    """Hitam putih dengan sedikit kontras tambahan."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.25, beta=-15)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def filter_glitch(img):
    """Efek glitch: pergeseran kanal warna + potongan baris acak."""
    h, w = img.shape[:2]
    out = img.copy()
    geser = 8
    out[:, :, 2] = np.roll(img[:, :, 2], geser, axis=1)
    out[:, :, 0] = np.roll(img[:, :, 0], -geser, axis=1)

    for _ in range(5):
        y = int(_rng.integers(0, max(1, h - 30)))
        tebal = int(_rng.integers(4, 26))
        dx = int(_rng.integers(-40, 41))
        out[y:y + tebal] = np.roll(out[y:y + tebal], dx, axis=1)

    # garis scanline tipis
    out[::3] = (out[::3] * 0.75).astype(np.uint8)
    return out


# ==============================================================
# 2. THERMAL (PETA PANAS)
# ==============================================================

def filter_thermal(img):
    """Efek kamera thermal: biru (dingin) sampai merah (panas)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


# ==============================================================
# 3. SKETCH (GAMBAR PENSIL DI KERTAS PUTIH)
# ==============================================================

# kurva kontras: abu-abu terang -> putih bersih, garis tetap gelap
_LUT_SKETSA = np.clip((np.arange(256) - 70) * 255.0 / (235 - 70), 0, 255).astype(np.uint8)


def filter_sketch(img):
    """Sketsa pensil hitam di atas kertas putih."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    blur = cv2.GaussianBlur(inv, (21, 21), 0)
    sketsa = cv2.divide(gray, 255 - blur, scale=256)
    sketsa = cv2.LUT(sketsa, _LUT_SKETSA)
    return cv2.cvtColor(sketsa, cv2.COLOR_GRAY2BGR)


# ==============================================================
# 4. NEON (GARIS TEPI BERCAHAYA DI LATAR GELAP)
# ==============================================================

def filter_neon(img):
    """Garis tepi bercahaya; warnanya berubah pelan dari hijau ke biru/ungu."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # ambang Canny menyesuaikan terang-gelapnya gambar
    v = float(np.median(gray))
    tepi = cv2.Canny(gray, int(max(0, 0.66 * v)), int(min(255, 1.33 * v)))

    garis = cv2.dilate(tepi, np.ones((2, 2), np.uint8))
    cahaya = cv2.GaussianBlur(garis, (0, 0), 5)
    kekuatan = np.clip(garis.astype(np.float32) + cahaya.astype(np.float32) * 1.8, 0, 255) / 255.0

    # warna neon (hue OpenCV 0-180) bergerak pelan antara 70 dan 150
    hue = int(110 + 40 * np.sin(time.time() * 0.9))
    warna = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)

    dasar = img.astype(np.float32) * 0.10   # sisa bayangan gambar asli
    out = dasar + kekuatan[:, :, None] * warna
    return np.clip(out, 0, 255).astype(np.uint8)


# ==============================================================
# 5. POP (PINK + ORANYE ALA POSTER)
# ==============================================================

_PINK = (170, 0, 255)      # BGR
_ORANYE = (0, 140, 255)
_UNGU = (90, 0, 150)


def filter_pop(img):
    """Tiga warna tegas: pink (terang), oranye (bayangan), ungu (paling gelap)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    out = np.empty_like(img)
    out[:] = _PINK
    out[gray < t * 0.85] = _ORANYE
    out[gray < t * 0.50] = _UNGU
    return out


# ==============================================================
# 6. PRISMA (PELANGI HOLOGRAFIK + PEMISAHAN WARNA)
# ==============================================================

def filter_prisma(img):
    """Pelangi diagonal yang bergeser + tepi warna terpisah seperti prisma."""
    h, w = img.shape[:2]

    # pisahkan kanal warna (chromatic aberration)
    geser = max(2, w // 60)
    b, g, r = cv2.split(img)
    pecah = cv2.merge([np.roll(b, -geser, axis=1), g, np.roll(r, geser, axis=1)])
    gelap = cv2.convertScaleAbs(pecah, alpha=0.75, beta=-10)

    # lapisan pelangi diagonal yang bergerak pelan
    yy, xx = np.indices((h, w), dtype=np.float32)
    hue = (xx / max(w, 1) * 150 + yy / max(h, 1) * 60 + time.time() * 40) % 180
    hsv = np.dstack([
        hue.astype(np.uint8),
        np.full((h, w), 255, np.uint8),
        np.full((h, w), 255, np.uint8),
    ])
    pelangi = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return cv2.addWeighted(gelap, 0.7, pelangi, 0.4, 0)


# ==============================================================
# 7. DAFTAR LENSA
# ==============================================================

# (nama, fungsi) - urutan ini dipakai saat ganti lensa
FILTERS = [
    ("MONO", filter_mono),
    ("THERMAL", filter_thermal),
    ("SKETCH", filter_sketch),
    ("NEON", filter_neon),
    ("POP", filter_pop),
    ("PRISMA", filter_prisma),
    ("GLITCH", filter_glitch),
]


# ==============================================================
# 8. TERAPKAN FILTER HANYA DI DALAM BINGKAI
# ==============================================================

def terapkan_di_area(frame, hull, fungsi):
    """
    Terapkan `fungsi` hanya di dalam poligon `hull`.
    Frame diubah langsung (in-place).
    """
    H, W = frame.shape[:2]
    x, y, w, h = cv2.boundingRect(hull)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, W), min(y + h, H)

    if x1 - x0 < 8 or y1 - y0 < 8:
        return

    mask = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    mask = mask[y0:y1, x0:x1]

    target = frame[y0:y1, x0:x1]
    hasil = fungsi(np.ascontiguousarray(target))
    np.copyto(target, hasil, where=(mask > 0)[:, :, None])