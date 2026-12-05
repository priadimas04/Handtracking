"""
hud.py - semua gambar overlay bergaya kamera retro:
REC, timestamp, status bawah, bingkai, cincin hold, dan bantuan.
"""

from datetime import datetime

import cv2
import numpy as np

# ==============================================================
# 1. KONSTANTA WARNA (BGR) DAN FONT
# ==============================================================

FONT = cv2.FONT_HERSHEY_SIMPLEX
PUTIH = (255, 255, 255)
HITAM = (0, 0, 0)
MERAH = (60, 60, 255)
CYAN = (255, 230, 0)
KUNING = (0, 200, 255)


# ==============================================================
# 2. TEKS DENGAN OUTLINE
# ==============================================================

def teks(img, isi, pos, skala=0.55, warna=PUTIH, tebal=1, rata="kiri"):
    (lebar, _), _ = cv2.getTextSize(isi, FONT, skala, tebal)
    x, y = pos
    if rata == "kanan":
        x -= lebar
    elif rata == "tengah":
        x -= lebar // 2

    cv2.putText(img, isi, (x, y), FONT, skala, HITAM, tebal + 2, cv2.LINE_AA)
    cv2.putText(img, isi, (x, y), FONT, skala, warna, tebal, cv2.LINE_AA)


# ==============================================================
# 3. VIGNETTE
# ==============================================================

def buat_vignette(h, w, kekuatan=0.55):
    kx = cv2.getGaussianKernel(w, w * 0.55)
    ky = cv2.getGaussianKernel(h, h * 0.55)
    m = ky @ kx.T
    m = m / m.max()
    m = (1 - kekuatan) + kekuatan * m
    return m.astype(np.float32)[:, :, None]


# ==============================================================
# 4. HUD UTAMA
# ==============================================================

def gambar_hud(img, mode, lensa, fps, jumlah_foto, orientasi, waktu):
    h, w = img.shape[:2]

    # indikator REC berkedip
    if int(waktu * 2) % 2 == 0:
        cv2.circle(img, (28, 28), 7, MERAH, -1, cv2.LINE_AA)
    teks(img, "REC", (44, 34), 0.65, PUTIH, 2)

    # timestamp kanan atas
    cap = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    teks(img, cap, (w - 20, 34), 0.6, PUTIH, 2, "kanan")

    # status kiri bawah
    status = f"{mode} | {lensa} | FPS {int(fps)} | FOTO {jumlah_foto}"
    teks(img, status, (20, h - 20), 0.55, PUTIH, 2)

    # orientasi kanan bawah
    roll, pitch, yaw = orientasi
    info = f"ROLL {int(roll):+d}  PITCH {int(pitch):+d}  YAW {int(yaw):+d}"
    teks(img, info, (w - 20, h - 20), 0.55, KUNING, 2, "kanan")


# ==============================================================
# 5. BINGKAI DARI DUA TANGAN
# ==============================================================

def gambar_bingkai(img, hull, titik_sudut, label):
    pts = hull.reshape(-1, 2)
    cv2.polylines(img, [hull], True, KUNING, 2, cv2.LINE_AA)

    for p in titik_sudut:
        cv2.circle(img, p, 8, CYAN, 2, cv2.LINE_AA)
        cv2.circle(img, p, 3, PUTIH, -1, cv2.LINE_AA)

    atas = pts[pts[:, 1].argmin()]
    teks(img, label, (int(atas[0]), int(atas[1]) - 12), 0.5, KUNING, 1, "tengah")


# ==============================================================
# 6. CINCIN PROGRES (TAHAN GESTUR)
# ==============================================================

def gambar_cincin(img, pusat, progres, label):
    cv2.circle(img, pusat, 16, (110, 110, 110), 2, cv2.LINE_AA)
    if progres > 0:
        akhir = 360.0 * min(progres, 1.0)
        cv2.ellipse(img, pusat, (16, 16), -90, 0, akhir, CYAN, 3, cv2.LINE_AA)
    teks(img, label, (pusat[0], pusat[1] - 28), 0.5, PUTIH, 1, "tengah")


# ==============================================================
# 7. TEKS BANTUAN
# ==============================================================

BANTUAN = [
    "BANTUAN (tekan H untuk tutup)",
    "2 tangan  : bentuk bingkai dengan ibu jari + telunjuk",
    "Tunjuk    : tahan = MODE GAMBAR",
    "Damai (V) : tahan = ganti lensa / warna",
    "Kepal     : tahan = ambil foto / hapus gambar",
    "Telapak   : tahan = kembali MODE LENSA",
    "Bingkai baru = lensa otomatis berganti | 1-7 pilih lensa | O otomatis on/off",
    "Key: S foto | L lensa | G mode | W warna | C hapus | N kamera | D rangka | Q keluar",
]


def gambar_bantuan(img):
    y = 70
    for i, baris in enumerate(BANTUAN):
        teks(img, baris, (20, y), 0.5, CYAN if i == 0 else PUTIH, 1)
        y += 24
