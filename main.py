"""
main.py - RetroLens: kamera retro dengan hand tracking (MediaPipe + OpenCV).

Jalankan:
    python main.py
    python main.py --kamera 1 --tahan 0.8
    python main.py --urut          (ganti lensa berurutan, bukan acak)

Setiap kali bingkai dua tangan terbentuk lagi, lensa otomatis berganti.
Tombol O = matikan/nyalakan ganti otomatis. Tombol N = ganti kamera.
"""

# ==============================================================
# 1. IMPOR
# ==============================================================

import os

# redam log bawaan MediaPipe (harus sebelum cv2 / mediapipe diimpor)
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import random
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from filters import FILTERS, terapkan_di_area
from gestures import Dwell, estimasi_orientasi, kenali_gestur
from hud import (
    CYAN, PUTIH,
    buat_vignette, gambar_bantuan, gambar_bingkai, gambar_cincin, gambar_hud, teks,
)

# ==============================================================
# 2. KONFIGURASI
# ==============================================================

NAMA_JENDELA = "RETROLENS"
LEBAR_MAKS = 960            # frame diperkecil agar filter tetap ringan
LUAS_MIN_BINGKAI = 2500     # piksel persegi, di bawah ini bingkai diabaikan
DURASI_FLASH = 0.18         # detik
JUMLAH_KAMERA_MAKS = 5      # nomor kamera yang dicoba: 0 sampai 4
GAGAL_BACA_MAKS = 30        # berhenti bila sekian frame berturut-turut gagal
JEDA_BINGKAI = 0.4          # detik bingkai hilang sebelum dianggap "baru" lagi

# model hand tracking (diunduh otomatis saat pertama kali dijalankan)
URL_MODEL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
FILE_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# pasangan titik untuk menggambar rangka tangan (mode debug, tombol D)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# warna kuas (BGR)
WARNA_KUAS = [
    (255, 230, 0),     # cyan
    (0, 200, 255),     # kuning
    (180, 60, 255),    # pink
    (110, 255, 120),   # hijau
    (255, 255, 255),   # putih
]

# aksi yang bisa dipicu gestur, per mode
AKSI = {
    "LENSA": {
        "TUNJUK": "MODE GAMBAR",
        "DAMAI": "GANTI LENSA",
        "KEPAL": "AMBIL FOTO",
    },
    "GAMBAR": {
        "TELAPAK": "MODE LENSA",
        "DAMAI": "GANTI WARNA",
        "KEPAL": "HAPUS GAMBAR",
    },
}


# ==============================================================
# 3. MODEL HAND TRACKING
# ==============================================================

def siapkan_model():
    """Pastikan file model ada; unduh sekali bila belum ada."""
    if os.path.exists(FILE_MODEL):
        return FILE_MODEL

    print("Mengunduh model hand tracking (sekali saja, sekitar 8 MB)...")
    sementara = FILE_MODEL + ".tmp"
    try:
        urllib.request.urlretrieve(URL_MODEL, sementara)
        os.replace(sementara, FILE_MODEL)
    except Exception as e:
        raise SystemExit(
            f"Gagal mengunduh model: {e}\n"
            f"Unduh manual dari:\n{URL_MODEL}\n"
            f"lalu simpan sebagai:\n{FILE_MODEL}"
        )
    return FILE_MODEL


# ==============================================================
# 4. KAMERA
# ==============================================================

def buka_kamera(indeks):
    """Buka kamera; kembalikan None bila gagal atau tidak ada gambar."""
    if os.name == "nt":
        cap = cv2.VideoCapture(indeks, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(indeks)

    if not cap.isOpened():
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # webcam USB sering butuh beberapa frame untuk "pemanasan"
    for _ in range(8):
        ok, _frame = cap.read()
        if ok:
            return cap
        time.sleep(0.05)

    cap.release()
    return None


def kamera_berikutnya(indeks_sekarang):
    """
    Cari kamera aktif berikutnya secara berputar.
    Mengembalikan (cap, indeks), atau (None, None) bila tidak ada.
    """
    for langkah in range(1, JUMLAH_KAMERA_MAKS):
        kandidat = (indeks_sekarang + langkah) % JUMLAH_KAMERA_MAKS
        cap = buka_kamera(kandidat)
        if cap is not None:
            return cap, kandidat
    return None, None


# ==============================================================
# 5. KEADAAN APLIKASI
# ==============================================================

class Keadaan:
    def __init__(self, acak=True):
        self.mode = "LENSA"
        self.idx_lensa = 0
        self.idx_warna = 0
        self.foto = 0
        self.foto_diminta = False
        self.hapus_gambar = False
        self.titik_gambar = None
        self.flash_sampai = 0.0
        self.pesan = ""
        self.pesan_sampai = 0.0
        self.bantuan = True
        self.rangka = False
        self.otomatis = True      # ganti lensa tiap bingkai baru
        self.acak = acak          # True = acak, False = berurutan


class PemicuBingkai:
    """
    Mendeteksi saat bingkai BARU terbentuk, bukan sekadar masih terlihat.
    Bingkai dianggap hilang bila tidak terlihat lebih dari `jeda` detik,
    sehingga kedipan deteksi singkat tidak memicu pergantian lensa.
    """

    def __init__(self, jeda=0.4):
        self.jeda = jeda
        self.ada = False
        self.terakhir = 0.0

    def update(self, terlihat, sekarang):
        """Panggil sekali per frame. True hanya tepat saat bingkai baru terbentuk."""
        baru = False
        if terlihat:
            baru = not self.ada
            self.ada = True
            self.terakhir = sekarang
        elif self.ada and sekarang - self.terakhir > self.jeda:
            self.ada = False
        return baru


def lensa_baru(k):
    """Pilih lensa berikutnya (acak tanpa mengulang yang sama, atau berurutan)."""
    jumlah = len(FILTERS)
    if jumlah < 2:
        return
    if k.acak:
        pilihan = [i for i in range(jumlah) if i != k.idx_lensa]
        k.idx_lensa = random.choice(pilihan)
    else:
        k.idx_lensa = (k.idx_lensa + 1) % jumlah


def jalankan_aksi(k, aksi):
    """Satu pintu untuk aksi dari gestur maupun keyboard."""
    if aksi == "MODE GAMBAR":
        k.mode = "GAMBAR"
    elif aksi == "MODE LENSA":
        k.mode = "LENSA"
        k.titik_gambar = None
    elif aksi == "GANTI LENSA":
        k.idx_lensa = (k.idx_lensa + 1) % len(FILTERS)
    elif aksi == "GANTI WARNA":
        k.idx_warna = (k.idx_warna + 1) % len(WARNA_KUAS)
    elif aksi == "AMBIL FOTO":
        k.foto_diminta = True
    elif aksi == "HAPUS GAMBAR":
        k.hapus_gambar = True


# ==============================================================
# 6. ARGUMEN COMMAND LINE
# ==============================================================

def baca_argumen():
    p = argparse.ArgumentParser(description="RetroLens - hand tracking kamera retro")
    p.add_argument("--kamera", type=int, default=0, help="indeks kamera (default 0)")
    p.add_argument("--tahan", type=float, default=1.0, help="lama tahan gestur dalam detik")
    p.add_argument("--folder", default="foto", help="folder penyimpanan foto")
    p.add_argument("--urut", action="store_true",
                   help="ganti lensa otomatis secara berurutan (default: acak)")
    return p.parse_args()


# ==============================================================
# 7. PROGRAM UTAMA
# ==============================================================

def main():
    args = baca_argumen()

    # model diunduh lebih dulu agar kamera tidak menganggur
    jalur_model = siapkan_model()

    # ----------------------------------------------------
    # 7.1 Buka kamera (cari otomatis bila gagal)
    # ----------------------------------------------------
    indeks_kamera = args.kamera
    cap = buka_kamera(indeks_kamera)
    if cap is None:
        print(f"Kamera {indeks_kamera} tidak bisa dibuka, mencari kamera lain...")
        cap, indeks_kamera = kamera_berikutnya(indeks_kamera)
    if cap is None:
        print("Tidak ada kamera yang bisa dibuka. Cek koneksi webcam dan izin kamera.")
        return

    os.makedirs(args.folder, exist_ok=True)

    # ----------------------------------------------------
    # 7.2 Siapkan detektor tangan
    # ----------------------------------------------------
    opsi = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=jalur_model),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    detektor = vision.HandLandmarker.create_from_options(opsi)
    ts_terakhir = 0

    k = Keadaan(acak=not args.urut)
    dwell = Dwell(args.tahan)
    pemicu = PemicuBingkai(JEDA_BINGKAI)
    lapisan = None
    vignette = None
    orientasi = np.zeros(3)
    fps = 0.0
    gagal_baca = 0
    waktu_mulai = time.time()
    waktu_sebelum = waktu_mulai

    k.pesan = f"KAMERA {indeks_kamera}  (tekan N untuk ganti)"
    k.pesan_sampai = waktu_mulai + 3.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                gagal_baca += 1
                if gagal_baca > GAGAL_BACA_MAKS:
                    print("Kamera berhenti mengirim gambar.")
                    break
                if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                    break
                continue
            gagal_baca = 0

            # ------------------------------------------------
            # 7.3 Siapkan frame (mirror + perkecil)
            # ------------------------------------------------
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if w > LEBAR_MAKS:
                frame = cv2.resize(frame, (LEBAR_MAKS, int(h * LEBAR_MAKS / w)))
                h, w = frame.shape[:2]

            if lapisan is None or lapisan.shape != frame.shape:
                lapisan = np.zeros_like(frame)
                vignette = buat_vignette(h, w)

            sekarang = time.time()
            dt = sekarang - waktu_sebelum
            waktu_sebelum = sekarang
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            # ------------------------------------------------
            # 7.4 Deteksi tangan
            # ------------------------------------------------
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gambar_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(int(time.monotonic() * 1000), ts_terakhir + 1)
            ts_terakhir = ts
            hasil = detektor.detect_for_video(gambar_mp, ts)
            tangan = hasil.hand_landmarks or []

            def px(titik):
                return int(titik.x * w), int(titik.y * h)

            nama_lensa, fungsi_lensa = FILTERS[k.idx_lensa]
            info_bingkai = None
            info_cincin = None

            # ------------------------------------------------
            # 7.5 Mode LENSA dengan dua tangan (bingkai)
            # ------------------------------------------------
            if k.mode == "LENSA" and len(tangan) == 2:
                titik = []
                for t in tangan:
                    titik.append(px(t[4]))   # ujung ibu jari
                    titik.append(px(t[8]))   # ujung telunjuk

                hull = cv2.convexHull(np.array(titik, dtype=np.int32))
                valid = cv2.contourArea(hull) > LUAS_MIN_BINGKAI

                # bingkai baru terbentuk -> ganti lensa otomatis
                if pemicu.update(valid, sekarang) and k.otomatis:
                    lensa_baru(k)
                    nama_lensa, fungsi_lensa = FILTERS[k.idx_lensa]
                    k.pesan = f"LENSA: {nama_lensa}"
                    k.pesan_sampai = sekarang + 1.2

                if valid:
                    terapkan_di_area(frame, hull, fungsi_lensa)
                    (_, (bw, bh), _) = cv2.minAreaRect(hull)
                    info_bingkai = (hull, titik, f"{nama_lensa} {int(bw)}x{int(bh)}")
                dwell.update(None, sekarang)

            # ------------------------------------------------
            # 7.6 Satu tangan (gestur, menggambar)
            # ------------------------------------------------
            elif len(tangan) >= 1:
                pemicu.update(False, sekarang)
                lm = tangan[0]
                gestur = kenali_gestur(lm)

                # menggambar
                if k.mode == "GAMBAR" and gestur == "TUNJUK":
                    ujung = px(lm[8])
                    if k.titik_gambar is None:
                        halus = ujung
                    else:
                        halus = (
                            int(0.6 * k.titik_gambar[0] + 0.4 * ujung[0]),
                            int(0.6 * k.titik_gambar[1] + 0.4 * ujung[1]),
                        )
                        cv2.line(lapisan, k.titik_gambar, halus,
                                 WARNA_KUAS[k.idx_warna], 6, cv2.LINE_AA)
                    k.titik_gambar = halus
                else:
                    k.titik_gambar = None

                # tahan gestur -> aksi
                gestur_aktif = gestur if gestur in AKSI[k.mode] else None
                progres, selesai = dwell.update(gestur_aktif, sekarang)

                if gestur_aktif:
                    if gestur_aktif in ("TUNJUK", "DAMAI"):
                        jangkar = px(lm[8])
                    else:
                        jangkar = px(lm[9])
                    info_cincin = (jangkar, progres, AKSI[k.mode][gestur_aktif])

                if selesai:
                    jalankan_aksi(k, AKSI[k.mode][gestur_aktif])

                # orientasi untuk HUD (dihaluskan)
                orientasi = 0.8 * orientasi + 0.2 * np.array(estimasi_orientasi(lm))

            else:
                pemicu.update(False, sekarang)
                k.titik_gambar = None
                dwell.update(None, sekarang)
                orientasi *= 0.9

            # ------------------------------------------------
            # 7.7 Gabungkan lapisan gambar
            # ------------------------------------------------
            if k.hapus_gambar:
                lapisan[:] = 0
                k.hapus_gambar = False

            ada_gambar = lapisan.any(axis=2)
            frame[ada_gambar] = lapisan[ada_gambar]

            # efek vignette
            frame = (frame * vignette).astype(np.uint8)

            # ------------------------------------------------
            # 7.8 Overlay: rangka, bingkai, kursor, cincin, HUD
            # ------------------------------------------------
            if k.rangka:
                for t in tangan:
                    for a, b in HAND_CONNECTIONS:
                        cv2.line(frame, px(t[a]), px(t[b]), CYAN, 1, cv2.LINE_AA)
                    for titik_lm in t:
                        cv2.circle(frame, px(titik_lm), 3, PUTIH, -1, cv2.LINE_AA)

            if info_bingkai:
                gambar_bingkai(frame, *info_bingkai)

            if k.mode == "GAMBAR" and k.titik_gambar:
                cv2.circle(frame, k.titik_gambar, 9, WARNA_KUAS[k.idx_warna], -1, cv2.LINE_AA)
                cv2.circle(frame, k.titik_gambar, 12, PUTIH, 1, cv2.LINE_AA)

            if info_cincin:
                gambar_cincin(frame, *info_cincin)

            gambar_hud(frame, k.mode, nama_lensa, fps, k.foto, orientasi, sekarang)

            if k.bantuan and sekarang - waktu_mulai < 6.0:
                gambar_bantuan(frame)

            # ------------------------------------------------
            # 7.9 Simpan foto + efek flash + pesan
            # ------------------------------------------------
            if k.foto_diminta:
                nama_file = time.strftime("retrolens_%Y%m%d_%H%M%S.png")
                cv2.imwrite(os.path.join(args.folder, nama_file), frame)
                k.foto += 1
                k.foto_diminta = False
                k.flash_sampai = sekarang + DURASI_FLASH
                k.pesan = f"FOTO TERSIMPAN: {nama_file}"
                k.pesan_sampai = sekarang + 2.0

            if sekarang < k.flash_sampai:
                alpha = (k.flash_sampai - sekarang) / DURASI_FLASH
                putih = np.full_like(frame, 255)
                frame = cv2.addWeighted(frame, 1 - alpha, putih, alpha, 0)

            if sekarang < k.pesan_sampai:
                teks(frame, k.pesan, (w // 2, h - 60), 0.6, CYAN, 2, "tengah")

            # ------------------------------------------------
            # 7.10 Tampilkan + keyboard
            # ------------------------------------------------
            cv2.imshow(NAMA_JENDELA, frame)
            tombol = cv2.waitKey(1) & 0xFF

            if tombol in (ord("q"), 27):
                break
            elif tombol == ord("s"):
                jalankan_aksi(k, "AMBIL FOTO")
            elif tombol == ord("l"):
                jalankan_aksi(k, "GANTI LENSA")
            elif tombol == ord("w"):
                jalankan_aksi(k, "GANTI WARNA")
            elif tombol == ord("c"):
                jalankan_aksi(k, "HAPUS GAMBAR")
            elif tombol == ord("g"):
                jalankan_aksi(k, "MODE LENSA" if k.mode == "GAMBAR" else "MODE GAMBAR")
            elif tombol == ord("o"):
                k.otomatis = not k.otomatis
                k.pesan = "LENSA OTOMATIS: " + ("AKTIF" if k.otomatis else "MATI")
                k.pesan_sampai = time.time() + 2.0
            elif ord("1") <= tombol < ord("1") + len(FILTERS):
                k.idx_lensa = tombol - ord("1")
            elif tombol == ord("n"):
                cap_baru, indeks_baru = kamera_berikutnya(indeks_kamera)
                if cap_baru is None:
                    k.pesan = "TIDAK ADA KAMERA LAIN"
                else:
                    cap.release()
                    cap = cap_baru
                    indeks_kamera = indeks_baru
                    k.pesan = f"KAMERA {indeks_kamera}"
                k.pesan_sampai = time.time() + 2.0
            elif tombol == ord("d"):
                k.rangka = not k.rangka
            elif tombol == ord("h"):
                k.bantuan = not k.bantuan
                waktu_mulai = sekarang  # tampilkan bantuan lagi

            if cv2.getWindowProperty(NAMA_JENDELA, cv2.WND_PROP_VISIBLE) < 1:
                break

    finally:
        detektor.close()
        cap.release()
        cv2.destroyAllWindows()


# ==============================================================
# 8. TITIK MASUK
# ==============================================================

if __name__ == "__main__":
    main()