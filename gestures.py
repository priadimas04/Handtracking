"""
gestures.py - pengenalan gestur tangan dari landmark MediaPipe
dan pemicu "tahan gestur" (dwell) yang ditampilkan sebagai cincin.
"""

import math

# ==============================================================
# 1. BANTUAN JARAK
# ==============================================================


def _jarak(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


# ==============================================================
# 2. DETEKSI JARI TERBUKA
# ==============================================================

def jari_terbuka(lm):
    """
    Mengembalikan [ibu jari, telunjuk, tengah, manis, kelingking]
    berisi True bila jari tersebut sedang terbuka/lurus.
    Memakai jarak ke pergelangan, jadi tetap bekerja walau tangan miring.
    """
    pergelangan = lm[0]
    hasil = [_jarak(lm[4], lm[17]) > _jarak(lm[3], lm[17])]

    # (ujung jari, sendi tengah)
    for ujung, sendi in ((8, 6), (12, 10), (16, 14), (20, 18)):
        hasil.append(_jarak(lm[ujung], pergelangan) > _jarak(lm[sendi], pergelangan) * 1.05)

    return hasil


# ==============================================================
# 3. KLASIFIKASI GESTUR
# ==============================================================

def kenali_gestur(lm):
    """
    TUNJUK  = hanya telunjuk
    DAMAI   = telunjuk + jari tengah
    TELAPAK = empat jari terbuka
    KEPAL   = semua jari menutup
    None    = gestur lain
    """
    _, telunjuk, tengah, manis, kelingking = jari_terbuka(lm)

    if telunjuk and not tengah and not manis and not kelingking:
        return "TUNJUK"
    if telunjuk and tengah and not manis and not kelingking:
        return "DAMAI"
    if telunjuk and tengah and manis and kelingking:
        return "TELAPAK"
    if not (telunjuk or tengah or manis or kelingking):
        return "KEPAL"
    return None


# ==============================================================
# 4. ESTIMASI ORIENTASI (UNTUK HUD ROLL / PITCH / YAW)
# ==============================================================

def estimasi_orientasi(lm):
    """Perkiraan kasar orientasi telapak tangan dalam derajat."""
    roll = math.degrees(math.atan2(lm[9].x - lm[0].x, lm[0].y - lm[9].y))

    panjang = math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y) + 1e-6
    pitch = math.degrees(math.atan2(lm[9].z - lm[0].z, panjang))

    lebar = abs(lm[17].x - lm[5].x) + 1e-6
    yaw = math.degrees(math.atan2(lm[17].z - lm[5].z, lebar))

    return roll, pitch, yaw


# ==============================================================
# 5. PEMICU TAHAN GESTUR (DWELL)
# ==============================================================

class Dwell:
    """
    Gestur harus ditahan `tahan` detik sebelum aksi dijalankan.
    Setelah aksi jalan, gestur harus berganti dulu agar bisa memicu lagi.
    """

    def __init__(self, tahan=1.0):
        self.tahan = tahan
        self.reset()

    def reset(self):
        self.saat_ini = None
        self.mulai = 0.0
        self.siap = True

    def update(self, gestur, sekarang):
        """Mengembalikan (progres 0..1, selesai True/False)."""
        if gestur != self.saat_ini:
            self.saat_ini = gestur
            self.mulai = sekarang
            self.siap = True
            return 0.0, False

        if gestur is None or not self.siap:
            return 0.0, False

        progres = (sekarang - self.mulai) / self.tahan
        if progres >= 1.0:
            self.siap = False
            return 1.0, True
        return progres, False
