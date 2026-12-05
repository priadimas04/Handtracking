# RetroLens

Kamera retro dengan hand tracking (Python + OpenCV + MediaPipe).

## Instalasi

Disarankan Python 3.9 - 3.12.

    python -m venv venv
    venv\Scripts\activate        # Windows
    source venv/bin/activate     # macOS / Linux
    pip install -r requirements.txt

## Menjalankan

    python main.py
    python main.py --kamera 1 --tahan 0.8 --folder hasil_foto

## Struktur

    retrolens/
    ├── main.py          # loop kamera, logika mode, simpan foto
    ├── filters.py       # filter lensa (MONO, THERMAL, SKETCH, GLITCH, POP)
    ├── gestures.py      # pengenalan gestur + pemicu tahan (cincin)
    ├── hud.py           # overlay REC, timestamp, bingkai, cincin, bantuan
    └── requirements.txt

## Cara pakai

Mode LENSA
- Dua tangan: bentuk huruf L dengan ibu jari + telunjuk di masing-masing
  tangan. Keempat ujung jari menjadi sudut bingkai, filter hanya
  diterapkan di dalam bingkai.
- Satu tangan, tahan 1 detik (lihat cincin di jari):
  - Telunjuk saja  -> MODE GAMBAR
  - Telunjuk + tengah (V) -> ganti lensa
  - Kepal -> ambil foto

Mode GAMBAR
- Telunjuk saja: menggambar di udara.
- Telapak terbuka (tahan) -> kembali MODE LENSA
- V (tahan) -> ganti warna kuas
- Kepal (tahan) -> hapus gambar

## Keyboard

| Tombol | Fungsi |
|--------|--------|
| S | ambil foto (tersimpan di folder `foto/`) |
| L | ganti lensa |
| G | ganti mode LENSA / GAMBAR |
| W | ganti warna kuas |
| C | hapus gambar |
| D | tampilkan rangka tangan (debug) |
| H | tampilkan bantuan |
| Q / ESC | keluar |

## Tips

- Pencahayaan cukup membantu deteksi tangan jauh lebih stabil.
- Jika gestur terlalu cepat/lambat memicu, atur `--tahan`.
- Nilai ROLL / PITCH / YAW di HUD adalah estimasi kasar dari orientasi telapak tangan.
