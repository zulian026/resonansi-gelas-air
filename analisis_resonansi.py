"""
ANALISIS RESONANSI GELAS AIR
Mata Kuliah Dasar Fisika dan Eksperimen — Osilasi dan Gelombang
Kelompok Sapta Eka Putra

Isi gelas kaca dengan tinggi air berbeda, ketuk, ukur frekuensi
resonansinya. Air makin banyak -> frekuensi makin rendah.

Rumus:
    f rata-rata = (f1 + f2 + f3) / 3
    T = 1 / f            (periode, sekon)
    v = f x lambda       (cepat rambat bunyi, m/s)
    lambda = v / f       (panjang gelombang, m)

Cara pakai (CLI):
    # Analisis rekaman WAV gelas asli (rekam pakai HP, simpan .wav):
    python3 analisis_resonansi.py --file gelas_kosong.wav gelas_penuh.wav

    # Simpan hasil ke CSV:
    python3 analisis_resonansi.py --csv hasil_resonansi.csv

    # UI Streamlit:
    streamlit run app.py

Tanpa rekaman, tidak ada frekuensi yang dihitung — tidak ada data demo.
"""

import argparse
import csv
import io
import math
from pathlib import Path

import numpy as np

# Cepat rambat bunyi di udara pada 20 C (m/s). Bisa diubah di UI / CLI.
CEPAT_RAMBAT_BUNYI = 343.0

SR = 44100  # sample rate rekaman (Hz)


# ------------------------------------------------------------------ hitungan
def frekuensi_rata_rata(f1, f2, f3):
    """Rata-rata 3 kali ketukan (Hz)."""
    return (float(f1) + float(f2) + float(f3)) / 3.0


def periode(f_hz):
    """T = 1/f (sekon)."""
    if f_hz <= 0:
        raise ValueError("Frekuensi harus lebih dari 0 Hz.")
    return 1.0 / float(f_hz)


def panjang_gelombang(f_hz, v=CEPAT_RAMBAT_BUNYI):
    """lambda = v/f (meter)."""
    if f_hz <= 0:
        raise ValueError("Frekuensi harus lebih dari 0 Hz.")
    return float(v) / float(f_hz)


def hitung_baris(label, tinggi_cm, f1, f2, f3, v=CEPAT_RAMBAT_BUNYI):
    """Satu baris Tabel 6.1 / 6.2 laporan: f rata-rata, T, lambda."""
    f = frekuensi_rata_rata(f1, f2, f3)
    return {
        "gelas": label,
        "tinggi_cm": float(tinggi_cm),
        "f1": float(f1),
        "f2": float(f2),
        "f3": float(f3),
        "f_rata": f,
        "T_s": periode(f),
        "T_ms": periode(f) * 1000.0,
        "lambda_m": panjang_gelombang(f, v),
        "v_m_s": float(v),
    }


def hitung_tabel(baris, v=CEPAT_RAMBAT_BUNYI):
    """baris: list dict/tuple (label, tinggi_cm, f1, f2, f3) -> list dict hasil."""
    hasil = []
    for b in baris:
        if isinstance(b, dict):
            hasil.append(hitung_baris(b["gelas"], b["tinggi_cm"],
                                      b["f1"], b["f2"], b["f3"], v=v))
        else:
            label, tinggi_cm, f1, f2, f3 = b
            hasil.append(hitung_baris(label, tinggi_cm, f1, f2, f3, v=v))
    return hasil


def simpulkan(hasil):
    """Kesimpulan otomatis dari tabel hasil (teks Bab 10 laporan)."""
    if not hasil:
        return "Belum ada data."
    tertinggi = max(hasil, key=lambda r: r["f_rata"])
    terendah = min(hasil, key=lambda r: r["f_rata"])
    turun = terendah["f_rata"] < tertinggi["f_rata"]
    return (
        f"Frekuensi tertinggi {tertinggi['f_rata']:.1f} Hz pada {tertinggi['gelas']} "
        f"(tinggi air {tertinggi['tinggi_cm']:.1f} cm, T = {tertinggi['T_ms']:.2f} ms, "
        f"lambda = {tertinggi['lambda_m']:.2f} m), sedangkan frekuensi terendah "
        f"{terendah['f_rata']:.1f} Hz pada {terendah['gelas']} "
        f"(tinggi air {terendah['tinggi_cm']:.1f} cm, T = {terendah['T_ms']:.2f} ms, "
        f"lambda = {terendah['lambda_m']:.2f} m). "
        + ("Pola ini sesuai teori resonansi: air menambah massa efektif gelas, "
           "sehingga frekuensi resonansi turun, sedangkan periode dan panjang "
           "gelombang naik saat tinggi air bertambah."
           if turun else
           "Pola frekuensi tidak menurun terhadap tinggi air — periksa kembali "
           "ketukan, jarak HP, dan kondisi ruangan saat pengukuran.")
    )


# ------------------------------------------------------------------ FFT audio
def analisis_fft(sinyal, sr=SR, f_min=100, f_max=3000):
    """FFT -> frekuensi dominan (puncak spektrum), dalam Hz.

    Sama seperti resonansi_gelas.py: sinyal dikurangi rata-ratanya,
    diberi window Hann, lalu dicari puncak antara f_min dan f_max.
    Mengembalikan (f_dominan, frekuensi, magnitudo).
    """
    sinyal = np.asarray(sinyal, dtype=float)
    sinyal = sinyal - np.mean(sinyal)
    n = len(sinyal)
    spektrum = np.fft.rfft(sinyal * np.hanning(n))
    frek = np.fft.rfftfreq(n, d=1 / sr)
    magnitudo = np.abs(spektrum)
    mask = (frek >= f_min) & (frek <= f_max)
    idx = int(np.argmax(np.where(mask, magnitudo, 0)))
    return float(frek[idx]), frek, magnitudo


def baca_wav(path):
    """Baca file WAV -> (sinyal ternormalisasi, sample rate)."""
    from scipy.io import wavfile
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data[:, 0]
    data = data.astype(float)
    return data / np.max(np.abs(data)), int(sr)


def periksa_kualitas(sinyal, sr, frek, mag, f_dom, amp):
    """Periksa kualitas rekaman, kembalikan daftar peringatan (bisa kosong).

    - Terlalu pelan: amplitudo puncak < 0,05.
    - Terlalu keras: amplitudo puncak >= 0,999 (kemungkinan clipping,
      suara terpotong di batas digital).
    - Puncak tidak jelas: magnitude puncak < 100x median spektrum
      100-3000 Hz (kemungkinan berisik, puncak tenggelam di noise).
    - Terlalu pendek: durasi < 0,5 detik.
    """
    peringatan = []
    if amp < 0.05:
        peringatan.append(
            f"Terlalu pelan (amplitudo puncak {amp:.2f}). "
            "Rekam lebih dekat atau ketuk lebih keras.")
    elif amp >= 0.999:
        peringatan.append(
            "Terlalu keras, kemungkinan clipping (suara terpotong). "
            "Jauhkan HP sedikit dari gelas.")
    durasi = len(sinyal) / sr
    if durasi < 0.5:
        peringatan.append(
            f"Rekaman terlalu pendek ({durasi:.1f} detik). "
            "Rekam 2-3 detik.")
    mask = (frek >= 100) & (frek <= 3000)
    if np.any(mask):
        puncak = float(np.max(mag[mask]))
        median = float(np.median(mag[mask]))
        if median > 0 and puncak / median < 100:
            peringatan.append(
                "Puncak spektrum tidak jelas, kemungkinan berisik. "
                "Rekam di ruangan yang sepi.")
    return peringatan


def baca_audio(data_bytes, nama_file):
    """Baca rekaman WAV/MP3/M4A dari bytes.

    Mengembalikan (sinyal ternormalisasi, sample rate, amp_puncak).
    WAV dibaca langsung dengan scipy. MP3/M4A didecode dulu ke WAV di
    memori dengan ffmpeg (harus terpasang di sistem — di Streamlit
    Cloud dipasang lewat packages.txt), lalu dibaca sama seperti WAV.
    amp_puncak adalah nilai mutlak terbesar data asli sebelum
    normalisasi, pada skala 0..1.
    """
    import subprocess
    import warnings
    from scipy.io import wavfile
    from scipy.io.wavfile import WavFileWarning
    ext = Path(nama_file).suffix.lower().lstrip(".")
    if ext == "wav":
        buf = io.BytesIO(data_bytes)
    else:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0",
             "-f", "wav", "-ac", "1", "pipe:1"],
            input=data_bytes, capture_output=True, timeout=60,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise ValueError(
                "ffmpeg gagal membaca file ini "
                "(pastikan ffmpeg terpasang dan file tidak rusak)")
        buf = io.BytesIO(proc.stdout)
    # WAV hasil decode ffmpeg (pipe) header ukurannya belum final, jadi
    # scipy memberi WavFileWarning "Reached EOF prematurely" — datanya
    # tetap terbaca lengkap, warning ini aman diabaikan.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WavFileWarning)
        sr, data = wavfile.read(buf)
    if data.ndim > 1:
        data = data[:, 0]
    data = data.astype(float)
    puncak = float(np.max(np.abs(data)))
    amp = puncak / 32768.0 if puncak > 1.5 else puncak
    return data / puncak, int(sr), amp


# ------------------------------------------------------------------ simpan
def simpan_csv(hasil, path):
    """Simpan tabel hasil ke CSV (untuk Bab 6 laporan)."""
    kolom = ["gelas", "tinggi_cm", "f1", "f2", "f3",
             "f_rata", "T_s", "T_ms", "lambda_m", "v_m_s"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        w.writeheader()
        for r in hasil:
            w.writerow({k: r[k] for k in kolom})
    return path


def cetak_tabel(hasil):
    print(f"{'Gelas':<12} {'Tinggi':>7} {'f rata':>8} {'T':>8} {'lambda':>8}")
    print(f"{'':<12} {'(cm)':>7} {'(Hz)':>8} {'(ms)':>8} {'(m)':>8}")
    print("-" * 48)
    for r in hasil:
        print(f"{r['gelas']:<12} {r['tinggi_cm']:>7.1f} {r['f_rata']:>8.1f} "
              f"{r['T_ms']:>8.2f} {r['lambda_m']:>8.2f}")


# ------------------------------------------------------------------ CLI
def main():
    parser = argparse.ArgumentParser(description="Analisis Resonansi Gelas Air")
    parser.add_argument("--file", nargs="+",
                        help="file WAV rekaman gelas, mis. --file kosong.wav penuh.wav")
    parser.add_argument("--csv", default=None,
                        help="simpan tabel hasil ke file CSV ini")
    parser.add_argument("--v", type=float, default=CEPAT_RAMBAT_BUNYI,
                        help="cepat rambat bunyi di udara (m/s), default 343")
    args = parser.parse_args()

    if not args.file:
        parser.error(
            "tidak ada rekaman. Pakai --file gelas_kosong.wav ... "
            "atau isi lewat UI Streamlit (streamlit run app.py)."
        )

    hasil = []
    for path in args.file:
        sinyal, sr = baca_wav(path)
        f_ukur, _, _ = analisis_fft(sinyal, sr)
        nama = path.rsplit("/", 1)[-1].replace(".wav", "")
        hasil.append(hitung_baris(nama, 0.0, f_ukur, f_ukur, f_ukur, v=args.v))
        print(f"{nama}: f = {f_ukur:.1f} Hz, "
              f"T = {1000 / f_ukur:.2f} ms, lambda = {args.v / f_ukur:.2f} m")

    print()
    print("Kesimpulan:", simpulkan(hasil))

    if args.csv:
        simpan_csv(hasil, args.csv)
        print(f"Tersimpan: {args.csv}")


if __name__ == "__main__":
    main()
