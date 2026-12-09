# Resonansi Gelas Air

Analisis Pengaruh Variasi Tinggi Air terhadap Frekuensi Resonansi Bunyi pada Gelas Kaca.

Mata Kuliah Dasar Fisika dan Eksperimen — Osilasi dan Gelombang.

## Cara menjalankan

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Lalu buka http://localhost:8501.

## Cara pakai

1. **Upload Rekaman** — upload file WAV ketukan gelas (rekam pakai HP, 2–3 detik, ruangan sepi). FFT mencari frekuensi dominan, lalu masukkan ke tabel sebagai ketukan ke-1, ke-2, atau ke-3.
2. **Tabel Hasil** — f rata-rata, periode T = 1/f, dan panjang gelombang λ = v/f terhitung otomatis (v = 343 m/s, udara 20 °C).
3. **Grafik** — frekuensi, periode, dan panjang gelombang terhadap tinggi air.
4. **Kesimpulan** — teks kesimpulan otomatis dari data.
5. **Riwayat** — semua entri yang dimasukkan tercatat di sini.

Tabel tersimpan otomatis di `data_tabel.csv` dan riwayat di `riwayat.csv`, jadi tidak hilang saat Streamlit di-restart.

## File demo

Folder `rekaman-demo/` berisi 5 file WAV nada tes (bukan rekaman asli): A kosong 950 Hz, B 1/4 780 Hz, C 1/2 620 Hz, D 3/4 530 Hz, E penuh 450 Hz.
