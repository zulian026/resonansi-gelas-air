# LAPORAN TUGAS FISIKA DASAR

## Gelas Air Bunyi — Resonansi Gelas Air

**Kelompok:** Sapta Eka Putra
**Topik:** Resonansi Gelas Air (Minggu 14 — Osilasi & Gelombang)
**Judul sederhana:** Gelas Air Bunyi

> Draf laporan ini mengikuti alur yang sudah disepakati. Bagian Hasil masih
> kosong — isi dengan hasil rekaman asli kelompok setelah percobaan.
> Tidak ada data demo di laporan ini.

---

## 1. Pendahuluan

Kalau gelas kaca diketuk, gelas itu bunyi. Nadanya khas, beda dari gelas lain.
Pertanyaan kelompok kami sederhana: kalau tinggi air di dalam gelas beda-beda,
nadanya ikut beda nggak? Frekuensinya berapa?

Topik ini kami pilih karena alatnya gampang dicari (gelas, air, sendok, HP),
tapi hasilnya bisa diukur beneran — bukan cuma ditebak dari telinga.

## 2. Tujuan

1. Membuktikan kalau makin banyak air di gelas, nadanya makin rendah.
2. Mengukur frekuensi resonansi tiap gelas dari suara rekamannya.
3. Menunjukkan hubungan tinggi air dengan frekuensi lewat tabel dan grafik.

## 3. Teori Singkat

- Setiap gelas punya frekuensi alami, yaitu nada khasnya sendiri.
- Kalau diketuk, gelas bergetar di frekuensi itu. Itu namanya resonansi.
- Air menambah massa di gelas, jadi getarannya makin lambat: frekuensi turun,
  nada makin rendah.
- Rumus yang dipakai: `f = 1 / T` (f = frekuensi dalam Hz, T = periode dalam detik).
  Untuk bunyi di udara: `v = f × λ`, dengan v = 343 m/s.

## 4. Alat dan Bahan

| No | Alat / Bahan | Jumlah | Keterangan |
|----|--------------|--------|------------|
| 1 | Gelas kaca | 5 | Sama persis bentuk dan ukurannya |
| 2 | Air | secukupnya | Untuk isi gelas |
| 3 | Gelas ukur / penggaris | 1 | Ukur tinggi air |
| 4 | Sendok logam kecil | 1 | Untuk mengetuk |
| 5 | HP | 1 | Rekam suara (Phyphox Audio Spectrum / Spectroid) |
| 6 | Laptop + script `resonansi_gelas.py` | 1 | Analisis FFT dari rekaman |

## 5. Cara Kerja

1. Siapkan 5 gelas dengan tinggi air beda-beda: kosong, 1/4, 1/2, 3/4, penuh.
2. Ukur tinggi air tiap gelas pakai penggaris, catat.
3. Ketuk tiap gelas di bagian yang sama, dengan kekuatan yang sama, pakai sendok.
4. Rekam suaranya satu-satu, di ruangan yang sepi.
5. Ulangi ketukan 3 kali tiap gelas, biar datanya bisa dirata-rata.
6. Buka rekaman di Phyphox / Spectroid, lihat puncak frekuensi paling tinggi.
   Atau jalankan script FFT:
   `python3 resonansi_gelas.py --file gelas_kosong.wav gelas_setengah.wav gelas_penuh.wav`
7. Catat frekuensi dominan tiap gelas.

**Tips biar nggak gagal:**
- Gelas harus sama semua, kalau beda bentuk hasilnya nggak bisa dibandingkan.
- Ketuk di titik yang sama, jangan terlalu keras.
- Rekam dekat gelas, jauh dari suara kipas / orang ngobrol.

## 6. Hasil

### Tabel data (isi dengan hasil percobaan asli)

| Tinggi Air | Frekuensi (Hz) | Periode T = 1/f (detik) |
|------------|---------------:|------------------------:|
| 0 cm (kosong) | ... | ... |
| ... cm (1/4) | ... | ... |
| ... cm (1/2) | ... | ... |
| ... cm (3/4) | ... | ... |
| ... cm (penuh) | ... | ... |

Pola yang diharapkan dari teori: makin tinggi air, frekuensi makin turun.

### Grafik

Buat grafik dari tabel di atas: sumbu X = tinggi air, sumbu Y = frekuensi.
Grafiknya turun ke kanan. Grafik dibuat dari data asli di UI Streamlit
(tab 3. Grafik) setelah rekaman di-upload.

## 7. Pembahasan

- Frekuensi turun saat air naik karena air menambah massa yang ikut bergetar,
  jadi getaran gelas makin lambat.
- Kalau hasil satu gelas jauh dari pola (misalnya frekuensi naik saat air
  bertambah), cek lagi: mungkin ketukannya beda keras, gelasnya beda, atau
  rekamannya kena suara lain.
- Rata-rata 3 kali ketukan dipakai supaya satu ketukan yang gagal tidak
  merusak hasil.

## 8. Kesimpulan

1. Tinggi air memengaruhi nada gelas: makin banyak air, nada makin rendah.
2. Frekuensi resonansi tiap gelas bisa diukur dari rekaman suaranya dengan FFT.
3. *(Lengkapi dengan angka hasil percobaan asli kelompok setelah Bab 6 diisi.)*

## 9. Lampiran

- Rekaman suara tiap gelas (file WAV).
- Screenshot FFT dari Phyphox / Spectroid.
- Script analisis: `resonansi_gelas.py` — `python3 resonansi_gelas.py --file gelas_kosong.wav ...`.
- Foto/video saat percobaan.

---

## Pembagian Tugas (saran)

| Orang | Tugas |
|-------|-------|
| Sapta Eka Putra | Ketua + presentasi pembuka |
| 1 orang | Bagian teori |
| 2 orang | Percobaan + rekam + ukur frekuensi |
| 1 orang | Olah data, grafik, dan laporan |

## Alur Presentasi 10 Menit

| Waktu | Isi |
|-------|-----|
| 1 menit | Perkenalan + demo ketuk 2 gelas, biar penonton langsung dengar bedanya |
| 2 menit | Teori singkat |
| 3 menit | Cara percobaan + hasil tabel/grafik |
| 2 menit | Kesimpulan |
| 2 menit | Tanya jawab |
