"""
UI STREAMLIT — RESONANSI GELAS AIR
Mata Kuliah Dasar Fisika dan Eksperimen — Osilasi dan Gelombang

Jalankan:
    streamlit run app.py
Lalu buka alamat yang muncul di terminal (biasanya http://localhost:8501).

Alur pakai (tanpa data demo, semua dari rekaman kelompok):
  1. Tab "Upload Rekaman" — upload file WAV ketukan tiap gelas (rekam
     pakai HP, 2-3 detik, ruangan sepi). FFT mencari frekuensi dominan.
     Pilih gelasnya (A-E), tekan "Masukkan ke tabel" — frekuensi masuk
     sebagai ketukan ke-1, ke-2, atau ke-3 gelas itu.
  2. Tab "Tabel Hasil" — periksa tabelnya, lengkapi tinggi air bila
     perlu, unduh CSV untuk laporan.
  3. Tab "Grafik" — frekuensi, periode, dan panjang gelombang
     terhadap tinggi air.
  4. Tab "Kesimpulan" — teks kesimpulan otomatis dari data yang diisi.
  5. Tab "Riwayat" — semua entri yang dimasukkan tercatat di sini.
  Tabel tersimpan otomatis di data_tabel.csv dan riwayat di riwayat.csv,
  jadi tidak hilang saat Streamlit di-restart atau browser di-refresh.
"""

import io
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from analisis_resonansi import (
    CEPAT_RAMBAT_BUNYI,
    analisis_fft,
    baca_wav,
    hitung_tabel,
    simpulkan,
)

# 5 gelas A-E sesuai laporan. Tinggi air (cm) bisa diubah di tabel.
GELAS = [
    ("A (kosong)", 0.0),
    ("B (1/4)", 2.5),
    ("C (1/2)", 5.0),
    ("D (3/4)", 7.5),
    ("E (penuh)", 10.0),
]
KOLOM_TABEL = ["Gelas", "Tinggi air (cm)", "f1 (Hz)", "f2 (Hz)", "f3 (Hz)",
               "Amplitudo relatif"]


def tabel_kosong():
    return pd.DataFrame([
        {"Gelas": label, "Tinggi air (cm)": tinggi,
         "f1 (Hz)": 0, "f2 (Hz)": 0, "f3 (Hz)": 0, "Amplitudo relatif": 0.0}
        for label, tinggi in GELAS
    ])


# ------------------------------------------------- penyimpanan (file lokal)
# Tabel dan riwayat tersimpan di folder yang sama dengan app.py, jadi
# tidak hilang saat Streamlit di-restart atau browser di-refresh.
FOLDER_DATA = Path(__file__).resolve().parent
FILE_TABEL = FOLDER_DATA / "data_tabel.csv"
FILE_RIWAYAT = FOLDER_DATA / "riwayat.csv"
KOLOM_RIWAYAT = ["Waktu", "File", "Gelas", "Ketukan", "f (Hz)"]


def simpan_tabel(df):
    """Simpan tabel pengukuran ke data_tabel.csv (otomatis)."""
    df.to_csv(FILE_TABEL, index=False)


def muat_tabel():
    """Muat tabel tersimpan; kalau belum ada, mulai dari tabel kosong."""
    if not FILE_TABEL.exists():
        return tabel_kosong()
    try:
        df = pd.read_csv(FILE_TABEL)
        for kolom in KOLOM_TABEL:
            if kolom not in df.columns:
                return tabel_kosong()
        return df[KOLOM_TABEL].copy()
    except Exception:
        return tabel_kosong()


def tambah_riwayat(nama_file, gelas, ketukan, f_hz):
    """Tambah satu baris ke riwayat (riwayat.csv)."""
    baris = pd.DataFrame([{
        "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "File": nama_file, "Gelas": gelas, "Ketukan": ketukan,
        "f (Hz)": round(float(f_hz)),
    }])
    if FILE_RIWAYAT.exists():
        lama = pd.read_csv(FILE_RIWAYAT)
        baris = pd.concat([lama, baris], ignore_index=True)
    baris.to_csv(FILE_RIWAYAT, index=False)


def muat_riwayat():
    """Muat riwayat; kalau belum ada, kembalikan tabel kosong."""
    if not FILE_RIWAYAT.exists():
        return pd.DataFrame(columns=KOLOM_RIWAYAT)
    try:
        return pd.read_csv(FILE_RIWAYAT)
    except Exception:
        return pd.DataFrame(columns=KOLOM_RIWAYAT)


st.set_page_config(
    page_title="Resonansi Gelas Air",
    page_icon="🥛",
    layout="wide",
)

# ------------------------------------------------- tampilan (CSS saja, fungsi tetap)
st.markdown("""
<style>
  html, body, .stApp { font-size: 17px; }
  .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }
  h1 { font-size: 2.3rem !important; }
  h2 { font-size: 1.7rem !important; }
  h3 { font-size: 1.35rem !important; }
  .hero { background: linear-gradient(135deg, #14b8a6 0%, #0284c7 55%, #2563eb 100%);
          border-radius: 18px; padding: 1.8rem 2rem; color: white; margin-bottom: 1.4rem; }
  .hero h1 { font-size: 2.5rem; margin: 0 0 .4rem 0; color: white; }
  .hero p { margin: .2rem 0; opacity: .92; font-size: 1.15rem; }
  .hero .tag { display: inline-block; background: rgba(255,255,255,.18); border-radius: 999px;
               padding: .25rem .9rem; font-size: .95rem; margin-top: .6rem; }
  .stTabs [data-baseweb="tab-list"] { gap: 6px; }
  .stTabs [data-baseweb="tab"] { border-radius: 12px 12px 0 0; padding: .8rem 1.2rem;
      font-weight: 600; font-size: 1.05rem; color: #475569; }
  .stTabs [data-baseweb="tab"]:hover { color: #0369a1; background: #f0f9ff; }
  .stTabs [aria-selected="true"] { background: #e0f2fe; color: #0369a1; }
  div[data-testid="stMetric"] { background: #f8fafc; border: 1px solid #e2e8f0;
      border-radius: 14px; padding: 1rem 1.2rem; }
  div[data-testid="stMetric"] label { color: #475569; font-size: 1rem; }
  div[data-testid="stMetric"] [data-testid="stMetricValue"] { font-size: 1.8rem; }
  .stButton > button { border-radius: 12px; padding: .6rem 1.6rem; font-weight: 600; font-size: 1.05rem; }
  .stButton > button[kind="primary"] { border-radius: 12px; padding: .6rem 1.6rem; font-weight: 600; }
  .stDownloadButton > button { border-radius: 12px; font-weight: 600; font-size: 1.05rem; }
  section[data-testid="stSidebar"] { background: #f1f5f9; }
  section[data-testid="stSidebar"] h2 { font-size: 1.4rem !important; }
  .card { background: #f0fdfa; border: 1px solid #99f6e4; border-left: 5px solid #0d9488;
          border-radius: 12px; padding: 1.2rem 1.4rem; font-size: 1.1rem; }
</style>
""", unsafe_allow_html=True)

# Tabel pengukuran disimpan di session state agar hasil upload rekaman
# tidak hilang saat pindah tab.
if "df_input" not in st.session_state:
    st.session_state["df_input"] = muat_tabel()
if "tabel_version" not in st.session_state:
    st.session_state["tabel_version"] = 0
if "hasil_rekaman" not in st.session_state:
    st.session_state["hasil_rekaman"] = []

_lengkap = int((st.session_state["df_input"][["f1 (Hz)", "f2 (Hz)", "f3 (Hz)"]] > 0).all(axis=1).sum())
st.markdown(f"""
<div class="hero">
  <h1>🥛 Resonansi Gelas Air</h1>
  <p>Analisis Pengaruh Variasi Tinggi Air terhadap Frekuensi Resonansi Bunyi pada Gelas Kaca</p>
  <p>Mata Kuliah Dasar Fisika dan Eksperimen — Osilasi dan Gelombang</p>
  <span class="tag">🎯 Gelas lengkap: {_lengkap} / 5</span>
</div>
""", unsafe_allow_html=True)
if _lengkap < 5:
    st.progress(_lengkap / 5, text=f"📊 Progress pengukuran: {_lengkap} dari 5 gelas lengkap")
else:
    st.success("Semua gelas lengkap — tabel, grafik, dan kesimpulan sudah bisa dilihat.")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Pengaturan")
    # Cepat rambat bunyi tetap 343 m/s (udara 20 C, Giancoli 2014).
    # Bukan variabel yang diukur — hanya dipakai untuk lambda = v/f.
    v_bunyi = 343.0
    st.info("🔊 Cepat rambat bunyi di udara, v = **343 m/s** (tetap, udara 20 °C)")
    st.divider()
    st.markdown(
        "**📐 Rumus yang dipakai**\n\n"
        "- 📊 f rata-rata = (f₁ + f₂ + f₃) / 3\n"
        "- ⏱️ T = 1 / f\n"
        "- 🌊 λ = v / f"
    )
    st.divider()
    st.markdown(
        "**🧭 Cara pakai**\n\n"
        "1. 🎙️ Upload rekaman WAV di tab 1\n"
        "2. 📋 Periksa tabel di tab 2\n"
        "3. 📈 Lihat grafik di tab 3\n"
        "4. ✅ Baca kesimpulan di tab 4\n"
        "5. 🕘 Cek riwayat di tab 5"
    )

tab_audio, tab_input, tab_grafik, tab_kesimpulan, tab_riwayat = st.tabs([
    "🎙️ 1. Upload Rekaman", "📋 2. Tabel Hasil", "📈 3. Grafik",
    "✅ 4. Kesimpulan", "🕘 5. Riwayat",
])

# ------------------------------------------------------------------ Tab 1: upload
with tab_audio:
    st.header("1. Upload Rekaman & Hasil FFT")
    st.write(
        "Upload rekaman WAV ketukan gelas (rekam pakai HP, 2-3 detik, "
        "ruangan sepi, ketuk sekali pakai sendok). FFT mencari puncak "
        "spektrum — itulah frekuensi resonansi gelas itu. "
        "Upload 3 rekaman untuk tiap gelas (ketukan ke-1, ke-2, ke-3)."
    )
    file_wavs = st.file_uploader(
        "Pilih file WAV (boleh banyak sekaligus)",
        type=["wav"], accept_multiple_files=True,
    )
    if file_wavs:
        hasil_baru = []
        for f in file_wavs:
            try:
                sinyal, sr = baca_wav(io.BytesIO(f.read()))
            except Exception as e:
                st.error(f"{f.name}: tidak bisa dibaca sebagai WAV ({e})")
                continue
            f_dom, frek, mag = analisis_fft(sinyal, sr)
            hasil_baru.append({
                "file": f.name, "f_dom": f_dom, "frekuensi": frek,
                "magnitudo": mag, "sinyal": sinyal, "sr": sr,
            })
        st.session_state["hasil_rekaman"] = hasil_baru

        df_rek = pd.DataFrame([{
            "File": r["file"],
            "f dominan (Hz)": round(r["f_dom"], 1),
            "T (ms)": round(1000 / r["f_dom"], 2),
            "λ (m)": round(v_bunyi / r["f_dom"], 2),
        } for r in hasil_baru])
        st.subheader("Hasil FFT tiap rekaman")
        st.dataframe(df_rek, use_container_width=True)

        # Pilih satu rekaman untuk dilihat grafiknya
        pilihan = st.selectbox(
            "Lihat grafik rekaman:",
            [r["file"] for r in hasil_baru],
        )
        r = next(x for x in hasil_baru if x["file"] == pilihan)
        m1, m2, m3 = st.columns(3)
        m1.metric("f dominan", f"{r['f_dom']:.1f} Hz")
        m2.metric("Periode T", f"{1000 / r['f_dom']:.2f} ms")
        m3.metric("Panjang gelombang λ", f"{v_bunyi / r['f_dom']:.2f} m")
        t = np.arange(len(r["sinyal"])) / r["sr"]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6))
        m = t <= 0.05
        ax1.plot(t[m] * 1000, r["sinyal"][m], color="#0369a1", linewidth=1.2)
        ax1.set_xlabel("Waktu (ms)")
        ax1.set_ylabel("Amplitudo")
        ax1.set_title(f"Bentuk gelombang — {r['file']} (50 ms pertama)")
        ax1.grid(True, alpha=0.3)
        m2 = r["frekuensi"] <= 3000
        ax2.plot(r["frekuensi"][m2], r["magnitudo"][m2] / np.max(r["magnitudo"][m2]),
                 color="#0d9488", linewidth=1.2)
        ax2.axvline(r["f_dom"], color="#dc2626", linestyle="--",
                    label=f"puncak {r['f_dom']:.0f} Hz")
        ax2.set_xlabel("Frekuensi (Hz)")
        ax2.set_ylabel("Magnitudo (dinormalisasi)")
        ax2.set_title("Spektrum FFT")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)

        st.divider()
        st.subheader("Masukkan hasil ke tabel")
        col1, col2, col3 = st.columns(3)
        with col1:
            gelas_pilih = st.selectbox(
                "Rekaman ini gelas apa?",
                [label for label, _ in GELAS],
            )
        with col2:
            ketukan = st.selectbox(
                "Ketukan ke-berapa?", [1, 2, 3],
                help="Tiap gelas diketuk 3 kali, f1, f2, f3.",
            )
        with col3:
            st.write("")
            st.write("")
            if st.button("Masukkan ke tabel", type="primary"):
                df = st.session_state["df_input"].copy()
                idx = df.index[df["Gelas"] == gelas_pilih][0]
                df.loc[idx, f"f{ketukan} (Hz)"] = round(r["f_dom"])
                st.session_state["df_input"] = df
                st.session_state["tabel_version"] += 1
                simpan_tabel(df)
                tambah_riwayat(r["file"], gelas_pilih, ketukan, r["f_dom"])
                st.success(
                    f"{r['file']} → {gelas_pilih}, f{ketukan} = "
                    f"{r['f_dom']:.0f} Hz. Tersimpan otomatis — lihat di tab "
                    f"**2. Tabel Hasil** dan **5. Riwayat**."
                )
    else:
        st.info(
            "Belum ada rekaman. Upload file WAV dulu — "
            "tanpa rekaman, tidak ada frekuensi yang dihitung."
        )

# ------------------------------------------------------------------ Tab 2: tabel
with tab_input:
    st.header("2. Tabel Hasil")
    st.write(
        "Tabel ini terisi dari hasil upload rekaman di tab 1, atau bisa "
        "diisi / dikoreksi langsung di sini. Kolom **f rata-rata**, **T**, "
        "dan **λ** terhitung otomatis."
    )
    if st.button("Kosongkan tabel"):
        kosong = tabel_kosong()
        st.session_state["df_input"] = kosong
        st.session_state["tabel_version"] += 1
        simpan_tabel(kosong)
        st.rerun()

    df_input = st.data_editor(
        st.session_state["df_input"],
        key=f"tabel_{st.session_state['tabel_version']}",
        num_rows="fixed",
        use_container_width=True,
        column_config={
            "Tinggi air (cm)": st.column_config.NumberColumn(min_value=0.0, step=0.5),
            "f1 (Hz)": st.column_config.NumberColumn(min_value=0, step=1),
            "f2 (Hz)": st.column_config.NumberColumn(min_value=0, step=1),
            "f3 (Hz)": st.column_config.NumberColumn(min_value=0, step=1),
            "Amplitudo relatif": st.column_config.NumberColumn(min_value=0.0, max_value=1.0, step=0.05),
        },
    )
    if not df_input.equals(st.session_state["df_input"]):
        st.session_state["df_input"] = df_input
        simpan_tabel(df_input)
    st.caption("💾 Tabel tersimpan otomatis di `data_tabel.csv` — aman walau "
               "Streamlit di-restart atau browser di-refresh.")

    baris = [
        (r["Gelas"], r["Tinggi air (cm)"], r["f1 (Hz)"], r["f2 (Hz)"], r["f3 (Hz)"])
        for _, r in df_input.iterrows()
        if r["f1 (Hz)"] > 0 and r["f2 (Hz)"] > 0 and r["f3 (Hz)"] > 0
    ]
    hasil = hitung_tabel(baris, v=v_bunyi) if baris else []
    st.session_state["hasil"] = hasil

    if hasil:
        c1, c2, c3 = st.columns(3)
        c1.metric("Gelas lengkap", f"{len(hasil)} / 5")
        c2.metric("f tertinggi", f"{max(r['f_rata'] for r in hasil):.1f} Hz",
                  max(hasil, key=lambda r: r["f_rata"])["gelas"])
        c3.metric("f terendah", f"{min(r['f_rata'] for r in hasil):.1f} Hz",
                  min(hasil, key=lambda r: r["f_rata"])["gelas"])
        df_hasil = pd.DataFrame(hasil)[[
            "gelas", "tinggi_cm", "f1", "f2", "f3",
            "f_rata", "T_ms", "lambda_m",
        ]]
        df_hasil.columns = [
            "Gelas", "Tinggi air (cm)", "f1 (Hz)", "f2 (Hz)", "f3 (Hz)",
            "f rata-rata (Hz)", "T (ms)", "λ (m)",
        ]
        st.subheader("Tabel Hasil (Tabel 6.1 / 6.2 laporan)")
        st.dataframe(df_hasil.style.format({
            "f rata-rata (Hz)": "{:.1f}", "T (ms)": "{:.2f}", "λ (m)": "{:.2f}",
        }), use_container_width=True)

        csv = df_hasil.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Unduh tabel hasil (CSV)",
            data=csv, file_name="hasil_resonansi_gelas.csv",
            mime="text/csv",
        )
    else:
        st.warning(
            "Belum ada gelas yang lengkap (f1, f2, f3 harus lebih dari 0 Hz). "
            "Upload 3 rekaman per gelas di tab 1."
        )

# ------------------------------------------------------------------ Tab 3: grafik
with tab_grafik:
    st.header("3. Grafik")
    hasil = st.session_state.get("hasil", [])
    if not hasil:
        st.info("Isi dulu data di tab **1. Upload Rekaman** / **2. Tabel Hasil**.")
    else:
        tinggi = [r["tinggi_cm"] for r in hasil]
        f_rata = [r["f_rata"] for r in hasil]
        periode_ms = [r["T_ms"] for r in hasil]
        lam = [r["lambda_m"] for r in hasil]
        label = [r["gelas"] for r in hasil]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Frekuensi vs Tinggi Air (Gambar 7.1)")
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.plot(tinggi, f_rata, marker="o", linewidth=2.5, markersize=8,
                    color="#0369a1", markerfacecolor="#38bdf8", markeredgecolor="#0369a1")
            for x, y, s in zip(tinggi, f_rata, label):
                ax.annotate(f"{y:.0f} Hz", (x, y), textcoords="offset points",
                            xytext=(0, 10), ha="center", fontsize=9, fontweight="bold")
            ax.set_xlabel("Tinggi air (cm)")
            ax.set_ylabel("Frekuensi rata-rata (Hz)")
            ax.grid(True, alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)

            st.subheader("Periode vs Tinggi Air")
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.plot(tinggi, periode_ms, marker="s", linewidth=2.5, markersize=7, color="#DC2626")
            ax.set_xlabel("Tinggi air (cm)")
            ax.set_ylabel("Periode T (ms)")
            ax.grid(True, alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
        with col2:
            st.subheader("Panjang Gelombang vs Tinggi Air")
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.plot(tinggi, lam, marker="^", linewidth=2.5, markersize=8, color="#059669")
            ax.set_xlabel("Tinggi air (cm)")
            ax.set_ylabel("Panjang gelombang λ (m)")
            ax.grid(True, alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)

            st.subheader("Gelasnya")
            fig, ax = plt.subplots(figsize=(7, 3.5))
            ax.set_xlim(0, len(hasil))
            ax.set_ylim(0, 1.2)
            ax.axis("off")
            for i, r in enumerate(hasil):
                h = (r["tinggi_cm"] / max(tinggi)) * 0.95 if max(tinggi) else 0
                ax.add_patch(plt.Rectangle((i + 0.15, 0), 0.7, 1.0,
                                           fill=False, edgecolor="#334155", linewidth=2))
                if h > 0:
                    ax.add_patch(plt.Rectangle((i + 0.15, 0), 0.7, h,
                                               facecolor="#38BDF8", alpha=0.7))
                ax.text(i + 0.5, -0.12, f"{r['gelas']}\n{r['f_rata']:.0f} Hz",
                        ha="center", va="top", fontsize=9, fontweight="bold")
            st.pyplot(fig)

# ------------------------------------------------------------------ Tab 4: kesimpulan
with tab_kesimpulan:
    st.header("4. Kesimpulan")
    hasil = st.session_state.get("hasil", [])
    if not hasil:
        st.info("Isi dulu data dari rekaman di tab **1. Upload Rekaman**.")
    else:
        st.markdown(f'<div class="card">{simpulkan(hasil)}</div>',
                    unsafe_allow_html=True)
        tertinggi = max(hasil, key=lambda r: r["f_rata"])
        terendah = min(hasil, key=lambda r: r["f_rata"])
        st.markdown(
            f"- Frekuensi tertinggi: **{tertinggi['f_rata']:.1f} Hz** "
            f"({tertinggi['gelas']}, T = {tertinggi['T_ms']:.2f} ms, "
            f"λ = {tertinggi['lambda_m']:.2f} m)\n"
            f"- Frekuensi terendah: **{terendah['f_rata']:.1f} Hz** "
            f"({terendah['gelas']}, T = {terendah['T_ms']:.2f} ms, "
            f"λ = {terendah['lambda_m']:.2f} m)\n"
            f"- Cepat rambat bunyi yang dipakai: **{v_bunyi:.0f} m/s**"
        )
        st.caption(
            "Teks di atas bisa disalin ke Bab 10 Kesimpulan laporan, "
            "lalu sesuaikan dengan angka hasil pengukuran kelompok."
        )

# ------------------------------------------------------------------ Tab 5: riwayat
with tab_riwayat:
    st.header("5. Riwayat")
    st.write(
        "Semua yang dimasukkan lewat tab 1 tercatat di sini, lengkap "
        "dengan waktu, nama file, gelas, ketukan, dan frekuensinya. "
        "Riwayat tersimpan di `riwayat.csv` dan tidak ikut terhapus saat "
        "tabel dikosongkan."
    )
    df_riwayat = muat_riwayat()
    if df_riwayat.empty:
        st.info("Belum ada riwayat. Upload rekaman di tab 1 dan tekan "
                "\"Masukkan ke tabel\" — entri pertama akan muncul di sini.")
    else:
        st.dataframe(df_riwayat.sort_values("Waktu", ascending=False),
                     use_container_width=True)
        st.caption(f"Total {len(df_riwayat)} entri tersimpan.")
        csv_riw = df_riwayat.to_csv(index=False).encode("utf-8")
        col_a, col_b = st.columns(2)
        with col_a:
            st.download_button(
                "⬇️ Unduh riwayat (CSV)",
                data=csv_riw, file_name="riwayat_resonansi_gelas.csv",
                mime="text/csv",
            )
        with col_b:
            if st.button("🗑️ Hapus riwayat"):
                if FILE_RIWAYAT.exists():
                    FILE_RIWAYAT.unlink()
                st.rerun()
