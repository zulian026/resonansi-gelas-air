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
     sebagai ketukan ke-1, ke-2, atau ke-3 gelas itu. Atau tekan
     "Masukkan semua ke tabel" untuk memasukkan semua rekaman
     sekaligus (gelas ditebak otomatis dari nama file).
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
import re
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from analisis_resonansi import (
    CEPAT_RAMBAT_BUNYI,
    analisis_fft,
    baca_audio,
    hitung_tabel,
    periksa_kualitas,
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
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------- tampilan (CSS saja, fungsi tetap)
st.markdown("""
<style>
  :root {
    --ink: #18181B;
    --ink-muted: #52525B;
    --ink-subtle: #71717A;
    --surface: #FFFFFF;
    --canvas: #FAFAFA;
    --sidebar-bg: #F4F4F5;
    --border: #E4E4E7;
    --border-strong: #D4D4D8;
    --accent: #1E3A8A;
    --accent-hover: #1E40AF;
  }

  .stApp {
    background-color: var(--canvas);
    color: var(--ink);
  }

  .block-container {
    padding-top: 5rem;
    padding-bottom: 3rem;
    max-width: 1120px;
  }

  /* Tipografi */
  h1, h2, h3 {
    color: var(--ink) !important;
    letter-spacing: -0.02em;
    font-weight: 600 !important;
  }
  h2 {
    font-size: 1.35rem !important;
    margin-top: 0.25rem !important;
    margin-bottom: 0.5rem !important;
  }
  h3 {
    font-size: 1.05rem !important;
    margin-top: 1.25rem !important;
    margin-bottom: 0.5rem !important;
  }

  /* Header dokumen */
  .page-header {
    background: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 6px;
    padding: 1.65rem 1.9rem;
    margin-bottom: 1.5rem;
    color: #F8FAFC;
  }
  .page-header [data-testid="stHeaderActionElements"] {
    display: none;
  }
  .page-header-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.5rem;
    flex-wrap: wrap;
  }
  .page-kicker {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #94A3B8;
    margin: 0 0 0.4rem 0;
  }
  .page-title {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    margin: 0 0 0.35rem 0;
    line-height: 1.18;
  }
  .page-subtitle {
    font-size: 0.94rem;
    color: #CBD5E1;
    margin: 0;
    max-width: 640px;
    line-height: 1.5;
  }
  .status-block {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 4px;
    padding: 0.85rem 1.1rem;
    min-width: 210px;
    text-align: left;
  }
  .status-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #94A3B8;
    margin: 0 0 0.25rem 0;
  }
  .status-value {
    font-size: 1.2rem;
    font-weight: 600;
    color: #FFFFFF;
    font-variant-numeric: tabular-nums;
    margin: 0 0 0.55rem 0;
  }
  .status-value.complete {
    color: #6EE7B7;
  }
  .progress-track {
    width: 100%;
    height: 4px;
    background: rgba(255, 255, 255, 0.14);
    border-radius: 2px;
    overflow: hidden;
  }
  .progress-fill {
    height: 100%;
    background: #60A5FA;
    transition: width 0.25s ease;
  }
  .status-value.complete + .progress-track .progress-fill {
    background: #34D399;
  }
  .status-note {
    margin-top: 1rem;
    padding-top: 0.75rem;
    border-top: 1px solid rgba(255, 255, 255, 0.1);
    font-size: 0.85rem;
    color: #A7F3D0;
    font-weight: 500;
  }

  /* Navigasi tab minimalis */
  .stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0;
    margin-bottom: 1.25rem;
  }
  .stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    padding: 0.6rem 0.95rem !important;
    font-weight: 500;
    font-size: 0.92rem;
    color: var(--ink-muted);
  }
  .stTabs [data-baseweb="tab"]:hover {
    color: var(--ink);
  }
  .stTabs [aria-selected="true"] {
    background: transparent !important;
    color: var(--ink) !important;
    font-weight: 600;
    border-bottom: 2px solid var(--accent) !important;
  }
  .stTabs [aria-selected="true"] span[data-testid="stIconMaterial"] {
    color: var(--accent) !important;
  }
  .stTabs [data-baseweb="tab"] span[data-testid="stIconMaterial"] {
    font-size: 1.05rem;
    vertical-align: middle;
  }
  .stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--accent) !important;
  }

  /* Metrik */
  div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.9rem 1.1rem;
  }
  div[data-testid="stMetric"] label {
    color: var(--ink-subtle) !important;
    font-size: 0.76rem !important;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--ink) !important;
    font-size: 1.55rem !important;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
  div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    font-size: 0.82rem;
    color: var(--ink-muted);
  }
  div[data-testid="stMetric"] [data-testid="stMetricDelta"] svg {
    display: none;
  }

  /* Tombol */
  .stButton > button,
  .stDownloadButton > button {
    border-radius: 4px !important;
    padding: 0.45rem 1.05rem !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    border: 1px solid var(--border-strong) !important;
    background: var(--surface) !important;
    color: var(--ink) !important;
    box-shadow: none !important;
  }
  .stButton > button:hover,
  .stDownloadButton > button:hover {
    border-color: var(--ink) !important;
    background: #F4F4F5 !important;
  }
  .stButton > button[kind="primary"] {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #FFFFFF !important;
  }
  .stButton > button[kind="primary"]:hover {
    background: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: var(--sidebar-bg);
    border-right: 1px solid var(--border);
  }
  section[data-testid="stSidebar"] > div {
    padding-top: 1.75rem;
  }
  .sidebar-section {
    padding-bottom: 1.15rem;
    margin-bottom: 1.15rem;
    border-bottom: 1px solid var(--border);
  }
  .sidebar-section:last-child {
    border-bottom: none;
    margin-bottom: 0;
  }
  .sidebar-heading {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-subtle);
    margin: 0 0 0.65rem 0;
  }
  .sidebar-heading svg {
    flex-shrink: 0;
    color: var(--ink-muted);
  }
  .param-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.75rem 0.85rem;
  }
  .param-label {
    font-size: 0.8rem;
    color: var(--ink-muted);
    margin: 0 0 0.2rem 0;
  }
  .param-value {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0 0 0.2rem 0;
  }
  .param-note {
    font-size: 0.76rem;
    color: var(--ink-subtle);
    margin: 0;
  }
  .formula-list {
    list-style: none;
    padding: 0;
    margin: 0;
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
  }
  .formula-list li {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.84rem;
    color: var(--ink);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.45rem 0.65rem;
  }
  .steps-list {
    padding-left: 1.15rem;
    margin: 0;
    color: var(--ink-muted);
    font-size: 0.86rem;
    line-height: 1.65;
  }
  .steps-list li {
    margin-bottom: 0.2rem;
  }

  /* Kotak kesimpulan & alert */
  .summary-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 4px;
    padding: 1.25rem 1.4rem;
    font-size: 0.98rem;
    line-height: 1.65;
    color: var(--ink);
    margin-bottom: 1.25rem;
  }
  .section-desc {
    color: var(--ink-muted);
    font-size: 0.92rem;
    line-height: 1.55;
    margin-bottom: 1rem;
  }
  div[data-testid="stAlert"] {
    border-radius: 4px;
    border: 1px solid var(--border);
  }
  [data-testid="stFileUploaderDropzone"] {
    border-radius: 4px;
    background: var(--surface);
    border: 1px dashed var(--border-strong);
  }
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
if "amp_ketukan" not in st.session_state:
    # Amplitudo puncak tiap ketukan: {(gelas, ketukan): 0..1}.
    st.session_state["amp_ketukan"] = {}

# Status pengukuran dihitung dari file tersimpan (data_tabel.csv), bukan
# dari session state — supaya angkanya selalu sama dengan tabel yang
# tersimpan, walau Streamlit me-render header sebelum tombol di tab 1.
_df_status = muat_tabel()
_lengkap = int((_df_status[["f1 (Hz)", "f2 (Hz)", "f3 (Hz)"]] > 0).all(axis=1).sum())
_persen = int((_lengkap / 5) * 100)
_status_cls = "complete" if _lengkap == 5 else ""
_status_note = (
    '<div class="status-note">Semua gelas lengkap — tabel, grafik, dan kesimpulan sudah siap dilihat.</div>'
    if _lengkap == 5 else ""
)
st.markdown(f"""
<div class="page-header">
  <div class="page-header-top">
    <div>
      <p class="page-kicker">Dasar Fisika dan Eksperimen &middot; Osilasi dan Gelombang</p>
      <div class="page-title" role="heading" aria-level="1">Resonansi Gelas Air</div>
      <p class="page-subtitle">Analisis pengaruh variasi tinggi air terhadap frekuensi resonansi bunyi pada gelas kaca.</p>
    </div>
    <div class="status-block">
      <p class="status-label">Status Pengukuran</p>
      <p class="status-value {_status_cls}">{_lengkap} / 5 gelas lengkap</p>
      <div class="progress-track">
        <div class="progress-fill" style="width: {_persen}%;"></div>
      </div>
    </div>
  </div>
  {_status_note}
</div>
""", unsafe_allow_html=True)
if st.session_state.get("pesan_sukses"):
    st.success(st.session_state["pesan_sukses"])
    st.session_state["pesan_sukses"] = ""

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    # Cepat rambat bunyi tetap 343 m/s (udara 20 C, Giancoli 2014).
    # Bukan variabel yang diukur — hanya dipakai untuk lambda = v/f.
    v_bunyi = 343.0
    st.markdown(
        '<div class="sidebar-section">'
        '  <p class="sidebar-heading">'
        '    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '      <line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
        '      <line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>'
        '      <line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
        '      <line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>'
        '    </svg>'
        '    Pengaturan'
        '  </p>'
        '  <div class="param-card">'
        '    <p class="param-label">Cepat rambat bunyi di udara</p>'
        '    <p class="param-value">v = 343 m/s</p>'
        '    <p class="param-note">Konstanta tetap (udara 20 °C)</p>'
        '  </div>'
        '</div>'
        '<div class="sidebar-section">'
        '  <p class="sidebar-heading">'
        '    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '      <path d="M18 4H6l6 8-6 8h12"/>'
        '    </svg>'
        '    Rumus'
        '  </p>'
        '  <ul class="formula-list">'
        '    <li>f&#772; = (f&#8321; + f&#8322; + f&#8323;) / 3</li>'
        '    <li>T = 1 / f</li>'
        '    <li>&lambda; = v / f</li>'
        '  </ul>'
        '</div>'
        '<div class="sidebar-section">'
        '  <p class="sidebar-heading">'
        '    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '      <line x1="10" y1="6" x2="21" y2="6"/><line x1="10" y1="12" x2="21" y2="12"/><line x1="10" y1="18" x2="21" y2="18"/>'
        '      <path d="M4 6h1v4"/><path d="M4 10h2"/><path d="M6 18H4c0-1 2-2 2-3s-1-1.5-2-1"/>'
        '    </svg>'
        '    Alur Kerja'
        '  </p>'
        '  <ol class="steps-list">'
        '    <li>Upload rekaman WAV di tab 1</li>'
        '    <li>Periksa tabel hasil di tab 2</li>'
        '    <li>Amati grafik hubungan di tab 3</li>'
        '    <li>Tinjau kesimpulan di tab 4</li>'
        '    <li>Cek catatan riwayat di tab 5</li>'
        '  </ol>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown(
        '<div class="sidebar-section">'
        '  <p class="sidebar-heading">Zona Bahaya</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    if st.button("Reset Semua", key="reset_semua", use_container_width=True,
                 help="Menghapus tabel hasil, riwayat, dan amplitudo yang tersimpan."):
        st.session_state["minta_reset"] = True
        st.rerun()
    st.caption("Menghapus tabel, riwayat, dan amplitudo — perlu konfirmasi.")


@st.dialog("Reset semua data?")
def konfirmasi_reset():
    """Dialog konfirmasi reset: tampil hanya setelah tombol Reset Semua ditekan."""
    st.warning(
        "Tindakan ini akan menghapus **semua** data yang tersimpan:\n"
        "- Tabel hasil (f1, f2, f3, dan amplitudo semua gelas)\n"
        "- Riwayat entri di tab 5\n"
        "- Amplitudo ketukan yang tersimpan\n\n"
        "Data yang sudah dihapus **tidak bisa dikembalikan**. "
        "Unduh dulu CSV tabel dan riwayat kalau masih diperlukan."
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Ya, reset semua", type="primary", use_container_width=True):
            kosong = tabel_kosong()
            st.session_state["df_input"] = kosong
            st.session_state["tabel_version"] += 1
            st.session_state["hasil_rekaman"] = []
            st.session_state["amp_ketukan"] = {}
            st.session_state["hasil"] = []
            st.session_state["pesan_sukses"] = ""
            simpan_tabel(kosong)
            if FILE_RIWAYAT.exists():
                FILE_RIWAYAT.unlink()
            st.session_state["minta_reset"] = False
            st.rerun()
    with col2:
        if st.button("Batal", use_container_width=True):
            st.session_state["minta_reset"] = False
            st.rerun()


if st.session_state.get("minta_reset"):
    st.session_state["minta_reset"] = False
    konfirmasi_reset()

def masukkan_ke_tabel(rekaman, gelas, ketukan):
    """Masukkan satu hasil FFT ke tabel + riwayat.

    Dipakai insert satuan ("Masukkan ke tabel") dan insert sekaligus
    ("Masukkan semua ke tabel").
    """
    df = st.session_state["df_input"].copy()
    idx = df.index[df["Gelas"] == gelas][0]
    df.loc[idx, f"f{ketukan} (Hz)"] = round(rekaman["f_dom"])
    st.session_state["df_input"] = df
    st.session_state["tabel_version"] += 1
    # Simpan amplitudo puncak ketukan ini, lalu hitung ulang
    # "Amplitudo relatif" tiap gelas: rata-rata amplitudo
    # ketukannya dibagi amplitudo gelas terkeras (maks = 1,00).
    st.session_state["amp_ketukan"][(gelas, ketukan)] = rekaman["amp"]
    _amp_gelas = {}
    for _label, _ in GELAS:
        _vals = [v for (_g, _k), v in
                 st.session_state["amp_ketukan"].items()
                 if _g == _label]
        _amp_gelas[_label] = float(np.mean(_vals)) if _vals else 0.0
    _amp_max = max(_amp_gelas.values()) if _amp_gelas else 0.0
    for _label, _v in _amp_gelas.items():
        _i = df.index[df["Gelas"] == _label][0]
        df.loc[_i, "Amplitudo relatif"] = round(
            _v / _amp_max, 2) if _amp_max > 0 else 0.0
    st.session_state["df_input"] = df
    simpan_tabel(df)
    tambah_riwayat(rekaman["file"], gelas, ketukan, rekaman["f_dom"])


def tebak_gelas(nama_file):
    """Tebak gelas A-E dari nama file (misal gelas_A_kosong.wav -> A).

    Mengembalikan label gelas atau None bila tidak bisa ditebak.
    """
    n = nama_file.lower()
    for kata, label in [
        ("kosong", "A (kosong)"),
        ("seperempat", "B (1/4)"), ("1/4", "B (1/4)"), ("1_4", "B (1/4)"),
        ("setengah", "C (1/2)"), ("1/2", "C (1/2)"), ("1_2", "C (1/2)"),
        ("tigaperempat", "D (3/4)"), ("3/4", "D (3/4)"), ("3_4", "D (3/4)"),
        ("penuh", "E (penuh)"),
    ]:
        if kata in n:
            return label
    m = re.search(r"[_\-\s]([a-e])[_\-\s\.]", n) or \
        re.search(r"^([a-e])[_\-\s]", n)
    if m:
        return [label for label, _ in GELAS]["abcde".index(m.group(1))]
    return None


tab_audio, tab_input, tab_grafik, tab_kesimpulan, tab_riwayat = st.tabs([
    ":material/graphic_eq: 1. Upload Rekaman",
    ":material/table_chart: 2. Tabel Hasil",
    ":material/show_chart: 3. Grafik",
    ":material/description: 4. Kesimpulan",
    ":material/history: 5. Riwayat",
])

# ------------------------------------------------------------------ Tab 1: upload
with tab_audio:
    st.header("Upload Rekaman & Hasil FFT")
    st.markdown(
        '<p class="section-desc">Upload rekaman WAV, MP3, atau M4A ketukan gelas (rekam pakai HP, 2–3 detik, '
        'ruangan sepi, ketuk sekali pakai sendok). FFT mencari puncak spektrum sebagai '
        'frekuensi resonansi gelas tersebut. Upload 3 rekaman untuk tiap gelas '
        '(ketukan ke-1, ke-2, dan ke-3).</p>',
        unsafe_allow_html=True,
    )
    file_wavs = st.file_uploader(
        "Pilih file WAV / MP3 / M4A (dapat memilih beberapa file sekaligus)",
        type=["wav", "mp3", "m4a"], accept_multiple_files=True,
    )
    if file_wavs:
        hasil_baru = []
        for f in file_wavs:
            try:
                data_bytes = f.read()
                # Satu jalur baca untuk WAV/MP3/M4A: sinyal ternormalisasi,
                # sample rate, dan amplitudo puncak mentah (0..1) dari file
                # asli — supaya beda kerasnya ketukan antar gelas tetap
                # terlihat. Dipakai untuk "Amplitudo relatif".
                sinyal, sr, amp_puncak = baca_audio(data_bytes, f.name)
            except Exception as e:
                st.error(f"{f.name}: tidak bisa dibaca ({e}) — pakai WAV, MP3, atau M4A.")
                continue
            f_dom, frek, mag = analisis_fft(sinyal, sr)
            peringatan = periksa_kualitas(sinyal, sr, frek, mag, f_dom, amp_puncak)
            hasil_baru.append({
                "file": f.name, "f_dom": f_dom, "frekuensi": frek,
                "magnitudo": mag, "sinyal": sinyal, "sr": sr,
                "amp": amp_puncak, "peringatan": peringatan,
            })
        st.session_state["hasil_rekaman"] = hasil_baru

        df_rek = pd.DataFrame([{
            "File": r["file"],
            "f dominan (Hz)": round(r["f_dom"], 1),
            "T (ms)": round(1000 / r["f_dom"], 2),
            "λ (m)": round(v_bunyi / r["f_dom"], 2),
            "Amplitudo puncak": round(r["amp"], 2),
            "Kualitas": "Baik" if not r["peringatan"] else
                        "⚠ " + "; ".join(r["peringatan"]),
        } for r in hasil_baru])
        st.subheader("Hasil FFT tiap rekaman")
        st.dataframe(df_rek, use_container_width=True, hide_index=True)
        if any(r["peringatan"] for r in hasil_baru):
            _teks = "\n".join(
                f"- `{r['file']}`: " + "; ".join(r["peringatan"])
                for r in hasil_baru if r["peringatan"]
            )
            st.warning(
                "Ada rekaman yang bermasalah — sebaiknya rekam ulang "
                "sebelum dimasukkan ke tabel:\n" + _teks
            )

        # Pilih satu rekaman untuk dilihat grafiknya
        pilihan = st.selectbox(
            "Lihat grafik rekaman",
            [r["file"] for r in hasil_baru],
        )
        r = next(x for x in hasil_baru if x["file"] == pilihan)
        m1, m2, m3 = st.columns(3)
        m1.metric("f dominan", f"{r['f_dom']:.1f} Hz")
        m2.metric("Periode T", f"{1000 / r['f_dom']:.2f} ms")
        m3.metric("Panjang gelombang λ", f"{v_bunyi / r['f_dom']:.2f} m")

        t = np.arange(len(r["sinyal"])) / r["sr"]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.8), facecolor="#FFFFFF")
        m = t <= 0.05
        ax1.set_facecolor("#FFFFFF")
        ax1.plot(t[m] * 1000, r["sinyal"][m], color="#1E3A8A", linewidth=1.1)
        ax1.set_xlabel("Waktu (ms)", fontsize=9, color="#52525B")
        ax1.set_ylabel("Amplitudo", fontsize=9, color="#52525B")
        ax1.set_title(f"Bentuk gelombang — {r['file']} (50 ms pertama)",
                      fontsize=10, fontweight="bold", color="#18181B", loc="left", pad=8)
        ax1.grid(True, color="#E4E4E7", linewidth=0.7)
        ax1.spines[["top", "right"]].set_visible(False)
        ax1.spines[["left", "bottom"]].set_color("#D4D4D8")
        ax1.tick_params(colors="#52525B", labelsize=8.5)

        m2 = r["frekuensi"] <= 3000
        ax2.set_facecolor("#FFFFFF")
        ax2.plot(r["frekuensi"][m2], r["magnitudo"][m2] / np.max(r["magnitudo"][m2]),
                 color="#18181B", linewidth=1.1)
        ax2.axvline(r["f_dom"], color="#B91C1C", linestyle="--", linewidth=1.2,
                    label=f"Puncak {r['f_dom']:.0f} Hz")
        ax2.set_xlabel("Frekuensi (Hz)", fontsize=9, color="#52525B")
        ax2.set_ylabel("Magnitudo (dinormalisasi)", fontsize=9, color="#52525B")
        ax2.set_title("Spektrum FFT", fontsize=10, fontweight="bold",
                      color="#18181B", loc="left", pad=8)
        ax2.legend(frameon=False, fontsize=9)
        ax2.grid(True, color="#E4E4E7", linewidth=0.7)
        ax2.spines[["top", "right"]].set_visible(False)
        ax2.spines[["left", "bottom"]].set_color("#D4D4D8")
        ax2.tick_params(colors="#52525B", labelsize=8.5)
        plt.tight_layout(pad=1.6)
        st.pyplot(fig)
        plt.close(fig)

        # Penjelasan detail: rumus + cara dapat angka-angkanya,
        # format penyelesaian soal (Diketahui – Ditanya – Jawab).
        _n = len(r["sinyal"])
        _durasi = _n / r["sr"]
        _t_s = 1 / r["f_dom"]
        _t_ms = 1000 / r["f_dom"]
        _lam = v_bunyi / r["f_dom"]
        _mag_puncak = float(np.max(r["magnitudo"]))
        _koma = lambda x, d: f"{x:.{d}f}".replace(".", ",")
        with st.expander("Cara dapat hasilnya — detail perhitungan", expanded=False):
            st.markdown(
                "**Apa itu FFT?** FFT (Fast Fourier Transform) adalah cara "
                "cepat mengubah sinyal suara — yang berubah terhadap waktu "
                "— menjadi daftar frekuensi penyusunnya. Ibarat prisma "
                "yang memecah cahaya putih menjadi warna-warni, FFT "
                "memecah suara ketukan menjadi nada-nada, lalu kita ambil "
                "yang paling kuat sebagai frekuensi resonansi gelas."
            )
            st.markdown("**Langkah 1 — mendapatkan frekuensi (f) dari rekaman**")
            st.markdown(
                f"1. Baca file audio (WAV/MP3/M4A): sample rate {r['sr']:,} Hz, "
                f"{_n:,} sampel, durasi {_durasi:.2f} detik.\n"
                f"2. Kurangi rata-rata sinyal (hilangkan DC offset), lalu "
                f"kalikan dengan window Hann supaya ujung sinyal tidak "
                f"bocor ke spektrum.\n"
                f"3. FFT: sinyal waktu diubah menjadi spektrum frekuensi "
                f"(0–{r['sr'] // 2:,} Hz), lalu dicari puncak magnitude "
                f"terbesar pada rentang 100–3000 Hz.\n"
                f"4. Puncak spektrum ada di **{r['f_dom']:.1f} Hz** "
                f"(magnitude puncak {_mag_puncak:,.0f}). "
                f"Itulah frekuensi resonansi gelas ini, dipakai sebagai "
                f"f pada perhitungan di bawah."
            )
            st.markdown("**Langkah 2 — perhitungan**")
            st.markdown("**Diketahui:**")
            st.markdown(
                f"- Frekuensi dominan, f = **{_koma(r['f_dom'], 1)} Hz** "
                f"(dari puncak FFT)\n"
                f"- Cepat rambat bunyi di udara 20 °C, v = **343 m/s**\n"
                f"- Amplitudo puncak (nilai mutlak terbesar data asli "
                f"rekaman, sebelum normalisasi) = **{_koma(r['amp'], 2)}**"
            )
            st.markdown("**Ditanya:** periode (T) dan panjang gelombang (λ).")
            st.markdown("**Jawab:**")
            st.markdown("a. **Periode**")
            st.latex(r"T = \frac{1}{f}")
            st.latex(
                r"T = \frac{1}{" + _koma(r["f_dom"], 0) + r"}"
                r" = " + _koma(_t_s, 6) + r"\ \text{s}"
                r" = " + _koma(_t_ms, 2) + r"\ \text{ms}"
            )
            st.markdown(
                f"Jadi, T = **{_koma(_t_ms, 2)} ms** "
                f"(dari {_koma(_t_s, 6)} s × 1000)."
            )
            st.markdown("b. **Panjang gelombang**")
            st.latex(r"\lambda = \frac{v}{f}")
            st.latex(
                r"\lambda = \frac{343}{" + _koma(r["f_dom"], 0) + r"}"
                r" = " + _koma(_lam, 4) + r"\ \text{m}"
                r" \approx " + _koma(_lam, 2) + r"\ \text{m}"
            )
            st.markdown(f"Jadi, λ = **{_koma(_lam, 2)} m**.")
            st.markdown("c. **Amplitudo puncak**")
            st.markdown(
                f"Amplitudo puncak = **{_koma(r['amp'], 2)}** "
                f"(skala 0–1). Angka ini yang dipakai untuk kolom "
                f"Amplitudo relatif di tabel."
            )
            st.success(
                f"**Jadi, rekaman `{r['file']}` beresonansi pada "
                f"{_koma(r['f_dom'], 1)} Hz, dengan periode "
                f"{_koma(_t_ms, 2)} ms, panjang gelombang "
                f"{_koma(_lam, 2)} m, dan amplitudo puncak "
                f"{_koma(r['amp'], 2)}.**"
            )

        st.divider()
        st.subheader("Masukkan hasil ke tabel")
        col1, col2, col3 = st.columns([2, 1.2, 1.2], vertical_alignment="bottom")
        with col1:
            gelas_pilih = st.selectbox(
                "Rekaman ini gelas apa?",
                [label for label, _ in GELAS],
            )
        with col2:
            ketukan = st.selectbox(
                "Ketukan ke-berapa?", [1, 2, 3],
                help="Tiap gelas diketuk 3 kali: f1, f2, f3.",
            )
        with col3:
            if st.button("Masukkan ke tabel", type="primary", use_container_width=True):
                masukkan_ke_tabel(r, gelas_pilih, ketukan)
                st.session_state["pesan_sukses"] = (
                    f"{r['file']} -> {gelas_pilih}, f{ketukan} = "
                    f"{r['f_dom']:.0f} Hz. Tersimpan otomatis — lihat di tab "
                    f"**2. Tabel Hasil** dan **5. Riwayat**."
                )
                st.rerun()

        st.divider()
        st.subheader("Masukkan semua sekaligus")
        st.markdown(
            '<p class="section-desc">Semua rekaman di atas dimasukkan ke tabel '
            'sekaligus dengan satu tombol. Gelas ditebak otomatis dari nama '
            'file (misal gelas_A_kosong.wav → gelas A, gelas_C_setengah.wav '
            '→ gelas C); ketukan diisi berurutan 1, 2, 3 untuk tiap gelas. '
            'Periksa dan koreksi dulu sebelum menekan tombol.</p>',
            unsafe_allow_html=True,
        )
        _labels = [label for label, _ in GELAS]
        _hitung = {}
        _bulk = []
        for _i, _r in enumerate(hasil_baru):
            _tebak = tebak_gelas(_r["file"])
            if _tebak is None:
                _tebak = _labels[_i % len(_labels)]
            _hitung[_tebak] = _hitung.get(_tebak, 0) + 1
            _ket_default = ((_hitung[_tebak] - 1) % 3) + 1
            _c1, _c2, _c3 = st.columns([3, 2, 1.4], vertical_alignment="center")
            with _c1:
                _tanda = f" — ⚠ { _r['peringatan'][0]}" if _r["peringatan"] else ""
                st.markdown(f"`{_r['file']}` — **{_r['f_dom']:.0f} Hz**{_tanda}")
            with _c2:
                _g = st.selectbox(
                    "Gelas", _labels,
                    index=_labels.index(_tebak),
                    key=f"bulk_gelas_{_i}_{_r['file']}",
                    label_visibility="collapsed",
                )
            with _c3:
                _k = st.selectbox(
                    "Ketukan", [1, 2, 3],
                    index=_ket_default - 1,
                    key=f"bulk_ketukan_{_i}_{_r['file']}",
                    label_visibility="collapsed",
                )
            _bulk.append((_r, _g, _k))
        if st.button("Masukkan semua ke tabel", type="primary", use_container_width=True):
            for _r, _g, _k in _bulk:
                masukkan_ke_tabel(_r, _g, _k)
            st.session_state["pesan_sukses"] = (
                f"{len(_bulk)} rekaman dimasukkan ke tabel sekaligus. "
                f"Tersimpan otomatis — lihat di tab **2. Tabel Hasil** dan **5. Riwayat**."
            )
            st.rerun()
    else:
        st.info(
            "Belum ada rekaman. Upload file WAV, MP3, atau M4A terlebih dahulu — "
            "tanpa rekaman, tidak ada frekuensi yang dihitung."
        )

# ------------------------------------------------------------------ Tab 2: tabel
with tab_input:
    head_l, head_r = st.columns([4, 1], vertical_alignment="bottom")
    with head_l:
        st.header("Tabel Hasil")
        st.markdown(
            '<p class="section-desc">Tabel ini terisi dari hasil upload rekaman di tab 1, '
            'atau bisa diisi dan dikoreksi langsung di sini. Kolom <strong>f rata-rata</strong>, '
            '<strong>T</strong>, dan <strong>&lambda;</strong> dihitung otomatis.</p>',
            unsafe_allow_html=True,
        )
    with head_r:
        if st.button("Kosongkan tabel", use_container_width=True):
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
        hide_index=True,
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
    st.caption("Tabel tersimpan otomatis di `data_tabel.csv` — tetap aman saat "
               "Streamlit dimulai ulang atau browser dimuat ulang.")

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
                  max(hasil, key=lambda r: r["f_rata"])["gelas"], delta_color="off")
        c3.metric("f terendah", f"{min(r['f_rata'] for r in hasil):.1f} Hz",
                  min(hasil, key=lambda r: r["f_rata"])["gelas"], delta_color="off")
        df_hasil = pd.DataFrame(hasil)[[
            "gelas", "tinggi_cm", "f1", "f2", "f3",
            "f_rata", "T_ms", "lambda_m",
        ]]
        df_hasil.columns = [
            "Gelas", "Tinggi air (cm)", "f1 (Hz)", "f2 (Hz)", "f3 (Hz)",
            "f rata-rata (Hz)", "T (ms)", "λ (m)",
        ]
        # Bulatkan nilainya langsung (bukan hanya format tampilan),
        # supaya T dan λ tidak tampil sebagai float panjang.
        df_hasil["f rata-rata (Hz)"] = df_hasil["f rata-rata (Hz)"].round(1)
        df_hasil["T (ms)"] = df_hasil["T (ms)"].round(2)
        df_hasil["λ (m)"] = df_hasil["λ (m)"].round(2)
        st.subheader("Tabel Hasil (Tabel 6.1 / 6.2 laporan)")
        st.dataframe(
            df_hasil.style.format({
                "f rata-rata (Hz)": "{:.1f}", "T (ms)": "{:.2f}", "λ (m)": "{:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        csv = df_hasil.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh tabel hasil (CSV)",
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
    st.header("Grafik")
    hasil = st.session_state.get("hasil", [])
    if not hasil:
        st.info("Isi dulu data di tab **1. Upload Rekaman** atau **2. Tabel Hasil**.")
    else:
        tinggi = [r["tinggi_cm"] for r in hasil]
        f_rata = [r["f_rata"] for r in hasil]
        periode_ms = [r["T_ms"] for r in hasil]
        lam = [r["lambda_m"] for r in hasil]
        label = [r["gelas"] for r in hasil]

        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.subheader("Frekuensi vs Tinggi Air (Gambar 7.1)")
            fig, ax = plt.subplots(figsize=(7, 4.3), facecolor="#FFFFFF")
            ax.set_facecolor("#FFFFFF")
            ax.plot(tinggi, f_rata, marker="o", linewidth=2, markersize=6.5,
                    color="#1E3A8A", markerfacecolor="#FFFFFF", markeredgecolor="#1E3A8A",
                    markeredgewidth=2)
            for x, y, s in zip(tinggi, f_rata, label):
                ax.annotate(f"{y:.0f} Hz", (x, y), textcoords="offset points",
                            xytext=(0, 9), ha="center", fontsize=8.5,
                            fontweight="bold", color="#18181B")
            ax.set_xlabel("Tinggi air (cm)", fontsize=9, color="#52525B")
            ax.set_ylabel("Frekuensi rata-rata (Hz)", fontsize=9, color="#52525B")
            ax.grid(True, color="#E4E4E7", linewidth=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#D4D4D8")
            ax.tick_params(colors="#52525B", labelsize=8.5)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Periode vs Tinggi Air")
            fig, ax = plt.subplots(figsize=(7, 4.3), facecolor="#FFFFFF")
            ax.set_facecolor("#FFFFFF")
            ax.plot(tinggi, periode_ms, marker="s", linewidth=2, markersize=6,
                    color="#991B1B", markerfacecolor="#FFFFFF", markeredgecolor="#991B1B",
                    markeredgewidth=2)
            ax.set_xlabel("Tinggi air (cm)", fontsize=9, color="#52525B")
            ax.set_ylabel("Periode T (ms)", fontsize=9, color="#52525B")
            ax.grid(True, color="#E4E4E7", linewidth=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#D4D4D8")
            ax.tick_params(colors="#52525B", labelsize=8.5)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with col2:
            st.subheader("Panjang Gelombang vs Tinggi Air")
            fig, ax = plt.subplots(figsize=(7, 4.3), facecolor="#FFFFFF")
            ax.set_facecolor("#FFFFFF")
            ax.plot(tinggi, lam, marker="^", linewidth=2, markersize=6.5,
                    color="#334155", markerfacecolor="#FFFFFF", markeredgecolor="#334155",
                    markeredgewidth=2)
            ax.set_xlabel("Tinggi air (cm)", fontsize=9, color="#52525B")
            ax.set_ylabel("Panjang gelombang λ (m)", fontsize=9, color="#52525B")
            ax.grid(True, color="#E4E4E7", linewidth=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#D4D4D8")
            ax.tick_params(colors="#52525B", labelsize=8.5)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Ilustrasi Tinggi Air Gelas")
            fig, ax = plt.subplots(figsize=(7, 4.3), facecolor="#FFFFFF")
            ax.set_facecolor("#FFFFFF")
            ax.set_xlim(0, len(hasil))
            ax.set_ylim(-0.35, 1.15)
            ax.axis("off")
            for i, r in enumerate(hasil):
                h = (r["tinggi_cm"] / max(tinggi)) * 0.92 if max(tinggi) else 0
                if h > 0:
                    ax.add_patch(plt.Rectangle((i + 0.18, 0), 0.64, h,
                                               facecolor="#DBEAFE", edgecolor="none"))
                    ax.plot([i + 0.18, i + 0.82], [h, h], color="#1E3A8A", linewidth=1.2)
                ax.add_patch(plt.Rectangle((i + 0.18, 0), 0.64, 1.0,
                                           fill=False, edgecolor="#18181B", linewidth=1.6))
                ax.text(i + 0.5, -0.09, f"{r['gelas']}\n{r['f_rata']:.0f} Hz",
                        ha="center", va="top", fontsize=8.8, color="#18181B",
                        fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

# ------------------------------------------------------------------ Tab 4: kesimpulan
with tab_kesimpulan:
    st.header("Kesimpulan")
    hasil = st.session_state.get("hasil", [])
    if not hasil:
        st.info("Isi dulu data dari rekaman di tab **1. Upload Rekaman**.")
    else:
        st.markdown(f'<div class="summary-box">{simpulkan(hasil)}</div>',
                    unsafe_allow_html=True)
        tertinggi = max(hasil, key=lambda r: r["f_rata"])
        terendah = min(hasil, key=lambda r: r["f_rata"])
        k1, k2, k3 = st.columns(3)
        k1.metric(
            "Frekuensi tertinggi",
            f"{tertinggi['f_rata']:.1f} Hz",
            f"{tertinggi['gelas']} · T={tertinggi['T_ms']:.2f} ms · λ={tertinggi['lambda_m']:.2f} m",
            delta_color="off",
        )
        k2.metric(
            "Frekuensi terendah",
            f"{terendah['f_rata']:.1f} Hz",
            f"{terendah['gelas']} · T={terendah['T_ms']:.2f} ms · λ={terendah['lambda_m']:.2f} m",
            delta_color="off",
        )
        k3.metric("Cepat rambat bunyi", f"{v_bunyi:.0f} m/s", "Udara 20 °C", delta_color="off")
        st.caption(
            "Teks di atas bisa disalin ke Bab 10 Kesimpulan laporan, "
            "lalu sesuaikan dengan angka hasil pengukuran kelompok."
        )

# ------------------------------------------------------------------ Tab 5: riwayat
with tab_riwayat:
    st.header("Riwayat")
    st.markdown(
        '<p class="section-desc">Semua entri yang dimasukkan lewat tab 1 tercatat di sini, '
        'lengkap dengan waktu, nama file, gelas, ketukan, dan frekuensinya. '
        'Riwayat tersimpan di <code>riwayat.csv</code> dan tidak ikut terhapus saat '
        'tabel dikosongkan.</p>',
        unsafe_allow_html=True,
    )
    df_riwayat = muat_riwayat()
    if df_riwayat.empty:
        st.info("Belum ada riwayat. Upload rekaman di tab 1 dan tekan "
                "\"Masukkan ke tabel\" — entri pertama akan muncul di sini.")
    else:
        st.dataframe(
            df_riwayat.sort_values("Waktu", ascending=False),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(f"Total {len(df_riwayat)} entri tersimpan.")
        csv_riw = df_riwayat.to_csv(index=False).encode("utf-8")
        col_a, col_b, _ = st.columns([1.4, 1.2, 3])
        with col_a:
            st.download_button(
                "Unduh riwayat (CSV)",
                data=csv_riw, file_name="riwayat_resonansi_gelas.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_b:
            if st.button("Hapus riwayat", use_container_width=True):
                if FILE_RIWAYAT.exists():
                    FILE_RIWAYAT.unlink()
                st.rerun()
