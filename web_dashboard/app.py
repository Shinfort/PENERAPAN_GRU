"""
Aplikasi Web Dashboard Analisis Data Kotor & Prediksi Kedatangan Kapal (Deep Learning GRU)
Pelabuhan Aceh Singkil — Terintegrasi Langsung dengan Data Trip Singkil 2025.xlsx
Selaras dengan Rumusan Masalah (1-3) & Batasan Masalah (1-3) Skripsi.
"""

import os
import sys
import io
import json
import tempfile
import subprocess
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from gru_pipeline import load_and_audit_dirty_excel, predict_eta_gru

# ==============================================================================
# 1. KONFIGURASI HALAMAN & GAYA UI
# ==============================================================================
st.set_page_config(
    page_title="Dashboard Prediksi Kapal Aceh Singkil (GRU)",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    /* Paksa tema terang (Putih & Biru Tua) agar teks selalu kontras meskipun browser memakai Dark Mode */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewBlockContainer"],
    [data-testid="stHeader"],
    section.main {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
        border-right: 1px solid #E2E8F0;
    }
    [data-testid="stSidebar"] * {
        color: #0F172A !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF !important;
        border: 1px dashed #94A3B8 !important;
        color: #0F172A !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button * {
        background-color: #1E3A8A !important;
        color: #FFFFFF !important;
    }
    h1, h2, h3, h4, h5, h6, p, li, div.stMarkdown,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p {
        color: #0F172A;
    }
    /* Pastikan pill/chip multiselect & input dropdown selalu kontras */
    [data-baseweb="tag"] {
        background-color: #1E3A8A !important;
        color: #FFFFFF !important;
    }
    [data-baseweb="tag"] span,
    [data-baseweb="tag"] svg,
    [data-baseweb="tag"] * {
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }
    [data-baseweb="select"] > div,
    [data-baseweb="popover"],
    ul[role="listbox"],
    ul[role="listbox"] li {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    .main-header {
        font-size: 26px;
        font-weight: 700;
        color: #1E3A8A !important;
        margin-bottom: 4px;
    }
    .sub-header {
        font-size: 14px;
        color: #334155 !important;
        margin-bottom: 18px;
    }
    .info-banner {
        background-color: #EFF6FF !important;
        border-left: 5px solid #1E3A8A !important;
        color: #0F172A !important;
        padding: 14px 18px;
        border-radius: 6px;
        margin-bottom: 14px;
        line-height: 1.6;
    }
    .info-banner b, .info-banner strong {
        color: #1E3A8A !important;
    }
    .info-banner code {
        background-color: #DBEAFE !important;
        color: #1E3A8A !important;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 600;
    }
    [data-testid="stMetric"] {
        background-color: #F8FAFC !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px;
        padding: 12px 14px;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] * {
        color: #334155 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        color: #1E3A8A !important;
    }
    /* Perbaikan warna tabel statis & expander */
    table, [data-testid="stTable"] table {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-collapse: collapse !important;
        width: 100%;
    }
    table th, table th *,
    [data-testid="stTable"] th, [data-testid="stTable"] th * {
        background-color: #1E3A8A !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    table th, [data-testid="stTable"] th {
        border: 1px solid #CBD5E1 !important;
        padding: 8px 12px !important;
    }
    table td, table td *,
    [data-testid="stTable"] td, [data-testid="stTable"] td * {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    table td, [data-testid="stTable"] td {
        border: 1px solid #E2E8F0 !important;
        padding: 8px 12px !important;
    }
    [data-testid="stExpander"] {
        background-color: #F8FAFC !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px;
    }
    .stTabs [data-baseweb="tab-list"] {
        background-color: #F8FAFC !important;
        border-bottom: 1px solid #CBD5E1 !important;
        padding: 4px 6px 0 6px;
        border-radius: 6px 6px 0 0;
    }
    .stTabs [data-baseweb="tab"] {
        color: #334155 !important;
        font-weight: 600 !important;
    }
    .stTabs [aria-selected="true"] {
        color: #1E3A8A !important;
        border-bottom: 3px solid #1E3A8A !important;
        background-color: #FFFFFF !important;
    }
    .stButton > button,
    [data-testid="stDownloadButton"] > button {
        background-color: #1E3A8A !important;
        color: #FFFFFF !important;
        font-weight: 600;
        border-radius: 6px;
        border: none;
    }
    .stButton > button:hover,
    [data-testid="stDownloadButton"] > button:hover {
        background-color: #1E40AF !important;
        color: #FFFFFF !important;
    }
    .stButton > button *,
    [data-testid="stDownloadButton"] > button * {
        color: #FFFFFF !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

DEFAULT_EXCEL = os.path.join(BASE_DIR, "data", "raw", "Data Trip Singkil 2025.xlsx")
FALLBACK_EXCEL = os.path.join(os.path.dirname(BASE_DIR), "Data Trip Singkil 2025.xlsx")
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "gru_singkil_weights.npz")
META_PATH = os.path.join(BASE_DIR, "models", "gru_singkil_meta.json")
PRED_CSV_PATH = os.path.join(BASE_DIR, "data", "processed", "hasil_prediksi_gru.csv")
HIST_CSV_PATH = os.path.join(BASE_DIR, "data", "processed", "training_history.csv")

# ==============================================================================
# 2. FUNGSI PEMUATAN DATA & MODEL (CACHED)
# ==============================================================================
@st.cache_data
def process_excel_bytes(file_bytes: bytes):
    return load_and_audit_dirty_excel(io.BytesIO(file_bytes))


@st.cache_data
def process_excel_path(path: str):
    return load_and_audit_dirty_excel(path)


def load_gru_artifacts():
    if not (os.path.exists(WEIGHTS_PATH) and os.path.exists(META_PATH)):
        return None, None, None, None
    weights = {k: v for k, v in np.load(WEIGHTS_PATH).items()}
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    pred_df = pd.read_csv(PRED_CSV_PATH) if os.path.exists(PRED_CSV_PATH) else None
    hist_df = pd.read_csv(HIST_CSV_PATH) if os.path.exists(HIST_CSV_PATH) else None
    return weights, meta, pred_df, hist_df


def find_torch_python():
    candidates = [
        r"C:\Python312\python.exe",
        sys.executable,
    ]
    for exe in candidates:
        if os.path.exists(exe):
            try:
                res = subprocess.run(
                    [exe, "-c", "import torch; print('ok')"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if res.returncode == 0 and "ok" in res.stdout:
                    return exe
            except Exception:
                continue
    return None


def fmt_jam_menit(hours_val: float) -> str:
    h = int(hours_val)
    m = int(round((hours_val - h) * 60))
    if m == 60:
        h += 1
        m = 0
    return f"{h} Jam {m} Menit"


def df_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """Konversi kolom bertipe objek campuran Excel (time/datetime/str) agar aman ditampilkan Arrow/Streamlit."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            out[col] = out[col].apply(lambda x: "" if pd.isna(x) else str(x))
    return out


def style_plotly(fig):
    """Terapkan tema putih bersih dengan font hitam/biru tua agar grafik selalu jelas terbaca."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", size=12),
        title_font=dict(color="#1E3A8A", size=15),
        legend=dict(font=dict(color="#0F172A"), bgcolor="rgba(255,255,255,0.9)"),
        xaxis=dict(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"), title_font=dict(color="#0F172A")),
        yaxis=dict(gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"), title_font=dict(color="#0F172A")),
    )
    return fig


def render_dataframe_light(df: pd.DataFrame):
    """Tampilkan DataFrame dengan penataan warna teks hitam/biru tua dan latar putih bersih."""
    clean_df = df_for_display(df)
    st.dataframe(clean_df, width="stretch")


# ==============================================================================
# 3. SIDEBAR: SUMBER DATA KOTOR & NAVIGASI SESUAI RUMUSAN MASALAH
# ==============================================================================
with st.sidebar:
    st.markdown("### **Sistem Analisis & Prediksi Kedatangan Kapal (Model GRU)**")
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "📂 Unggah Data Excel Kotor (.xlsx)",
        type=["xlsx"],
        help="Unggah file operasional kapal (misalnya Data Trip Singkil 2025.xlsx). Jika belum diunggah, website tetap kosong.",
    )

    uploaded_bytes = None
    bundle = None
    if uploaded_file is not None:
        uploaded_bytes = uploaded_file.getvalue()
        bundle = process_excel_bytes(uploaded_bytes)
        st.success(f"Sumber Aktif:\n**{uploaded_file.name}**")
    else:
        st.warning("Belum ada file Excel (.xlsx) yang diunggah. Website dalam kondisi kosong.")

    st.markdown("---")

    menu = st.radio(
        "Navigasi Modul Skripsi:",
        [
            "1. Audit Data Kotor & Preprocessing",
            "2. Pola & Karakteristik Data (RM 1)",
            "3. Model GRU & Prediksi ETA (RM 2)",
            "4. Evaluasi Akurasi & Ekspor (RM 3)",
            "5. Penjelasan Skripsi, Website & Glosarium",
        ],
        index=0,
    )

    st.markdown("---")
    with st.expander("📌 Batasan Masalah Penelitian", expanded=True):
        st.markdown(
            "1. **Objek Data:** Data historis kedatangan kapal Pelabuhan Aceh Singkil.\n"
            "2. **Metode:** Dibatasi khusus pada arsitektur **Gated Recurrent Unit (GRU)**.\n"
            "3. **Periode & Skala:** Dibatasi pada rentang data tercatat & skala pencatatan harian/bulanan."
        )

if bundle is not None:
    audit = bundle["audit"]
    df_nontrip = bundle["df_nontrip"]
    df_trips = bundle["df_trips"]
    df_tanpa_jam = bundle["df_tanpa_jam"]
    df_dengan_jam = bundle["df_dengan_jam"]
    weights, meta, pred_df, hist_df = load_gru_artifacts()
else:
    audit = None
    df_nontrip = None
    df_trips = None
    df_tanpa_jam = None
    df_dengan_jam = None
    weights, meta, pred_df, hist_df = None, None, None, None

def render_empty_excel_state(module_title: str, subtitle: str):
    st.markdown(f'<div class="main-header">{module_title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-header">{subtitle}</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="info-banner">
        <b>📭 Belum Ada File Excel yang Diunggah</b><br>
        Saat ini halaman masih kosong karena belum ada file Excel (<code>.xlsx</code>) yang dimasukkan.<br><br>
        Silakan unggah file Excel operasional kapal (misalnya <code>Data Trip Singkil 2025.xlsx</code>) melalui tombol
        <b>Upload</b> pada panel <b>Unggah Data Excel Kotor (.xlsx)</b> di sidebar sebelah kiri untuk memproses data.<br>
        <i>Anda tetap dapat membuka menu <b>5. Penjelasan Skripsi, Website &amp; Glosarium</b> kapan saja tanpa mengunggah file.</i>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# MODUL 1: AUDIT DATA KOTOR & PIPELINE PEMBERSIHAN
# ==============================================================================
if menu == "1. Audit Data Kotor & Preprocessing":
    if bundle is None:
        render_empty_excel_state(
            "🧹 Audit Data Kotor & Pipeline Pra-Pemrosesan",
            "Pemrosesan otomatis file Excel mentah (pemisahan catatan non-trip, audit jam berangkat/tiba kosong, dan pembagian dua kelompok analisis)",
        )
    else:
        st.markdown('<div class="main-header">🧹 Audit Data Kotor & Pipeline Pra-Pemrosesan</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-header">Pemrosesan otomatis file Excel mentah (pemisahan catatan non-trip, audit jam berangkat/tiba kosong, dan pembagian dua kelompok analisis)</div>',
            unsafe_allow_html=True,
        )

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Baris Non-Kosong Excel", f"{audit['total_non_empty']:,}")
        c2.metric("Baris Non-Trip (Dibuang)", f"{audit['nontrip_rows']:,}", help="Baris tanya-jawab wawancara di bawah tabel Excel")
        c3.metric("Total Record Trip", f"{audit['total_trips']:,}", help=f"Periode {audit['date_min_all']} s.d. {audit['date_max_all']}")
        c4.metric("Trip Tanpa Jam", f"{audit['tanpa_jam_rows']:,}", help="Analisis frekuensi & rute saja (Jan–Apr 2025)")
        c5.metric("Trip Dengan Jam Valid", f"{audit['valid_timed_rows']:,}", help=f"Siap pemodelan GRU ({audit['date_min_valid']} s.d. {audit['date_max_valid']})")

        st.markdown(
            f"""
            <div class="info-banner">
            <b>Ringkasan Deteksi Struktur Excel:</b> Sheet terdeteksi = <code>{audit['sheet_name']}</code> |
            Baris header otomatis = <b>baris ke-{audit['header_row']}</b> |
            Outlier durasi (&lt; 0,5 jam atau &gt; 30 jam) = <b>{audit['outlier_rows']} baris</b>.
            Sesuai rancangan penelitian, <b>{audit['total_trips']:,} record trip</b> dipecah menjadi dua kelompok analisis:
            <b>{audit['tanpa_jam_rows']:,} trip tanpa jam</b> dan <b>{audit['valid_timed_rows']:,} trip dengan jam lengkap</b> (untuk pelatihan &amp; prediksi model GRU).
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Visualisasi Funnel Data Cleaning dengan warna kontras tegas
        funnel_df = pd.DataFrame({
            "Tahap": [
                "1. Total Baris Mentah (Non-Kosong)",
                "2. Record Trip Operasional (Bulan Valid)",
                "3a. Kelompok Tanpa Jam (Analisa Frekuensi)",
                "3b. Kelompok Dengan Jam Valid (Pemodelan GRU)",
            ],
            "Jumlah Baris": [
                audit["total_non_empty"],
                audit["total_trips"],
                audit["tanpa_jam_rows"],
                audit["valid_timed_rows"],
            ],
            "Warna": [
                "Total Mentah",
                "Total Trip",
                "Tanpa Jam",
                "Dengan Jam Valid",
            ],
        })
        fig_funnel = px.bar(
            funnel_df,
            x="Jumlah Baris",
            y="Tahap",
            orientation="h",
            text="Jumlah Baris",
            color="Warna",
            color_discrete_map={
                "Total Mentah": "#1E3A8A",
                "Total Trip": "#2563EB",
                "Tanpa Jam": "#D97706",
                "Dengan Jam Valid": "#059669",
            },
            title="Alur Audit & Pemisahan Data Kotor Excel",
        )
        fig_funnel.update_layout(yaxis=dict(autorange="reversed"), showlegend=False, height=340)
        fig_funnel.update_traces(textposition="outside")
        st.plotly_chart(style_plotly(fig_funnel), width="stretch")

        t1, t2, t3, t4 = st.tabs([
            f"✅ Data Dengan Jam Valid ({len(df_dengan_jam)})",
            f"⚠️ Data Tanpa Jam ({len(df_tanpa_jam)})",
            f"🗑️ Baris Non-Trip / Kotor ({len(df_nontrip)})",
            "📄 Data Mentah Excel",
        ])

        with t1:
            cols_show = [c for c in ["BULAN", "DAY", "TANGGAL", "KAPAL", "LINTASAN", "TRIP", "JAM BERANGKAT", "JAM TIBA", "DURASI_JAM", "KETERANGAN"] if c in df_dengan_jam.columns]
            render_dataframe_light(df_dengan_jam[cols_show])
            st.download_button(
                "📥 Unduh Data Dengan Jam Valid (CSV)",
                df_dengan_jam[cols_show].to_csv(index=False).encode("utf-8"),
                file_name="data_trip_dengan_jam_valid.csv",
                mime="text/csv",
            )
        with t2:
            cols_nt = [c for c in ["BULAN", "DAY", "TANGGAL", "KAPAL", "LINTASAN", "TRIP", "JAM BERANGKAT", "JAM TIBA", "KETERANGAN"] if c in df_tanpa_jam.columns]
            render_dataframe_light(df_tanpa_jam[cols_nt])
        with t3:
            st.caption("Baris wawancara/catatan di bagian bawah file Excel yang otomatis dipisahkan agar tidak merusak data time series.")
            render_dataframe_light(df_nontrip)
        with t4:
            render_dataframe_light(bundle["raw_df"].head(100))

# ==============================================================================
# MODUL 2: POLA & KARAKTERISTIK DATA HISTORIS (RUMUSAN MASALAH 1)
# ==============================================================================
elif menu == "2. Pola & Karakteristik Data (RM 1)":
    if bundle is None:
        render_empty_excel_state(
            "📊 Pola & Karakteristik Data Historis Kedatangan Kapal",
            "Menjawab Rumusan Masalah 1 — Analisis seluruh trip (terbagi menjadi Kelompok Tanpa Jam & Kelompok Dengan Jam Lengkap)",
        )
    else:
        st.markdown('<div class="main-header">📊 Pola & Karakteristik Data Historis Kedatangan Kapal</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-header">Menjawab Rumusan Masalah 1 — Analisis seluruh trip (terbagi menjadi Kelompok Tanpa Jam & Kelompok Dengan Jam Lengkap)</div>',
            unsafe_allow_html=True,
        )

        # Filter Batasan Masalah 3: Skala Waktu & Rentang Tanggal
        col_flt1, col_flt2, col_flt3 = st.columns([1.2, 1.4, 1.4])
        with col_flt1:
            skala_waktu = st.selectbox("Skala Agregasi Waktu (Batasan 3):", ["Bulanan", "Harian"])
        with col_flt2:
            min_d = df_trips["TANGGAL_DT"].min().date()
            max_d = df_trips["TANGGAL_DT"].max().date()
            date_range = st.date_input("Filter Rentang Tanggal:", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        with col_flt3:
            pilih_kapal_rm1 = st.multiselect(
                "Filter Armada Kapal:",
                options=sorted(df_trips["KAPAL"].unique()),
                default=sorted(df_trips["KAPAL"].unique()),
            )

        if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
            d_start, d_end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        else:
            d_start, d_end = pd.Timestamp(min_d), pd.Timestamp(max_d)

        f_all = df_trips[(df_trips["TANGGAL_DT"] >= d_start) & (df_trips["TANGGAL_DT"] <= d_end) & (df_trips["KAPAL"].isin(pilih_kapal_rm1))].copy()
        f_no_time = f_all[f_all["STATUS_DATA"] == "Tanpa Jam Berangkat/Tiba"].copy()
        f_timed = df_dengan_jam[(df_dengan_jam["TANGGAL_DT"] >= d_start) & (df_dengan_jam["TANGGAL_DT"] <= d_end) & (df_dengan_jam["KAPAL"].isin(pilih_kapal_rm1))].copy()

        tab_all, tab_notime, tab_timed = st.tabs([
            f"🌐 Semua Trip & Kelengkapan ({len(f_all)})",
            f"⚠️ Kelompok Tanpa Jam ({len(f_no_time)})",
            f"✅ Kelompok Dengan Jam Lengkap ({len(f_timed)})",
        ])

        # --- TAB A: SEMUA TRIP (PERBANDINGAN ADA JAM VS TANPA JAM) ---
        with tab_all:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Trip Terfilter", f"{len(f_all):,}")
            k2.metric("Kelompok Dengan Jam", f"{len(f_timed):,}")
            k3.metric("Kelompok Tanpa Jam", f"{len(f_no_time):,}")
            k4.metric("Jumlah Lintasan Aktif", f"{f_all['LINTASAN'].nunique()} Rute")

            if skala_waktu == "Bulanan":
                f_all["PERIODE"] = f_all["TANGGAL_DT"].dt.to_period("M").astype(str)
            else:
                f_all["PERIODE"] = f_all["TANGGAL_DT"].dt.strftime("%Y-%m-%d")

            grp_period = f_all.groupby(["PERIODE", "STATUS_DATA"]).size().reset_index(name="Jumlah Trip")
            fig_period = px.bar(
                grp_period,
                x="PERIODE",
                y="Jumlah Trip",
                color="STATUS_DATA",
                barmode="stack",
                color_discrete_map={
                    "Dengan Jam Lengkap (Valid)": "#2563EB",
                    "Tanpa Jam Berangkat/Tiba": "#D97706",
                },
                title=f"Distribusi Jumlah Trip per Skala {skala_waktu} (Dengan Jam vs Tanpa Jam)",
            )
            fig_period.update_layout(height=390)
            st.plotly_chart(style_plotly(fig_period), width="stretch")

            c_left, c_right = st.columns(2)
            with c_left:
                grp_ship = f_all.groupby(["KAPAL", "STATUS_DATA"]).size().reset_index(name="Jumlah Trip")
                fig_s = px.bar(
                    grp_ship, x="KAPAL", y="Jumlah Trip", color="STATUS_DATA", barmode="group",
                    color_discrete_map={"Dengan Jam Lengkap (Valid)": "#2563EB", "Tanpa Jam Berangkat/Tiba": "#D97706"},
                    title="Perbandingan Jumlah Trip per Kapal",
                )
                st.plotly_chart(style_plotly(fig_s), width="stretch")
            with c_right:
                grp_r = f_all.groupby(["LINTASAN", "STATUS_DATA"]).size().reset_index(name="Jumlah Trip")
                fig_r = px.bar(
                    grp_r, x="Jumlah Trip", y="LINTASAN", color="STATUS_DATA", orientation="h", barmode="stack",
                    color_discrete_map={"Dengan Jam Lengkap (Valid)": "#2563EB", "Tanpa Jam Berangkat/Tiba": "#D97706"},
                    title="Frekuensi Trip pada 12 Lintasan Pelayaran",
                )
                fig_r.update_layout(yaxis=dict(categoryorder="total ascending"))
                st.plotly_chart(style_plotly(fig_r), width="stretch")

        # --- TAB B: KELOMPOK TANPA JAM ---
        with tab_notime:
            st.info("Kelompok ini berisi trip yang tercatat pada periode tanpa informasi jam berangkat/tiba (khususnya Januari–April 2025), sehingga dianalisis dari sisi frekuensi armada, rute, dan periode saja.")
            if len(f_no_time) > 0:
                col_nt1, col_nt2 = st.columns(2)
                with col_nt1:
                    nt_ship = f_no_time.groupby("KAPAL").agg(Total_Trip=("KAPAL", "count")).reset_index()
                    st.subheader("Frekuensi Armada (Tanpa Jam)")
                    render_dataframe_light(nt_ship)
                with col_nt2:
                    nt_route = f_no_time.groupby("LINTASAN").agg(Total_Trip=("LINTASAN", "count")).reset_index().sort_values("Total_Trip", ascending=False)
                    st.subheader("Frekuensi Lintasan (Tanpa Jam)")
                    render_dataframe_light(nt_route)
            else:
                st.warning("Tidak ada data tanpa jam pada rentang tanggal terpilih.")

        # --- TAB C: KELOMPOK DENGAN JAM LENGKAP ---
        with tab_timed:
            if len(f_timed) > 0:
                col_t1, col_t2 = st.columns(2)
                with col_t1:
                    stat_kapal = f_timed.groupby("KAPAL")["DURASI_JAM"].agg(
                        Total_Trip="count",
                        Min_Jam="min",
                        Rata_Jam="mean",
                        Maks_Jam="max",
                        Std_Jam="std",
                    ).round(2).reset_index()
                    st.subheader("Karakteristik Durasi per Kapal (Jam)")
                    render_dataframe_light(stat_kapal)

                with col_t2:
                    stat_lintasan = f_timed.groupby("LINTASAN")["DURASI_JAM"].agg(
                        Total_Trip="count",
                        Min_Jam="min",
                        Rata_Jam="mean",
                        Maks_Jam="max",
                    ).round(2).reset_index().sort_values("Total_Trip", ascending=False)
                    st.subheader("Karakteristik Durasi 12 Lintasan (Jam)")
                    render_dataframe_light(stat_lintasan)

                col_g1, col_g2 = st.columns(2)
                with col_g1:
                    fig_hist_jb = px.histogram(
                        f_timed, x="JB_H", nbins=24,
                        labels={"JB_H": "Jam Keberangkatan (WIB)", "count": "Frekuensi"},
                        title="Distribusi Jam Keberangkatan Kapal (00.00 – 24.00 WIB)",
                        color_discrete_sequence=["#0284C7"],
                    )
                    st.plotly_chart(style_plotly(fig_hist_jb), width="stretch")

                with col_g2:
                    gangguan_rows = []
                    normal_mean = f_timed[f_timed["ADA_GANGGUAN"] == 0]["DURASI_JAM"].mean()
                    gangguan_rows.append({"Kondisi": "Operasional Normal", "Jumlah Trip": int((f_timed["ADA_GANGGUAN"] == 0).sum()), "Rata-Rata Durasi (Jam)": round(normal_mean, 2)})
                    for col_g, lbl in [("CUACA_BURUK", "Cuaca Buruk"), ("INAPORTNET", "Gangguan Inaportnet"), ("SPB", "Kendala SPB"), ("MUATAN", "Pemaksimalan Muatan")]:
                        sub_g = f_timed[f_timed[col_g] == 1]
                        if len(sub_g) > 0:
                            gangguan_rows.append({"Kondisi": lbl, "Jumlah Trip": len(sub_g), "Rata-Rata Durasi (Jam)": round(sub_g["DURASI_JAM"].mean(), 2)})
                    gdf = pd.DataFrame(gangguan_rows)
                    fig_g = px.bar(
                        gdf, x="Kondisi", y="Rata-Rata Durasi (Jam)", text="Rata-Rata Durasi (Jam)",
                        color="Kondisi",
                        color_discrete_sequence=["#2563EB", "#DC2626", "#EA580C", "#D97706", "#059669"],
                        title="Perbandingan Rata-Rata Durasi: Normal vs Kondisi Keterangan/Gangguan",
                    )
                    fig_g.update_layout(showlegend=False)
                    st.plotly_chart(style_plotly(fig_g), width="stretch")
            else:
                st.warning("Tidak ada data dengan jam lengkap pada rentang tanggal terpilih.")

# ==============================================================================
# MODUL 3: MODEL GRU & SIMULASI PREDIKSI ETA (RUMUSAN MASALAH 2)
# ==============================================================================
elif menu == "3. Model GRU & Prediksi ETA (RM 2)":
    if bundle is None:
        render_empty_excel_state(
            "🧠 Perancangan, Pelatihan & Simulasi Model GRU",
            "Menjawab Rumusan Masalah 2 — Penerapan Gated Recurrent Unit (GRU) pada Kelompok Data Dengan Jam Lengkap",
        )
    else:
        st.markdown('<div class="main-header">🧠 Perancangan, Pelatihan & Simulasi Model GRU</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-header">Menjawab Rumusan Masalah 2 — Penerapan Gated Recurrent Unit (GRU) pada Kelompok Data Dengan Jam Lengkap</div>',
            unsafe_allow_html=True,
        )

        col_arch, col_train = st.columns([1.2, 1])
        with col_arch:
            st.subheader("Konfigurasi Arsitektur & Hyperparameter GRU")
            if meta:
                st.table(pd.DataFrame([
                    {"Parameter": "Arsitektur Jaringan", "Nilai": meta["architecture"]},
                    {"Parameter": "Panjang Sekuens (Time Steps)", "Nilai": f"{meta['sequence_length']} trip berturut-turut"},
                    {"Parameter": "Dimensi Fitur Input (Setelah One-Hot & MinMax)", "Nilai": f"{meta['input_dim']} fitur"},
                    {"Parameter": "Pembagian Data Kronologis", "Nilai": f"80% Latih/Val ({meta['train_sub_count']}+{meta['val_sub_count']}) | 20% Uji ({meta['test_count']})"},
                    {"Parameter": "Epoch / Batch Size / Optimizer / Loss", "Nilai": f"{meta['epochs']} Epochs | Batch {meta['batch_size']} | {meta['optimizer']} | {meta['loss_function']}"},
                ]))

        with col_train:
            st.subheader("Latih Model GRU dari Dataset Aktif")
            p_hidden = st.selectbox("Hidden Units GRU:", [32, 64, 128], index=1)
            p_epochs = st.slider("Jumlah Epoch:", min_value=30, max_value=150, value=100, step=10)
            p_batch = st.selectbox("Batch Size:", [16, 32, 64], index=1)

            if st.button("⚙️ Latih Ulang Model GRU Sekarang"):
                torch_py = find_torch_python()
                if torch_py is None:
                    st.error("Lingkungan Python dengan PyTorch tidak ditemukan untuk pelatihan ulang.")
                else:
                    with st.spinner("Sedang membersihkan data Excel, menormalisasi X & y, dan melatih model GRU..."):
                        tmp_path = None
                        try:
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tfp:
                                tfp.write(uploaded_bytes)
                                tmp_path = tfp.name
                            train_script = os.path.join(BASE_DIR, "train_gru.py")
                            proc = subprocess.run(
                                [torch_py, train_script, "--excel", tmp_path, "--hidden", str(p_hidden), "--epochs", str(p_epochs), "--batch", str(p_batch)],
                                capture_output=True,
                                text=True,
                                timeout=120,
                            )
                            if proc.returncode == 0:
                                st.success("Model GRU berhasil dilatih ulang dan bobot diperbarui!")
                                st.rerun()
                            else:
                                st.error(f"Gagal melatih model:\n{proc.stderr}")
                        finally:
                            if tmp_path and os.path.exists(tmp_path):
                                os.remove(tmp_path)

        st.markdown("---")
        st.subheader("🚀 Simulasi Prediksi Kedatangan Kapal (ETA Real-Time dengan Model GRU)")

        if weights is None or meta is None:
            st.warning("Bobot model GRU belum ditemukan. Silakan klik tombol 'Latih Ulang Model GRU Sekarang' di atas.")
        elif len(df_dengan_jam) == 0:
            st.warning("Dataset yang diunggah tidak memiliki trip dengan jam berangkat & tiba yang valid.")
        else:
            col_in, col_out = st.columns([1, 1.1])
            with col_in:
                kapal_list = sorted(df_dengan_jam["KAPAL"].unique())
                sel_kapal = st.selectbox("1. Pilih Armada Kapal:", kapal_list)

                lint_for_ship = sorted(df_dengan_jam[df_dengan_jam["KAPAL"] == sel_kapal]["LINTASAN"].unique())
                if not lint_for_ship:
                    lint_for_ship = sorted(df_dengan_jam["LINTASAN"].unique())
                sel_lintasan = st.selectbox("2. Pilih Lintasan / Rute Pelayaran:", lint_for_ship)

                c_dt, c_tm = st.columns(2)
                with c_dt:
                    sel_tgl = st.date_input("3. Tanggal Berangkat:", datetime(2025, 12, 31).date())
                with c_tm:
                    sel_jam = st.time_input("4. Jam Berangkat (WIB):", datetime.strptime("08:00", "%H:%M").time())

                gangguan_pilihan = st.multiselect(
                    "5. Kondisi Operasional / Keterangan (Opsional):",
                    ["Cuaca Buruk", "Gangguan Inaportnet", "Kendala SPB", "Pemaksimalan Muatan"],
                    default=[],
                )
                btn_pred = st.button("🔮 Hitung Prediksi ETA (Inferensi GRU Nyata)")

            with col_out:
                if btn_pred:
                    g_flags = {
                        "cuaca": "Cuaca Buruk" in gangguan_pilihan,
                        "inaportnet": "Gangguan Inaportnet" in gangguan_pilihan,
                        "spb": "Kendala SPB" in gangguan_pilihan,
                        "muatan": "Pemaksimalan Muatan" in gangguan_pilihan,
                    }
                    res = predict_eta_gru(df_dengan_jam, weights, meta, sel_kapal, sel_lintasan, sel_tgl, sel_jam, g_flags)
                    hist_route = df_dengan_jam[df_dengan_jam["LINTASAN"] == sel_lintasan]["DURASI_JAM"]
                    mean_hist = float(hist_route.mean()) if len(hist_route) else res["durasi_jam"]

                    st.success("✅ Inferensi Model GRU Berhasil!")
                    m1, m2 = st.columns(2)
                    m1.metric("Estimasi Durasi Pelayaran", fmt_jam_menit(res["durasi_jam"]), delta=f"{res['durasi_jam']:.2f} Jam")
                    m2.metric("Perkiraan Waktu Tiba (ETA)", res["waktu_tiba"].strftime("%H:%M WIB"), delta=res["waktu_tiba"].strftime("%d %b %Y"))

                    st.markdown(
                        f"""
                        <div class="info-banner">
                        <b>Rincian Inferensi Real-Time:</b><br>
                        • <b>Kapal &amp; Lintasan:</b> <code>{sel_kapal}</code> | <code>{sel_lintasan}</code><br>
                        • <b>Berangkat:</b> <code>{res['waktu_berangkat'].strftime('%d-%m-%Y pukul %H:%M WIB')}</code><br>
                        • <b>Perkiraan Tiba (ETA):</b> <code>{res['waktu_tiba'].strftime('%d-%m-%Y pukul %H:%M WIB')}</code><br>
                        • <b>Rata-Rata Historis Rute Ini:</b> <code>{mean_hist:.2f} Jam</code> ({len(hist_route)} trip tercatat)<br>
                        • <b>Mesin Inferensi:</b> Forward-pass bobot GRU terlatih (<code>{meta['architecture']}</code>)
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("Pilih kapal, lintasan, jadwal keberangkatan, dan kondisi operasional lalu klik tombol **Hitung Prediksi ETA**.")

# ==============================================================================
# MODUL 4: EVALUASI KINERJA MODEL & EKSPOR (RUMUSAN MASALAH 3)
# ==============================================================================
elif menu == "4. Evaluasi Akurasi & Ekspor (RM 3)":
    if bundle is None:
        render_empty_excel_state(
            "📈 Evaluasi Kinerja & Akurasi Model GRU",
            "Menjawab Rumusan Masalah 3 — Pengujian kuantitatif pada 20% Data Uji (Unseen Test Set) menggunakan MAE, RMSE, dan MAPE",
        )
    else:
        st.markdown('<div class="main-header">📈 Evaluasi Kinerja & Akurasi Model GRU</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-header">Menjawab Rumusan Masalah 3 — Pengujian kuantitatif pada 20% Data Uji (Unseen Test Set) menggunakan MAE, RMSE, dan MAPE</div>',
            unsafe_allow_html=True,
        )

        if meta is None or pred_df is None:
            st.warning("Hasil evaluasi belum tersedia. Silakan latih model GRU terlebih dahulu pada Menu 3.")
        else:
            met = meta["metrics"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("MAE (Mean Absolute Error)", f"{met['mae']:.4f} Jam", delta=f"± {met['mae_minutes']} Menit")
            k2.metric("RMSE (Root Mean Squared Error)", f"{met['rmse']:.4f} Jam")
            k3.metric("MAPE (Mean Absolute % Error)", f"{met['mape']:.2f}%", delta=f"Akurasi {100 - met['mape']:.2f}%")
            k4.metric("Koefisien Determinasi (R²)", f"{met['r2']:.4f}", delta=f"n_test = {meta['test_count']} trip")

            st.markdown("---")
            c_p1, c_p2 = st.columns(2)
            with c_p1:
                if hist_df is not None:
                    fig_loss = go.Figure()
                    fig_loss.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["train_loss"], mode="lines", name="Training Loss (MSE)", line=dict(color="#1D4ED8", width=2)))
                    fig_loss.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_loss"], mode="lines", name="Validation Loss (MSE)", line=dict(color="#EA580C", width=2)))
                    fig_loss.add_vline(x=meta["best_epoch"], line_dash="dash", line_color="#059669", annotation_text=f"Best Epoch: {meta['best_epoch']}")
                    fig_loss.update_layout(title="Kurva Konvergensi MSE Loss Training vs Validation", xaxis_title="Epoch", yaxis_title="Loss (MSE)", height=380)
                    st.plotly_chart(style_plotly(fig_loss), width="stretch")

            with c_p2:
                fig_ap = go.Figure()
                fig_ap.add_trace(go.Scatter(y=pred_df["durasi_aktual_jam"], mode="lines+markers", name="Durasi Aktual (Jam)", line=dict(color="#1D4ED8", width=2)))
                fig_ap.add_trace(go.Scatter(y=pred_df["durasi_prediksi_jam"], mode="lines+markers", name="Prediksi GRU (Jam)", line=dict(color="#DC2626", width=2, dash="dot")))
                fig_ap.update_layout(title=f"Perbandingan Aktual vs Prediksi (20% Data Uji, n={len(pred_df)})", xaxis_title="Urutan Trip Uji", yaxis_title="Durasi (Jam)", height=380)
                st.plotly_chart(style_plotly(fig_ap), width="stretch")

            c_p3, c_p4 = st.columns(2)
            with c_p3:
                fig_sc = px.scatter(
                    pred_df, x="durasi_aktual_jam", y="durasi_prediksi_jam", color="kapal",
                    labels={"durasi_aktual_jam": "Durasi Aktual (Jam)", "durasi_prediksi_jam": "Durasi Prediksi GRU (Jam)"},
                    title="Scatter Plot Aktual vs Prediksi Terhadap Garis Ideal (y = x)",
                )
                mn = min(pred_df["durasi_aktual_jam"].min(), pred_df["durasi_prediksi_jam"].min())
                mx = max(pred_df["durasi_aktual_jam"].max(), pred_df["durasi_prediksi_jam"].max())
                fig_sc.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", name="Garis Ideal (y=x)", line=dict(color="black", dash="dash")))
                fig_sc.update_layout(height=380)
                st.plotly_chart(style_plotly(fig_sc), width="stretch")

            with c_p4:
                fig_res = px.histogram(
                    pred_df, x="error_jam", nbins=25,
                    labels={"error_jam": "Residual Error (Aktual - Prediksi, Jam)"},
                    title="Distribusi Residual Error Data Uji",
                    color_discrete_sequence=["#059669"],
                )
                fig_res.add_vline(x=0, line_dash="dash", line_color="red")
                fig_res.update_layout(height=380)
                st.plotly_chart(style_plotly(fig_res), width="stretch")

            st.subheader("Rekap Error Evaluasi per Lintasan (Data Uji)")
            eval_route = pred_df.groupby("lintasan").agg(
                Jumlah_Uji=("durasi_aktual_jam", "count"),
                MAE_Jam=("abs_error_jam", "mean"),
                MAPE_Persen=("ape_persen", "mean"),
                Rata_Aktual=("durasi_aktual_jam", "mean"),
                Rata_Prediksi=("durasi_prediksi_jam", "mean"),
            ).round(2).reset_index()
            render_dataframe_light(eval_route)

            st.subheader("Tabel Riwayat Hasil Uji & Ekspor Laporan")
            cf1, cf2 = st.columns(2)
            with cf1:
                f_kapal = st.multiselect("Filter Kapal:", options=sorted(pred_df["kapal"].unique()), default=sorted(pred_df["kapal"].unique()))
            with cf2:
                f_lint = st.multiselect("Filter Lintasan:", options=sorted(pred_df["lintasan"].unique()), default=sorted(pred_df["lintasan"].unique()))

            filtered = pred_df[pred_df["kapal"].isin(f_kapal) & pred_df["lintasan"].isin(f_lint)]
            render_dataframe_light(filtered)

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "📥 Unduh Laporan Evaluasi (CSV)",
                    filtered.to_csv(index=False).encode("utf-8"),
                    file_name="evaluasi_prediksi_gru_singkil.csv",
                    mime="text/csv",
                )
            with dl2:
                buf = io.BytesIO()
                with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                    filtered.to_excel(writer, index=False, sheet_name="Hasil_Uji_GRU")
                    eval_route.to_excel(writer, index=False, sheet_name="Rekap_Per_Lintasan")
                st.download_button(
                    "📥 Unduh Laporan Evaluasi (Excel .xlsx)",
                    buf.getvalue(),
                    file_name="evaluasi_prediksi_gru_singkil.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

# ==============================================================================
# MODUL 5: PENJELASAN SKRIPSI, WEBSITE & GLOSARIUM ISTILAH SINGKAT
# ==============================================================================
elif menu == "5. Penjelasan Skripsi, Website & Glosarium":
    st.markdown('<div class="main-header">📘 Penjelasan Skripsi, Panduan Website &amp; Glosarium Istilah</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Gambaran umum penelitian skripsi, cara kerja setiap modul pada website ini, serta arti singkatan dan istilah teknis yang digunakan</div>',
        unsafe_allow_html=True,
    )

    st.subheader("1. Tentang Penelitian Skripsi")
    st.markdown(
        """
        <div class="info-banner">
        <b>Judul Skripsi:</b> <i>Penerapan Model Gated Recurrent Unit (GRU) untuk Prediksi Kedatangan Kapal di Pelabuhan Aceh Singkil</i><br><br>
        Skripsi ini meneliti pola pelayaran historis kapal penyeberangan di Pelabuhan Aceh Singkil serta membangun model
        <b>Deep Learning</b> berbasis <b>Gated Recurrent Unit (GRU)</b> untuk memperkirakan durasi pelayaran dan perkiraan
        waktu tiba kapal (<b>ETA</b>) agar dapat mendukung perencanaan jadwal tambatan dermaga (<i>berth planning</i>) secara lebih teratur.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_rm, col_bm = st.columns(2)
    with col_rm:
        st.markdown("#### Rumusan Masalah Penelitian")
        st.markdown(
            "1. **RM 1:** Bagaimana pola dan karakteristik data historis kedatangan kapal di Pelabuhan Aceh Singkil pada periode dan skala waktu penelitian?\n"
            "2. **RM 2:** Bagaimana merancang, melatih, dan menerapkan model **Gated Recurrent Unit (GRU)** untuk memprediksi kedatangan kapal di Pelabuhan Aceh Singkil?\n"
            "3. **RM 3:** Seberapa akurat kinerja model GRU dalam memprediksi kedatangan kapal berdasarkan metrik **MAE**, **RMSE**, dan **MAPE**?"
        )
    with col_bm:
        st.markdown("#### Batasan Masalah Penelitian")
        st.markdown(
            "1. **Data:** Menggunakan data historis perjalanan kapal yang beroperasi di Pelabuhan Aceh Singkil.\n"
            "2. **Metode:** Metode prediksi dibatasi khusus pada arsitektur **Gated Recurrent Unit (GRU)**.\n"
            "3. **Periode & Skala:** Dibatasi pada rentang waktu pencatatan tahun 2025 dengan skala pencatatan harian dan bulanan."
        )

    st.markdown("---")
    st.subheader("2. Cara Kerja & Penjelasan Modul Website (1 s.d. 4)")
    st.table(pd.DataFrame([
        {
            "Modul Website": "1. Audit Data Kotor & Preprocessing",
            "Fungsi Utama": "Membaca berkas Excel mentah yang diunggah pengguna (header otomatis di baris ke-5), membuang baris catatan wawancara (non-trip), memisahkan trip tanpa jam vs trip dengan jam valid, serta mendeteksi outlier durasi (< 0,5 atau > 30 jam).",
        },
        {
            "Modul Website": "2. Pola & Karakteristik Data (RM 1)",
            "Fungsi Utama": "Menjawab RM 1 melalui filter skala waktu (Bulanan/Harian), rentang tanggal, dan armada kapal untuk melihat perbandingan trip tanpa jam vs lengkap, karakteristik 3 kapal & 12 lintasan, jam keberangkatan, serta dampak gangguan.",
        },
        {
            "Modul Website": "3. Model GRU & Prediksi ETA (RM 2)",
            "Fungsi Utama": "Menjawab RM 2 dengan menampilkan arsitektur GRU, menyediakan tombol pelatihan ulang model langsung dari Excel yang diunggah, serta formulir simulasi ETA real-time berdasarkan kapal, lintasan, tanggal, jam berangkat, dan kondisi gangguan.",
        },
        {
            "Modul Website": "4. Evaluasi Akurasi & Ekspor (RM 3)",
            "Fungsi Utama": "Menjawab RM 3 melalui metrik MAE, RMSE, MAPE, R², kurva konvergensi MSE loss, grafik perbandingan aktual vs prediksi, distribusi residual error, tabel evaluasi 12 lintasan, dan ekspor laporan CSV/Excel.",
        },
    ]))

    st.markdown("---")
    st.subheader("3. Penjelasan Kata Singkat & Istilah pada Website")
    glosarium_df = pd.DataFrame([
        {"Kata Singkat / Istilah": "GRU", "Kepanjangan / Arti": "Gated Recurrent Unit", "Penjelasan Sederhana": "Arsitektur jaringan saraf tiruan (Deep Learning) untuk mengolah data berurutan waktu (time series) dengan dua gerbang utama: Update Gate dan Reset Gate."},
        {"Kata Singkat / Istilah": "ETA", "Kepanjangan / Arti": "Estimated Time of Arrival", "Penjelasan Sederhana": "Perkiraan waktu tiba kapal di pelabuhan tujuan (dihitung dari jam berangkat ditambah prediksi durasi pelayaran dalam format WIB)."},
        {"Kata Singkat / Istilah": "WIB", "Kepanjangan / Arti": "Waktu Indonesia Barat", "Penjelasan Sederhana": "Zona waktu standar (UTC+7) yang digunakan pada seluruh jam keberangkatan dan estimasi waktu tiba di Pelabuhan Aceh Singkil."},
        {"Kata Singkat / Istilah": "RM 1 / RM 2 / RM 3", "Kepanjangan / Arti": "Rumusan Masalah 1, 2, dan 3", "Penjelasan Sederhana": "Penanda modul website agar setiap menu langsung menjawab pertanyaan penelitian pada Bab I skripsi."},
        {"Kata Singkat / Istilah": "MAE", "Kepanjangan / Arti": "Mean Absolute Error", "Penjelasan Sederhana": "Rata-rata selisih kesalahan absolut antara durasi aktual kapal dan hasil prediksi GRU (dalam satuan jam atau menit). Makin kecil makin akurat."},
        {"Kata Singkat / Istilah": "RMSE", "Kepanjangan / Arti": "Root Mean Squared Error", "Penjelasan Sederhana": "Akar rata-rata kuadrat kesalahan prediksi; lebih sensitif terhadap kesalahan prediksi yang besar (ekstrem)."},
        {"Kata Singkat / Istilah": "MAPE", "Kepanjangan / Arti": "Mean Absolute Percentage Error", "Penjelasan Sederhana": "Rata-rata persentase kesalahan prediksi terhadap durasi aktual (%). Nilai < 10% dikategorikan sangat akurat."},
        {"Kata Singkat / Istilah": "MSE", "Kepanjangan / Arti": "Mean Squared Error", "Penjelasan Sederhana": "Fungsi kerugian (loss function) yang diminimalkan selama proses pelatihan model GRU."},
        {"Kata Singkat / Istilah": "R²", "Kepanjangan / Arti": "Koefisien Determinasi (R-Squared)", "Penjelasan Sederhana": "Ukuran seberapa besar variasi data aktual yang mampu dijelaskan model (mendekati 1,0 berarti sangat cocok)."},
        {"Kata Singkat / Istilah": "KMP", "Kepanjangan / Arti": "Kapal Motor Penyeberangan", "Penjelasan Sederhana": "Jenis kapal feri penumpang/kendaraan yang melayani lintasan Aceh Singkil (contoh: KMP. Aceh Hebat 1, KMP. Aceh Hebat 3, KMP. Teluk Sinabang)."},
        {"Kata Singkat / Istilah": "SPB", "Kepanjangan / Arti": "Surat Persetujuan Berlayar", "Penjelasan Sederhana": "Dokumen izin resmi dari otoritas pelabuhan/syahbandar sebelum kapal diperbolehkan bertolak berlayar."},
        {"Kata Singkat / Istilah": "Inaportnet", "Kepanjangan / Arti": "Indonesia Port Network", "Penjelasan Sederhana": "Sistem layanan elektronik kepelabuhanan Kementerian Perhubungan untuk pengurusan administrasi kapal dan perizinan berlayar."},
        {"Kata Singkat / Istilah": "Epoch & Batch Size", "Kepanjangan / Arti": "Siklus Pelatihan & Ukuran Kelompok", "Penjelasan Sederhana": "Epoch adalah 1 kali putaran belajar penuh atas seluruh data latih; Batch Size adalah jumlah sampel data yang diproses dalam satu langkah pembaruan bobot."},
        {"Kata Singkat / Istilah": "Hidden Units", "Kepanjangan / Arti": "Unit Tersembunyi GRU", "Penjelasan Sederhana": "Jumlah neuron memori internal pada lapisan GRU (misalnya 32, 64, atau 128) yang bertugas menangkap pola urutan waktu."},
        {"Kata Singkat / Istilah": "seq_len (Time Steps)", "Kepanjangan / Arti": "Sequence Length / Panjang Jendela Urutan", "Penjelasan Sederhana": "Banyaknya perjalanan berurutan sebelumnya (misal 5 trip terakhir) yang dibaca GRU untuk memprediksi perjalanan target."},
        {"Kata Singkat / Istilah": "Min-Max Scaling", "Kepanjangan / Arti": "Normalisasi Skala [0, 1]", "Penjelasan Sederhana": "Teknik penyamaan skala fitur numerik dan target ke rentang 0 sampai 1 agar pelatihan model GRU stabil dan cepat konvergen."},
        {"Kata Singkat / Istilah": "One-Hot Encoding", "Kepanjangan / Arti": "Pengkodean Kategori Biner (0/1)", "Penjelasan Sederhana": "Konversi nama kapal (3 armada) dan lintasan (12 rute) menjadi kolom angka 0 dan 1 agar dapat diproses jaringan saraf tiruan."},
        {"Kata Singkat / Istilah": "Non-Trip & NaN", "Kepanjangan / Arti": "Baris Bukan Perjalanan & Nilai Kosong", "Penjelasan Sederhana": "Non-Trip adalah baris catatan wawancara di bawah Excel yang bukan data jadwal; NaN (Not a Number) menandakan sel jam berangkat/tiba kosong."},
        {"Kata Singkat / Istilah": "Outlier", "Kepanjangan / Arti": "Data Pencilan / Tidak Wajar", "Penjelasan Sederhana": "Catatan durasi pelayaran yang tidak masuk akal (kurang dari 0,5 jam atau lebih dari 30 jam) akibat kesalahan input."},
        {"Kata Singkat / Istilah": "Unseen Test Set (n_test)", "Kepanjangan / Arti": "Data Uji yang Belum Pernah Dilihat Model", "Penjelasan Sederhana": "20% data pelayaran paling akhir secara kronologis yang disimpan terpisah untuk menguji kejujuran akurasi model."},
        {"Kata Singkat / Istilah": "CSV & XLSX", "Kepanjangan / Arti": "Comma-Separated Values & Microsoft Excel", "Penjelasan Sederhana": "Format berkas unduhan laporan hasil audit serta hasil evaluasi uji model GRU."},
    ])
    st.table(glosarium_df)
