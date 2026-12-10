"""
Pipeline Pembersihan Data Kotor Excel & Mesin Inferensi/Pelatihan GRU
Proyek: Prediksi Kedatangan Kapal di Pelabuhan Aceh Singkil (Deep Learning GRU)
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

VALID_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

NUM_COLS = [
    "HARI_MINGGU", "BULAN_NUM", "HARI_BULAN", "IS_WEEKEND",
    "JB_H", "SIN_JAM", "COS_JAM",
    "ADA_GANGGUAN", "CUACA_BURUK", "INAPORTNET", "SPB", "MUATAN",
]


def to_hours(val):
    """Konversi objek waktu Excel atau string HH:MM[:SS] menjadi jam desimal [0..24)."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        # Serial fractional day Excel
        if 0.0 <= float(val) < 1.0:
            return float(val) * 24.0
        return np.nan
    if isinstance(val, str):
        parts = val.strip().split(":")
        if len(parts) >= 2:
            try:
                h = int(parts[0])
                m = int(parts[1])
                s = int(parts[2]) if len(parts) > 2 else 0
                return h + m / 60.0 + s / 3600.0
            except Exception:
                return np.nan
        return np.nan
    try:
        return val.hour + val.minute / 60.0 + getattr(val, "second", 0) / 3600.0
    except Exception:
        return np.nan


def detect_sheet_and_header(excel_source):
    """Deteksi otomatis sheet dan baris header yang memuat kolom BULAN, KAPAL, LINTASAN."""
    xl = pd.ExcelFile(excel_source)
    preferred_sheets = ["Sheet2"] + [s for s in xl.sheet_names if s != "Sheet2"]
    for sheet in preferred_sheets:
        preview = pd.read_excel(xl, sheet_name=sheet, header=None, nrows=15)
        for idx, row in preview.iterrows():
            vals = [str(v).strip().upper() for v in row.dropna().tolist()]
            if "KAPAL" in vals and "LINTASAN" in vals:
                return sheet, int(idx)
    return xl.sheet_names[0], 4


def load_and_audit_dirty_excel(excel_source):
    """
    Membaca file Excel mentah (kotor), memisahkan baris non-trip (catatan/wawancara),
    dan membagi data trip menjadi dua kelompok:
      1. Data Tanpa Jam Berangkat/Tiba (tidak lengkap)
      2. Data Dengan Jam Lengkap (siap analisis durasi & pemodelan GRU)
    """
    sheet_name, header_row = detect_sheet_and_header(excel_source)
    raw_df = pd.read_excel(excel_source, sheet_name=sheet_name, header=header_row)
    raw_df = raw_df.dropna(how="all").copy()
    raw_df.columns = [str(c).strip().upper() for c in raw_df.columns]
    raw_df = raw_df[[c for c in raw_df.columns if not c.startswith("UNNAMED")]]

    total_non_empty = len(raw_df)

    # Pisahkan baris non-trip (misal teks tanya-jawab di bagian bawah Excel)
    if "BULAN" in raw_df.columns:
        bulan_clean = raw_df["BULAN"].astype(str).str.strip()
        is_valid_month = bulan_clean.isin(VALID_MONTHS)
        # Cek juga apabila ada baris tanpa KAPAL/LINTASAN
        has_ship_route = raw_df["KAPAL"].notna() & raw_df["LINTASAN"].notna()
        is_trip_mask = is_valid_month & has_ship_route
    else:
        is_trip_mask = raw_df["KAPAL"].notna() & raw_df["LINTASAN"].notna()

    df_nontrip = raw_df[~is_trip_mask].copy().reset_index(drop=True)
    df_trips = raw_df[is_trip_mask].copy().reset_index(drop=True)

    # Normalisasi teks kapal & lintasan
    df_trips["KAPAL"] = df_trips["KAPAL"].astype(str).str.strip().str.upper()
    df_trips["LINTASAN"] = df_trips["LINTASAN"].astype(str).str.strip().str.upper()
    df_trips["BULAN"] = df_trips["BULAN"].astype(str).str.strip()
    df_trips["TANGGAL_DT"] = pd.to_datetime(df_trips["TANGGAL"], errors="coerce")

    df_trips["JB_H"] = df_trips["JAM BERANGKAT"].apply(to_hours) if "JAM BERANGKAT" in df_trips.columns else np.nan
    df_trips["JT_H"] = df_trips["JAM TIBA"].apply(to_hours) if "JAM TIBA" in df_trips.columns else np.nan

    has_time_mask = df_trips["JB_H"].notna() & df_trips["JT_H"].notna() & df_trips["TANGGAL_DT"].notna()
    df_tanpa_jam = df_trips[~has_time_mask].copy().reset_index(drop=True)
    df_dengan_jam = df_trips[has_time_mask].copy().reset_index(drop=True)

    # Hitung durasi aktual (mendukung pelayaran lintas tengah malam)
    df_dengan_jam["DURASI_JAM"] = np.where(
        df_dengan_jam["JT_H"] >= df_dengan_jam["JB_H"],
        df_dengan_jam["JT_H"] - df_dengan_jam["JB_H"],
        df_dengan_jam["JT_H"] + 24.0 - df_dengan_jam["JB_H"],
    )

    # Filter outlier durasi tidak wajar (< 0.5 jam atau > 30 jam)
    valid_dur_mask = (df_dengan_jam["DURASI_JAM"] >= 0.5) & (df_dengan_jam["DURASI_JAM"] <= 30.0)
    df_outlier = df_dengan_jam[~valid_dur_mask].copy().reset_index(drop=True)
    df_dengan_jam = df_dengan_jam[valid_dur_mask].copy()

    # Urutkan kronologis sesuai urutan waktu (time series)
    df_dengan_jam = df_dengan_jam.sort_values(["TANGGAL_DT", "JB_H"]).reset_index(drop=True)

    # Feature engineering untuk model & analisis gangguan
    df_dengan_jam["HARI_MINGGU"] = df_dengan_jam["TANGGAL_DT"].dt.day_of_week
    df_dengan_jam["BULAN_NUM"] = df_dengan_jam["TANGGAL_DT"].dt.month
    df_dengan_jam["HARI_BULAN"] = df_dengan_jam["TANGGAL_DT"].dt.day
    df_dengan_jam["IS_WEEKEND"] = (df_dengan_jam["HARI_MINGGU"] >= 5).astype(float)
    df_dengan_jam["SIN_JAM"] = np.sin(2 * np.pi * df_dengan_jam["JB_H"] / 24.0)
    df_dengan_jam["COS_JAM"] = np.cos(2 * np.pi * df_dengan_jam["JB_H"] / 24.0)

    ket = (
        df_dengan_jam["KETERANGAN"].fillna("").astype(str).str.lower()
        if "KETERANGAN" in df_dengan_jam.columns
        else pd.Series([""] * len(df_dengan_jam))
    )
    df_dengan_jam["ADA_GANGGUAN"] = (~ket.isin(["", "nan", "none"])).astype(float)
    df_dengan_jam["CUACA_BURUK"] = ket.str.contains("cuaca", na=False).astype(float)
    df_dengan_jam["INAPORTNET"] = ket.str.contains("inaportnet", na=False).astype(float)
    df_dengan_jam["SPB"] = ket.str.contains("spb", na=False).astype(float)
    df_dengan_jam["MUATAN"] = ket.str.contains("muatan", na=False).astype(float)

    df_trips["STATUS_DATA"] = np.where(
        has_time_mask,
        "Dengan Jam Lengkap (Valid)",
        "Tanpa Jam Berangkat/Tiba",
    )

    audit = {
        "sheet_name": sheet_name,
        "header_row": header_row + 1,
        "total_non_empty": int(total_non_empty),
        "nontrip_rows": int(len(df_nontrip)),
        "total_trips": int(len(df_trips)),
        "tanpa_jam_rows": int(len(df_tanpa_jam)),
        "outlier_rows": int(len(df_outlier)),
        "valid_timed_rows": int(len(df_dengan_jam)),
        "date_min_all": str(df_trips["TANGGAL_DT"].min().date()) if df_trips["TANGGAL_DT"].notna().any() else "-",
        "date_max_all": str(df_trips["TANGGAL_DT"].max().date()) if df_trips["TANGGAL_DT"].notna().any() else "-",
        "date_min_valid": str(df_dengan_jam["TANGGAL_DT"].min().date()) if len(df_dengan_jam) else "-",
        "date_max_valid": str(df_dengan_jam["TANGGAL_DT"].max().date()) if len(df_dengan_jam) else "-",
    }

    return {
        "audit": audit,
        "raw_df": raw_df,
        "df_nontrip": df_nontrip,
        "df_trips": df_trips,
        "df_tanpa_jam": df_tanpa_jam,
        "df_outlier": df_outlier,
        "df_dengan_jam": df_dengan_jam,
    }


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def numpy_gru_forward(X_seq, weights):
    """
    Forward pass matematis Gated Recurrent Unit (GRU) murni dengan NumPy
    mengikuti persamaan (2.1)-(2.4) / (3.1)-(3.4) naskah skripsi.
    """
    W_ih = weights["gru.weight_ih_l0"]
    W_hh = weights["gru.weight_hh_l0"]
    b_ih = weights["gru.bias_ih_l0"]
    b_hh = weights["gru.bias_hh_l0"]
    fc1_w = weights["fc1.weight"]
    fc1_b = weights["fc1.bias"]
    fc2_w = weights["fc2.weight"]
    fc2_b = weights["fc2.bias"]

    H = W_hh.shape[1]
    W_ir, W_iz, W_in = W_ih[:H], W_ih[H : 2 * H], W_ih[2 * H :]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H : 2 * H], W_hh[2 * H :]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H : 2 * H], b_ih[2 * H :]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H : 2 * H], b_hh[2 * H :]

    B, T, _ = X_seq.shape
    h = np.zeros((B, H), dtype=np.float32)
    for t in range(T):
        xt = X_seq[:, t, :]
        r_t = _sigmoid(xt @ W_ir.T + b_ir + h @ W_hr.T + b_hr)
        z_t = _sigmoid(xt @ W_iz.T + b_iz + h @ W_hz.T + b_hz)
        n_t = np.tanh(xt @ W_in.T + b_in + r_t * (h @ W_hn.T + b_hn))
        h = (1.0 - z_t) * n_t + z_t * h

    hidden_dense = np.maximum(0.0, h @ fc1_w.T + fc1_b)
    out = (hidden_dense @ fc2_w.T + fc2_b).squeeze(-1)
    return out


def encode_single_row(row_dict, meta):
    """Mengubah 1 record trip menjadi vektor fitur ternormalisasi sesuai scaler training."""
    kapal_cats = meta["kapal_categories"]
    lintasan_cats = meta["lintasan_categories"]

    kapal_vec = [1.0 if row_dict["KAPAL"] == c else 0.0 for c in kapal_cats]
    lint_vec = [1.0 if row_dict["LINTASAN"] == c else 0.0 for c in lintasan_cats]

    num_vals = np.array([float(row_dict[col]) for col in meta["num_cols"]], dtype=np.float32)
    num_min = np.array(meta["num_scaler_min"], dtype=np.float32)
    num_scale = np.array(meta["num_scaler_scale"], dtype=np.float32)
    num_scaled = num_vals * num_scale + num_min

    return np.concatenate([np.array(kapal_vec, dtype=np.float32), np.array(lint_vec, dtype=np.float32), num_scaled])


def predict_eta_gru(df_dengan_jam, weights, meta, kapal, lintasan, tgl_berangkat, jam_berangkat_time, gangguan_flags):
    """
    Membangun sequence historis [t-4 .. t] dari data historis terbaru + input keberangkatan baru,
    menjalankan inferensi model GRU nyata, lalu mengembalikan estimasi durasi & ETA (WIB).
    """
    seq_len = int(meta.get("sequence_length", 5))
    y_min = float(meta["y_scaler_min"][0])
    y_scale = float(meta["y_scaler_scale"][0])

    # Ambil (seq_len - 1) histori trip terakhir (prioritas pada kapal/lintasan terkait, atau ekor dataset)
    sub_ship = df_dengan_jam[df_dengan_jam["KAPAL"] == kapal]
    hist_df = sub_ship.tail(seq_len - 1) if len(sub_ship) >= (seq_len - 1) else df_dengan_jam.tail(seq_len - 1)

    window_rows = []
    for _, r in hist_df.iterrows():
        r_dict = r.to_dict()
        feat_vec = encode_single_row(r_dict, meta)
        y_scaled_prev = float(r["DURASI_JAM"]) * y_scale + y_min
        window_rows.append(np.concatenate([feat_vec, [y_scaled_prev]]))

    # Padding jika riwayat sangat sedikit
    while len(window_rows) < (seq_len - 1):
        if window_rows:
            window_rows.insert(0, window_rows[0].copy())
        else:
            window_rows.append(np.zeros(meta["input_dim"], dtype=np.float32))

    # Bangun fitur untuk trip target (timestep t, dengan durasi sebelumnya dimask = 0.0)
    dt = pd.Timestamp(tgl_berangkat)
    jb_h = jam_berangkat_time.hour + jam_berangkat_time.minute / 60.0
    ada_g = 1.0 if any(gangguan_flags.values()) else 0.0
    target_dict = {
        "KAPAL": kapal,
        "LINTASAN": lintasan,
        "HARI_MINGGU": dt.day_of_week,
        "BULAN_NUM": dt.month,
        "HARI_BULAN": dt.day,
        "IS_WEEKEND": 1.0 if dt.day_of_week >= 5 else 0.0,
        "JB_H": jb_h,
        "SIN_JAM": np.sin(2 * np.pi * jb_h / 24.0),
        "COS_JAM": np.cos(2 * np.pi * jb_h / 24.0),
        "ADA_GANGGUAN": ada_g,
        "CUACA_BURUK": 1.0 if gangguan_flags.get("cuaca", False) else 0.0,
        "INAPORTNET": 1.0 if gangguan_flags.get("inaportnet", False) else 0.0,
        "SPB": 1.0 if gangguan_flags.get("spb", False) else 0.0,
        "MUATAN": 1.0 if gangguan_flags.get("muatan", False) else 0.0,
    }
    target_feat = encode_single_row(target_dict, meta)
    window_rows.append(np.concatenate([target_feat, [0.0]]))

    X_input = np.array([window_rows], dtype=np.float32)
    y_pred_scaled = float(numpy_gru_forward(X_input, weights)[0])
    durasi_pred_jam = max(0.5, (y_pred_scaled - y_min) / y_scale)

    waktu_berangkat = datetime.combine(tgl_berangkat, jam_berangkat_time)
    waktu_tiba = waktu_berangkat + timedelta(hours=durasi_pred_jam)

    return {
        "durasi_jam": durasi_pred_jam,
        "waktu_berangkat": waktu_berangkat,
        "waktu_tiba": waktu_tiba,
    }
