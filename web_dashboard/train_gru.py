"""
Skrip Pelatihan & Evaluasi Resmi Model Gated Recurrent Unit (GRU)
Dapat dijalankan langsung maupun dipanggil oleh Streamlit Dashboard untuk melatih ulang
model GRU dari data kotor Excel (Data Trip Singkil 2025.xlsx).
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from gru_pipeline import load_and_audit_dirty_excel, NUM_COLS, numpy_gru_forward


class KapalGRUModel(nn.Module):
    def __init__(self, input_size, hidden_size=64):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        last = out[:, -1, :]
        return self.fc2(self.relu(self.fc1(last))).squeeze(-1)


def train_and_export(
    excel_path,
    out_dir=BASE_DIR,
    hidden_units=64,
    epochs=100,
    batch_size=32,
    learning_rate=0.001,
    seq_len=5,
):
    torch.manual_seed(42)
    np.random.seed(42)

    data_bundle = load_and_audit_dirty_excel(excel_path)
    df_timed = data_bundle["df_dengan_jam"]
    audit = data_bundle["audit"]

    n_total = len(df_timed)
    if n_total < 30:
        raise ValueError(f"Data dengan jam lengkap terlalu sedikit ({n_total} baris). Minimal 30 baris.")

    split_raw = int(n_total * 0.8)

    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    ohe.fit(df_timed.iloc[:split_raw][["KAPAL", "LINTASAN"]])
    cat_feats = ohe.transform(df_timed[["KAPAL", "LINTASAN"]])

    num_scaler = MinMaxScaler()
    num_scaler.fit(df_timed.iloc[:split_raw][NUM_COLS])
    num_feats = num_scaler.transform(df_timed[NUM_COLS])

    y_scaler = MinMaxScaler()
    y_scaler.fit(df_timed.iloc[:split_raw][["DURASI_JAM"]])
    y_all_scaled = y_scaler.transform(df_timed[["DURASI_JAM"]]).flatten()
    y_all_orig = df_timed["DURASI_JAM"].values

    X_tab = np.hstack([cat_feats, num_feats])

    X_seq, y_seq, y_orig_seq, meta_seq = [], [], [], []
    for i in range(seq_len - 1, n_total):
        window = []
        for j in range(i - seq_len + 1, i + 1):
            prev_dur = y_all_scaled[j] if j < i else 0.0
            window.append(np.concatenate([X_tab[j], [prev_dur]]))
        X_seq.append(window)
        y_seq.append(y_all_scaled[i])
        y_orig_seq.append(y_all_orig[i])
        meta_seq.append({
            "tanggal": str(df_timed["TANGGAL_DT"].iloc[i].date()),
            "bulan": df_timed["BULAN"].iloc[i],
            "kapal": df_timed["KAPAL"].iloc[i],
            "lintasan": df_timed["LINTASAN"].iloc[i],
            "jam_berangkat": float(df_timed["JB_H"].iloc[i]),
            "ada_gangguan": int(df_timed["ADA_GANGGUAN"].iloc[i]),
        })

    X_seq = np.array(X_seq, dtype=np.float32)
    y_seq = np.array(y_seq, dtype=np.float32)
    y_orig_seq = np.array(y_orig_seq, dtype=np.float32)

    # 80% Training Full (dipecah 85/15 untuk Train/Val agar Test 20% benar-benar unseen)
    train_end = int(len(X_seq) * 0.8)
    X_train_full, y_train_full = X_seq[:train_end], y_seq[:train_end]
    X_test, y_test = X_seq[train_end:], y_seq[train_end:]
    y_test_orig = y_orig_seq[train_end:]
    meta_test = meta_seq[train_end:]

    val_split = int(len(X_train_full) * 0.85)
    X_tr, y_tr = X_train_full[:val_split], y_train_full[:val_split]
    X_va, y_va = X_train_full[val_split:], y_train_full[val_split:]

    model = KapalGRUModel(X_seq.shape[2], hidden_size=hidden_units)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)), batch_size=batch_size, shuffle=False)

    best_val = float("inf")
    best_epoch = 1
    best_state = None
    history_rows = []

    X_va_t = torch.tensor(X_va)
    y_va_t = torch.tensor(y_va)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(bx)
        tr_loss /= len(X_tr)

        model.eval()
        with torch.no_grad():
            va_loss = criterion(model(X_va_t), y_va_t).item()
            if va_loss < best_val:
                best_val = va_loss
                best_epoch = epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        history_rows.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss})

    weights_np = {k: v.cpu().numpy() for k, v in best_state.items()}

    # Evaluasi pada Test Set 20% yang tidak pernah terlihat selama training
    y_pred_scaled = numpy_gru_forward(X_test, weights_np)
    y_pred_orig = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    residuals = y_test_orig - y_pred_orig

    mae = float(mean_absolute_error(y_test_orig, y_pred_orig))
    rmse = float(root_mean_squared_error(y_test_orig, y_pred_orig))
    mape = float(np.mean(np.abs(residuals / y_test_orig)) * 100.0)
    r2 = float(r2_score(y_test_orig, y_pred_orig))

    models_dir = os.path.join(out_dir, "models")
    proc_dir = os.path.join(out_dir, "data", "processed")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(proc_dir, exist_ok=True)

    weights_path = os.path.join(models_dir, "gru_singkil_weights.npz")
    np.savez(weights_path, **weights_np)

    meta_out = {
        "architecture": f"GRU({hidden_units}) -> Dense(16, ReLU) -> Dense(1)",
        "hidden_units": int(hidden_units),
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "optimizer": "Adam",
        "loss_function": "MSE",
        "sequence_length": int(seq_len),
        "input_dim": int(X_seq.shape[2]),
        "total_sequences": int(len(X_seq)),
        "train_sub_count": int(len(X_tr)),
        "val_sub_count": int(len(X_va)),
        "test_count": int(len(X_test)),
        "metrics": {
            "mae": round(mae, 4),
            "mae_minutes": round(mae * 60.0, 1),
            "rmse": round(rmse, 4),
            "mape": round(mape, 2),
            "r2": round(r2, 4),
            "best_val_loss": round(float(best_val), 6),
        },
        "audit": audit,
        "kapal_categories": ohe.categories_[0].tolist(),
        "lintasan_categories": ohe.categories_[1].tolist(),
        "num_cols": NUM_COLS,
        "num_scaler_min": num_scaler.min_.tolist(),
        "num_scaler_scale": num_scaler.scale_.tolist(),
        "y_scaler_min": y_scaler.min_.tolist(),
        "y_scaler_scale": y_scaler.scale_.tolist(),
    }

    meta_path = os.path.join(models_dir, "gru_singkil_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2, ensure_ascii=False)

    hasil_df = pd.DataFrame({
        "tanggal": [m["tanggal"] for m in meta_test],
        "bulan": [m["bulan"] for m in meta_test],
        "kapal": [m["kapal"] for m in meta_test],
        "lintasan": [m["lintasan"] for m in meta_test],
        "jam_berangkat": [round(m["jam_berangkat"], 4) for m in meta_test],
        "ada_gangguan": [m["ada_gangguan"] for m in meta_test],
        "durasi_aktual_jam": np.round(y_test_orig, 4),
        "durasi_prediksi_jam": np.round(y_pred_orig, 4),
        "error_jam": np.round(residuals, 4),
        "abs_error_jam": np.round(np.abs(residuals), 4),
        "ape_persen": np.round(np.abs(residuals / y_test_orig) * 100.0, 2),
    })
    hasil_df.to_csv(os.path.join(proc_dir, "hasil_prediksi_gru.csv"), index=False)

    hist_df = pd.DataFrame(history_rows)
    hist_df.to_csv(os.path.join(proc_dir, "training_history.csv"), index=False)

    print("TRAINING COMPLETE:", json.dumps(meta_out["metrics"]))
    return meta_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--excel", default=os.path.join(BASE_DIR, "data", "raw", "Data Trip Singkil 2025.xlsx"))
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    train_and_export(args.excel, hidden_units=args.hidden, epochs=args.epochs, batch_size=args.batch)
