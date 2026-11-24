import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# Set seed
np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# 1. LOAD DATA EXCEL
# ==========================================
def excel_date(serial):
    try:
        return (datetime(1899, 12, 30) + timedelta(days=float(serial)))
    except:
        return None

def parse_time_hours(val):
    if val is None:
        return None
    try:
        return float(val) * 24.0
    except:
        try:
            parts = str(val).split(':')
            return int(parts[0]) + int(parts[1]) / 60.0
        except:
            return None

def load_data_from_excel(filepath):
    with zipfile.ZipFile(filepath, 'r') as z:
        shared_strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            tree = ET.fromstring(z.read('xl/sharedStrings.xml'))
            ns = {'ns': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
            for si in tree.findall('ns:si', ns):
                t = si.find('ns:t', ns)
                if t is not None and t.text:
                    shared_strings.append(t.text)
                else:
                    text = ''.join([r.find('ns:t', ns).text for r in si.findall('ns:r', ns) 
                                    if r.find('ns:t', ns) is not None and r.find('ns:t', ns).text])
                    shared_strings.append(text)

        tree_sheet = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        ns = {'ns': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        rows = tree_sheet.findall('ns:sheetData/ns:row', ns)

        col_names = {
            'C': 'BULAN', 'D': 'DAY', 'E': 'TANGGAL', 'F': 'KAPAL',
            'G': 'LINTASAN', 'H': 'TRIP', 'I': 'JAM_BERANGKAT',
            'J': 'JAM_TIBA', 'M': 'KETERANGAN'
        }

        records = []
        for r in rows:
            if int(r.attrib.get('r')) <= 5:
                continue
            row_vals = {}
            for c in r.findall('ns:c', ns):
                col_letter = ''.join([ch for ch in c.attrib.get('r') if ch.isalpha()])
                val = c.find('ns:v', ns)
                val_text = val.text if val is not None else None
                if c.attrib.get('t') == 's' and val_text is not None:
                    val_text = shared_strings[int(val_text)]
                if col_letter in col_names:
                    row_vals[col_names[col_letter]] = val_text

            lintasan = str(row_vals.get('LINTASAN', ''))
            kapal = str(row_vals.get('KAPAL', ''))
            if any(q in lintasan.lower() for q in ['faktor', 'apakah']) or not kapal or kapal == 'None':
                continue

            dep_h = parse_time_hours(row_vals.get('JAM_BERANGKAT'))
            arr_h = parse_time_hours(row_vals.get('JAM_TIBA'))
            tgl_dt = excel_date(row_vals.get('TANGGAL'))

            if dep_h is not None and arr_h is not None and tgl_dt is not None:
                dur_h = (arr_h - dep_h) if arr_h >= dep_h else (arr_h + 24.0 - dep_h)
                ket = str(row_vals.get('KETERANGAN') or '').lower()
                gangguan = 'normal'
                for g in ['cuaca', 'inaportnet', 'spb', 'muatan']:
                    if g in ket:
                        gangguan = g
                        break

                records.append({
                    'tanggal_dt': tgl_dt,
                    'bulan': str(row_vals.get('BULAN') or 'Unknown'),
                    'day': str(row_vals.get('DAY') or 'Unknown'),
                    'kapal': kapal,
                    'lintasan': lintasan,
                    'dep_h': dep_h,
                    'gangguan': gangguan,
                    'dur_h': dur_h
                })
                
    df = pd.DataFrame(records)
    # Urutkan berdasarkan kronologis waktu sebenarnya (Time Series)
    df = df.sort_values(by=['tanggal_dt', 'dep_h']).reset_index(drop=True)
    return df

print("Loading dataset...")
df = load_data_from_excel('Data Trip Singkil 2025.xlsx')
print(f"Data urutan waktu terurut: {df.shape[0]} trip (Mei - Desember 2025)")

# ==========================================
# 2. FEATURE ENGINEERING & TIME SERIES SEQUENCING
# ==========================================
cat_cols = ['bulan', 'day', 'kapal', 'lintasan', 'gangguan']
num_cols = ['dep_h']

preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), cat_cols),
    ('num', StandardScaler(), num_cols)
])

feature_matrix = preprocessor.fit_transform(df[cat_cols + num_cols])
target_raw = df['dur_h'].values.reshape(-1, 1)

target_scaler = MinMaxScaler(feature_range=(0, 1))
target_scaled = target_scaler.fit_transform(target_raw)

# Sliding Window Sequence untuk GRU (N trip sebelumnya untuk prediksi trip berikutnya)
SEQUENCE_LENGTH = 5  # Mempelajari 5 perjalanan sebelumnya

X_seq, y_seq, meta_seq = [], [], []
for i in range(SEQUENCE_LENGTH, len(df)):
    X_seq.append(feature_matrix[i-SEQUENCE_LENGTH:i])
    y_seq.append(target_scaled[i, 0])
    meta_seq.append({
        'tanggal': df['tanggal_dt'].iloc[i].strftime('%Y-%m-%d'),
        'kapal': df['kapal'].iloc[i],
        'lintasan': df['lintasan'].iloc[i],
        'dep_h': df['dep_h'].iloc[i],
        'dur_aktual': df['dur_h'].iloc[i]
    })

X_seq = np.array(X_seq, dtype=np.float32)
y_seq = np.array(y_seq, dtype=np.float32)

print(f"Bentuk Input Sekuensial GRU (Batch, Seq_len, Features): {X_seq.shape}")
print(f"Bentuk Target GRU: {y_seq.shape}")

# Split Time Series: 80% Train, 20% Test (BERDASARKAN WAKTU, TANPA SHUFFLE)
split_idx = int(len(X_seq) * 0.8)

X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]
meta_test = meta_seq[split_idx:]

train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).unsqueeze(1))
test_dataset = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test).unsqueeze(1))

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

# ==========================================
# 3. DEFINISI MODEL GRU (Tabel 3.2 Proposal)
# ==========================================
class KapalGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
        super(KapalGRU, self).__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc1 = nn.Linear(hidden_dim, 16)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        out, _ = self.gru(x)
        # Ambil representasi waktu terakhir (out[:, -1, :])
        out = out[:, -1, :]
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out

input_dim = X_seq.shape[2]
model = KapalGRU(input_dim=input_dim, hidden_dim=64, num_layers=2, dropout=0.2)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

# Training Loop
EPOCHS = 100
train_losses = []
val_losses = []

X_test_tensor = torch.from_numpy(X_test)
y_test_tensor = torch.from_numpy(y_test).unsqueeze(1)

print(f"\nMemulai Pelatihan GRU ({EPOCHS} Epochs, Batch Size=32, Hidden Units=64)...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    batch_losses = []
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        preds = model(batch_x)
        loss = criterion(preds, batch_y)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())

    epoch_train_loss = np.mean(batch_losses)
    train_losses.append(epoch_train_loss)

    model.eval()
    with torch.no_grad():
        val_pred = model(X_test_tensor)
        val_loss = criterion(val_pred, y_test_tensor).item()
        val_losses.append(val_loss)

    if epoch % 20 == 0 or epoch == 1:
        print(f"Epoch [{epoch:3d}/{EPOCHS}] - Train Loss: {epoch_train_loss:.5f} | Val Loss: {val_loss:.5f}")

# Evaluasi pada Test Set
model.eval()
with torch.no_grad():
    y_pred_scaled = model(X_test_tensor).numpy()

# Inversi ke Skala Jam Asli
y_pred_orig = target_scaler.inverse_transform(y_pred_scaled).flatten()
y_test_orig = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

# Hitung Metrik Evaluasi
mae = mean_absolute_error(y_test_orig, y_pred_orig)
rmse = root_mean_squared_error(y_test_orig, y_pred_orig)
r2 = r2_score(y_test_orig, y_pred_orig)
mape = np.mean(np.abs((y_test_orig - y_pred_orig) / y_test_orig)) * 100
residuals = y_test_orig - y_pred_orig
mean_res = np.mean(residuals)

print("\n" + "=" * 50)
print("     HASIL EVALUASI MODEL GRU (PROPOSAL SEMPRO)")
print("=" * 50)
print(f"  MAE  : {mae:.3f} jam ({mae*60:.1f} menit)")
print(f"  RMSE : {rmse:.3f} jam")
print(f"  R²   : {r2:.4f}")
print(f"  MAPE : {mape:.2f}%")
print("=" * 50)

# Simpan hasil prediksi ke CSV
hasil_df = pd.DataFrame({
    'tanggal': [m['tanggal'] for m in meta_test],
    'kapal': [m['kapal'] for m in meta_test],
    'lintasan': [m['lintasan'] for m in meta_test],
    'jam_berangkat': [m['dep_h'] for m in meta_test],
    'durasi_aktual_jam': y_test_orig,
    'durasi_prediksi_jam': y_pred_orig,
    'error_jam': residuals
})
hasil_df.to_csv('hasil_prediksi_gru.csv', index=False)
print("Data hasil prediksi tersimpan ke: hasil_prediksi_gru.csv")

# ==========================================
# 4. VISUALISASI 4-PANEL EVALUASI GRU
# ==========================================
print("\nMembuat 4-Panel Plot Evaluasi Model GRU...")
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Evaluasi Model Gated Recurrent Unit (GRU) - Prediksi Waktu Kapal Singkil 2025', 
             fontsize=15, fontweight='bold')

# --- 1. Training History ---
ax1 = axes[0, 0]
ax1.plot(train_losses, label='Train Loss (MSE)', color='#1f77b4', linewidth=2)
ax1.plot(val_losses, label='Val Loss (MSE)', color='#ff7f0e', linestyle='--', linewidth=2)
ax1.set_title('1. Training & Validation History (GRU)', fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss (MSE)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# --- 2. Aktual vs Prediksi ---
ax2 = axes[0, 1]
idx = np.arange(len(y_test_orig))
ax2.plot(idx, y_test_orig, label='Aktual', color='#2ca02c', marker='o', markersize=4, linewidth=1.5, alpha=0.85)
ax2.plot(idx, y_pred_orig, label='Prediksi GRU', color='#d62728', linestyle='--', marker='x', markersize=4, linewidth=1.5, alpha=0.85)
ax2.set_title('2. Aktual vs Prediksi GRU (Test Set)', fontweight='bold')
ax2.set_xlabel('Indeks Sampel Uji Kronologis')
ax2.set_ylabel('Lama Perjalanan (Jam)')
ax2.legend()

# --- 3. Scatter Aktual vs Prediksi ---
ax3 = axes[1, 0]
ax3.scatter(y_test_orig, y_pred_orig, alpha=0.65, color='#9467bd', edgecolors='k', s=45)
min_val = min(y_test_orig.min(), y_pred_orig.min())
max_val = max(y_test_orig.max(), y_pred_orig.max())
ax3.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal ($y = x$)')
ax3.text(0.05, 0.88, f'$R^2$ = {r2:.3f}\nMAE = {mae:.2f} jam\nMAPE = {mape:.1f}%', transform=ax3.transAxes,
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
ax3.set_title('3. Scatter Aktual vs Prediksi GRU', fontweight='bold')
ax3.set_xlabel('Durasi Aktual (Jam)')
ax3.set_ylabel('Durasi Prediksi GRU (Jam)')
ax3.legend(loc='lower right')

# --- 4. Distribusi Residual ---
ax4 = axes[1, 1]
sns.histplot(residuals, kde=True, ax=ax4, color='#17becf', bins=20, edgecolor='black', alpha=0.6)
ax4.axvline(mean_res, color='red', linestyle='--', linewidth=2, label=f'Mean = {mean_res:.2f} jam')
ax4.axvline(0, color='black', linestyle=':', linewidth=1.5, label='Zero Error (0.00 jam)')
ax4.set_title(f'4. Distribusi Residual GRU (mean = {mean_res:.2f} jam)', fontweight='bold')
ax4.set_xlabel('Residual: Aktual - Prediksi (Jam)')
ax4.set_ylabel('Frekuensi')
ax4.legend()

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('evaluasi_model_gru.png', dpi=300)
print("Gambar grafik evaluasi GRU tersimpan di: evaluasi_model_gru.png")
