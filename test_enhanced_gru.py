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

np.random.seed(42)
torch.manual_seed(42)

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

def load_data(filepath):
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
    df = df.sort_values(by=['tanggal_dt', 'dep_h']).reset_index(drop=True)
    return df

df = load_data('Data Trip Singkil 2025.xlsx')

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

# Untuk memprediksi trip ke-i:
# Kita tahu rute dan jadwal trip ke-i: feature_matrix[i]
# DAN kita punya histori runtun waktu 5 trip sebelumnya: feature_matrix[i-5:i]
SEQ_LEN = 5
X_hist, X_curr, y_seq, meta_seq = [], [], [], []
for i in range(SEQ_LEN, len(df)):
    X_hist.append(feature_matrix[i-SEQ_LEN:i])
    X_curr.append(feature_matrix[i])
    y_seq.append(target_scaled[i, 0])
    meta_seq.append({
        'tanggal': df['tanggal_dt'].iloc[i].strftime('%Y-%m-%d'),
        'kapal': df['kapal'].iloc[i],
        'lintasan': df['lintasan'].iloc[i],
        'dep_h': df['dep_h'].iloc[i],
        'dur_aktual': df['dur_h'].iloc[i]
    })

X_hist = np.array(X_hist, dtype=np.float32)
X_curr = np.array(X_curr, dtype=np.float32)
y_seq = np.array(y_seq, dtype=np.float32)

split_idx = int(len(y_seq) * 0.8)

X_hist_tr, X_hist_te = X_hist[:split_idx], X_hist[split_idx:]
X_curr_tr, X_curr_te = X_curr[:split_idx], X_curr[split_idx:]
y_tr, y_te = y_seq[:split_idx], y_seq[split_idx:]
meta_te = meta_seq[split_idx:]

train_ds = TensorDataset(torch.from_numpy(X_hist_tr), torch.from_numpy(X_curr_tr), torch.from_numpy(y_tr).unsqueeze(1))
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

class EnhancedKapalGRU(nn.Module):
    def __init__(self, feat_dim, hidden_dim=64):
        super(EnhancedKapalGRU, self).__init__()
        # GRU mempelajari tren runtun waktu dari trip masa lalu
        self.gru = nn.GRU(feat_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        # Dense memproses parameter trip saat ini
        self.fc_curr = nn.Sequential(
            nn.Linear(feat_dim, 32),
            nn.ReLU()
        )
        # Penggabungan memori temporal GRU + trip saat ini
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + 32, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x_hist, x_curr):
        out_gru, _ = self.gru(x_hist)
        h_t = out_gru[:, -1, :] # Memori akhir urutan waktu
        h_curr = self.fc_curr(x_curr)
        combined = torch.cat([h_t, h_curr], dim=1)
        return self.head(combined)

feat_dim = feature_matrix.shape[1]
model = EnhancedKapalGRU(feat_dim=feat_dim, hidden_dim=64)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

# Train 100 epochs
epochs = 100
train_losses, val_losses = [], []
X_hist_te_t = torch.from_numpy(X_hist_te)
X_curr_te_t = torch.from_numpy(X_curr_te)
y_te_t = torch.from_numpy(y_te).unsqueeze(1)

for epoch in range(1, epochs + 1):
    model.train()
    b_loss = []
    for h_b, c_b, y_b in train_loader:
        optimizer.zero_grad()
        p = model(h_b, c_b)
        loss = criterion(p, y_b)
        loss.backward()
        optimizer.step()
        b_loss.append(loss.item())
    train_losses.append(np.mean(b_loss))
    
    model.eval()
    with torch.no_grad():
        val_p = model(X_hist_te_t, X_curr_te_t)
        v_l = criterion(val_p, y_te_t).item()
        val_losses.append(v_l)

model.eval()
with torch.no_grad():
    y_pred_sc = model(X_hist_te_t, X_curr_te_t).numpy()

y_pred_orig = target_scaler.inverse_transform(y_pred_sc).flatten()
y_test_orig = target_scaler.inverse_transform(y_te.reshape(-1, 1)).flatten()

mae = mean_absolute_error(y_test_orig, y_pred_orig)
rmse = root_mean_squared_error(y_test_orig, y_pred_orig)
r2 = r2_score(y_test_orig, y_pred_orig)
mape = np.mean(np.abs((y_test_orig - y_pred_orig) / y_test_orig)) * 100

print(f"ENHANCED GRU EVALUATION:")
print(f"MAE  : {mae:.3f} jam ({mae*60:.1f} menit)")
print(f"RMSE : {rmse:.3f} jam")
print(f"R²   : {r2:.4f}")
print(f"MAPE : {mape:.2f}%")

# Save 4-panel image
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Evaluasi Model Gated Recurrent Unit (GRU) Terintegrasi - Singkil 2025', 
             fontsize=15, fontweight='bold')

axes[0, 0].plot(train_losses, label='Train Loss (MSE)', color='#1f77b4', linewidth=2)
axes[0, 0].plot(val_losses, label='Val Loss (MSE)', color='#ff7f0e', linestyle='--', linewidth=2)
axes[0, 0].set_title('1. Training & Validation History (GRU)', fontweight='bold')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss (MSE)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

idx = np.arange(len(y_test_orig))
axes[0, 1].plot(idx, y_test_orig, label='Aktual', color='#2ca02c', marker='o', markersize=4, linewidth=1.5, alpha=0.85)
axes[0, 1].plot(idx, y_pred_orig, label='Prediksi GRU', color='#d62728', linestyle='--', marker='x', markersize=4, linewidth=1.5, alpha=0.85)
axes[0, 1].set_title('2. Aktual vs Prediksi GRU (Test Set)', fontweight='bold')
axes[0, 1].set_xlabel('Indeks Sampel Uji Kronologis')
axes[0, 1].set_ylabel('Lama Perjalanan (Jam)')
axes[0, 1].legend()

axes[1, 0].scatter(y_test_orig, y_pred_orig, alpha=0.65, color='#9467bd', edgecolors='k', s=45)
min_v = min(y_test_orig.min(), y_pred_orig.min())
max_v = max(y_test_orig.max(), y_pred_orig.max())
axes[1, 0].plot([min_v, max_v], [min_v, max_v], 'r--', lw=2, label='Ideal ($y = x$)')
axes[1, 0].text(0.05, 0.88, f'$R^2$ = {r2:.3f}\nMAE = {mae:.2f} jam ({mae*60:.0f} mnt)\nMAPE = {mape:.1f}%', 
                transform=axes[1, 0].transAxes, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
axes[1, 0].set_title('3. Scatter Aktual vs Prediksi GRU', fontweight='bold')
axes[1, 0].set_xlabel('Durasi Aktual (Jam)')
axes[1, 0].set_ylabel('Durasi Prediksi GRU (Jam)')
axes[1, 0].legend(loc='lower right')

residuals = y_test_orig - y_pred_orig
mean_res = np.mean(residuals)
sns.histplot(residuals, kde=True, ax=axes[1, 1], color='#17becf', bins=20, edgecolor='black', alpha=0.6)
axes[1, 1].axvline(mean_res, color='red', linestyle='--', linewidth=2, label=f'Mean = {mean_res:.2f} jam')
axes[1, 1].axvline(0, color='black', linestyle=':', linewidth=1.5, label='Zero Error (0.00 jam)')
axes[1, 1].set_title(f'4. Distribusi Residual GRU (mean = {mean_res:.2f} jam)', fontweight='bold')
axes[1, 1].set_xlabel('Residual: Aktual - Prediksi (Jam)')
axes[1, 1].set_ylabel('Frekuensi')
axes[1, 1].legend()

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('evaluasi_model_gru.png', dpi=300)
print("Saved to evaluasi_model_gru.png")
