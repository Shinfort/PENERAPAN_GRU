import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Gunakan backend non-GUI agar tidak hang di terminal
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

# ==========================================
# 1. EKSTRAKSI DATA (Dari analisis_lengkap.py)
# ==========================================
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

            if dep_h is not None and arr_h is not None:
                dur_h = (arr_h - dep_h) if arr_h >= dep_h else (arr_h + 24.0 - dep_h)
                ket = str(row_vals.get('KETERANGAN') or '').lower()
                gangguan = 'normal'
                for g in ['cuaca', 'inaportnet', 'spb', 'muatan']:
                    if g in ket:
                        gangguan = g
                        break

                records.append({
                    'bulan': str(row_vals.get('BULAN') or 'Unknown'),
                    'day': str(row_vals.get('DAY') or 'Unknown'),
                    'kapal': kapal,
                    'lintasan': lintasan,
                    'dep_h': dep_h,
                    'gangguan': gangguan,
                    'dur_h': dur_h
                })
    return pd.DataFrame(records)

# Load dataset
print("Loading data...")
df = load_data_from_excel('Data Trip Singkil 2025.xlsx')
print(f"Data shape: {df.shape}")

# ==========================================
# 2. PREPROCESSING & MODEL TRAINING
# ==========================================
X = df[['bulan', 'day', 'kapal', 'lintasan', 'dep_h', 'gangguan']]
y = df['dur_h'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

cat_cols = ['bulan', 'day', 'kapal', 'lintasan', 'gangguan']
num_cols = ['dep_h']

preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
    ('num', StandardScaler(), num_cols)
])

# Menggunakan MLPRegressor agar memiliki riwayat training (loss_curve_)
mlp = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.15,
    random_state=42
)

model = Pipeline([
    ('prep', preprocessor),
    ('reg', mlp)
])

print("Fitting model...")
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Hitung Residual (Aktual - Prediksi)
residuals = y_test - y_pred
mean_res = np.mean(residuals)

mae = mean_absolute_error(y_test, y_pred)
try:
    rmse = root_mean_squared_error(y_test, y_pred)
except:
    rmse = np.sqrt(np.mean((y_test - y_pred)**2))
r2 = r2_score(y_test, y_pred)
mape = np.mean(np.abs(residuals / y_test)) * 100

print(f"\nHASIL EVALUASI MODEL MLP:")
print(f"MAE  : {mae:.3f} jam ({mae*60:.1f} menit)")
print(f"RMSE : {rmse:.3f} jam")
print(f"R²   : {r2:.4f}")
print(f"MAPE : {mape:.2f}%")

# ==========================================
# 3. VISUALISASI 4 GRAFIK EVALUASI
# ==========================================
print("\nGenerating 4-panel evaluation plots...")
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Evaluasi Model Prediksi Lama Perjalanan Kapal (Singkil 2025)', fontsize=15, fontweight='bold')

# --- Grafik 1: Training History ---
ax1 = axes[0, 0]
loss_curve = model.named_steps['reg'].loss_curve_
val_scores = model.named_steps['reg'].validation_scores_

ax1.plot(loss_curve, label='Training Loss (MSE)', color='#1f77b4', linewidth=2)
ax1_twin = ax1.twinx()
if val_scores is not None and len(val_scores) > 0:
    ax1_twin.plot(val_scores, label='Validation $R^2$ Score', color='#ff7f0e', linestyle='--', linewidth=2)
ax1.set_title('1. Training History', fontweight='bold')
ax1.set_xlabel('Epoch / Iterasi')
ax1.set_ylabel('Training Loss', color='#1f77b4')
ax1_twin.set_ylabel('Validation Score ($R^2$)', color='#ff7f0e')
ax1.grid(True, alpha=0.3)

# Gabungkan legend untuk dual-axis
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_twin.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')

# --- Grafik 2: Aktual vs Prediksi (Test Set) ---
ax2 = axes[0, 1]
idx = np.arange(len(y_test))
ax2.plot(idx, y_test, label='Aktual', color='#2ca02c', marker='o', markersize=4, linewidth=1.5, alpha=0.85)
ax2.plot(idx, y_pred, label='Prediksi', color='#d62728', linestyle='--', marker='x', markersize=4, linewidth=1.5, alpha=0.85)
ax2.set_title('2. Aktual vs Prediksi (Test Set)', fontweight='bold')
ax2.set_xlabel('Indeks Sampel Test')
ax2.set_ylabel('Lama Perjalanan (Jam)')
ax2.legend()

# --- Grafik 3: Scatter Aktual vs Prediksi ---
ax3 = axes[1, 0]
ax3.scatter(y_test, y_pred, alpha=0.65, color='#9467bd', edgecolors='k', s=45)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
ax3.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal ($y = x$)')
ax3.text(0.05, 0.88, f'$R^2$ = {r2:.3f}\nMAE = {mae:.2f} jam', transform=ax3.transAxes,
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
ax3.set_title('3. Scatter Aktual vs Prediksi', fontweight='bold')
ax3.set_xlabel('Durasi Aktual (Jam)')
ax3.set_ylabel('Durasi Prediksi (Jam)')
ax3.legend(loc='lower right')

# --- Grafik 4: Distribusi Residual ---
ax4 = axes[1, 1]
sns.histplot(residuals, kde=True, ax=ax4, color='#17becf', bins=20, edgecolor='black', alpha=0.6)
ax4.axvline(mean_res, color='red', linestyle='--', linewidth=2, label=f'Mean = {mean_res:.2f} jam')
ax4.axvline(0, color='black', linestyle=':', linewidth=1.5, label='Zero Error (0.00 jam)')
ax4.set_title(f'4. Distribusi Residual (mean = {mean_res:.2f} jam)', fontweight='bold')
ax4.set_xlabel('Residual: Aktual - Prediksi (Jam)')
ax4.set_ylabel('Frekuensi')
ax4.legend()

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('evaluasi_model_kapal.png', dpi=300)
print("Plot saved to evaluasi_model_kapal.png successfully!")
