"""
PREDIKSI DURASI PERJALANAN KAPAL - CABANG SINGKIL 2025
Model: Gated Recurrent Unit (GRU)

Data: Data Trip Singkil 2025.xlsx (Sheet2)
Header Excel: baris ke-5 (indeks 4)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
tf.random.set_seed(42)


class KapalGRUReal:
    def __init__(self, sequence_length=5):
        """
        sequence_length: berapa trip ke belakang untuk prediksi (default 5)
        """
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler()
        self.label_encoders = {}
        self.model = None
        self.feature_cols = None

    # =====================================================
    # 1. LOAD DATA
    # =====================================================
    def load_data(self, file_path):
        """Load Excel dan bersihkan"""
        print(f"📂 Membaca file: {file_path}")

        # Header ada di baris ke-5 Excel (indeks 4)
        df = pd.read_excel(file_path, sheet_name='Sheet2', header=4)

        # Hapus baris yang semua NaN
        df = df.dropna(how='all')

        print(f"   Total baris awal: {len(df)}")
        print(f"   Kolom: {df.columns.tolist()}")

        # Standarkan nama kolom (uppercase, strip)
        df.columns = [str(c).strip().upper() for c in df.columns]

        # Hapus baris yang isinya pertanyaan di bawah tabel
        if 'LINTASAN' in df.columns:
            df = df[~df['LINTASAN'].astype(str).str.contains(
                'Faktor|Apakah|faktor|apakah', na=False
            )]

        # Buang baris yang tidak punya KAPAL atau LINTASAN
        df = df.dropna(subset=['KAPAL', 'LINTASAN'])

        # Cek berapa baris yang punya JAM BERANGKAT dan JAM TIBA lengkap
        n_jam_lengkap = df.dropna(subset=['JAM BERANGKAT', 'JAM TIBA']).shape[0]
        print(f"   Baris dengan JAM BERANGKAT & JAM TIBA lengkap: {n_jam_lengkap}")
        print(f"   (data sebelum Mei 2025 kemungkinan kosong)")

        # Filter hanya yang punya JAM BERANGKAT & JAM TIBA & TANGGAL
        df = df.dropna(subset=['JAM BERANGKAT', 'JAM TIBA', 'TANGGAL'])

        print(f"   Baris valid setelah cleaning: {len(df)}")
        return df

    # =====================================================
    # 2. FEATURE ENGINEERING
    # =====================================================
    def feature_engineering(self, df):
        """Buat fitur-fitur untuk model"""
        print("\n🔧 Feature Engineering...")

        df = df.copy()

        # Konversi tanggal
        df['TANGGAL'] = pd.to_datetime(df['TANGGAL'], errors='coerce')
        df = df.dropna(subset=['TANGGAL'])

        # Fitur waktu
        df['HARI'] = df['TANGGAL'].dt.dayofweek          # 0=Senin
        df['BULAN_NUM'] = df['TANGGAL'].dt.month
        df['HARI_BULAN'] = df['TANGGAL'].dt.day
        df['IS_WEEKEND'] = (df['HARI'] >= 5).astype(int)

        # Konversi jam ke jam desimal (0-24)
        df['JAM_BERANGKAT_H'] = self._to_hours(df['JAM BERANGKAT'])
        df['JAM_TIBA_H'] = self._to_hours(df['JAM TIBA'])

        # Buang yang jamnya NaN
        df = df.dropna(subset=['JAM_BERANGKAT_H', 'JAM_TIBA_H'])

        # Hitung durasi dalam jam
        df['DURASI'] = df.apply(
            lambda r: (r['JAM_TIBA_H'] - r['JAM_BERANGKAT_H'])
                      if r['JAM_TIBA_H'] >= r['JAM_BERANGKAT_H']
                      else (r['JAM_TIBA_H'] + 24 - r['JAM_BERANGKAT_H']),
            axis=1
        )

        # Filter durasi wajar (0.5 - 30 jam)
        df = df[(df['DURASI'] >= 0.5) & (df['DURASI'] <= 30)]

        # Encode KAPAL
        le_kapal = LabelEncoder()
        df['KAPAL_ENC'] = le_kapal.fit_transform(df['KAPAL'].astype(str))
        self.label_encoders['KAPAL'] = le_kapal

        # Encode LINTASAN
        le_lintasan = LabelEncoder()
        df['LINTASAN_ENC'] = le_lintasan.fit_transform(df['LINTASAN'].astype(str))
        self.label_encoders['LINTASAN'] = le_lintasan

        # Fitur keterangan (gangguan)
        if 'KETERANGAN' not in df.columns:
            df['KETERANGAN'] = ''
        ket = df['KETERANGAN'].astype(str).str.lower()
        df['ADA_GANGGUAN'] = (~ket.isin(['nan', '', 'none'])).astype(int)
        df['CUACA_BURUK'] = ket.str.contains('cuaca', na=False).astype(int)
        df['INAPORTNET'] = ket.str.contains('inaportnet', na=False).astype(int)
        df['SPB'] = ket.str.contains('spb', na=False).astype(int)
        df['MUATAN'] = ket.str.contains('muatan', na=False).astype(int)

        print(f"   Total data siap: {len(df)}")
        if len(df) > 0:
            print(f"   Durasi perjalanan: min={df['DURASI'].min():.1f}j, "
                  f"max={df['DURASI'].max():.1f}j, mean={df['DURASI'].mean():.1f}j")
            print(f"   Distribusi kapal:")
            print(df['KAPAL'].value_counts().to_string())

        return df

    def _to_hours(self, series):
        """Konversi jam (time object atau string) ke jam desimal"""
        def convert(x):
            if pd.isna(x):
                return np.nan
            if isinstance(x, str):
                try:
                    parts = x.split(':')
                    return int(parts[0]) + int(parts[1]) / 60
                except Exception:
                    return np.nan
            # time object / datetime
            try:
                return x.hour + x.minute / 60
            except Exception:
                return np.nan
        return series.apply(convert)

    # =====================================================
    # 3. PERSIAPAN SEQUENCES
    # =====================================================
    def prepare_sequences(self, df):
        """
        Buat sequence per kapal berdasarkan urutan waktu.
        GRU belajar dari N trip sebelumnya untuk prediksi trip berikutnya.
        """
        print("\n📊 Membuat sequences untuk GRU...")

        self.feature_cols = [
            'KAPAL_ENC', 'LINTASAN_ENC',
            'HARI', 'BULAN_NUM', 'HARI_BULAN', 'IS_WEEKEND',
            'JAM_BERANGKAT_H',
            'ADA_GANGGUAN', 'CUACA_BURUK', 'INAPORTNET', 'SPB', 'MUATAN'
        ]
        target_col = 'DURASI'

        all_X, all_y, all_meta = [], [], []

        for kapal in df['KAPAL'].unique():
            subset = df[df['KAPAL'] == kapal].sort_values('TANGGAL').reset_index(drop=True)
            if len(subset) <= self.sequence_length:
                continue

            feats = subset[self.feature_cols].values.astype(float)
            target = subset[target_col].values.astype(float)

            for i in range(self.sequence_length, len(subset)):
                all_X.append(feats[i - self.sequence_length:i])
                all_y.append(target[i])
                all_meta.append({
                    'kapal': kapal,
                    'tanggal': subset['TANGGAL'].iloc[i],
                    'lintasan': subset['LINTASAN'].iloc[i],
                    'jam_berangkat': subset['JAM_BERANGKAT_H'].iloc[i]
                })

        if len(all_X) == 0:
            raise ValueError("Tidak ada sequence yang bisa dibuat. Data terlalu sedikit.")

        X = np.array(all_X)
        y = np.array(all_y)

        print(f"   Bentuk X: {X.shape}")
        print(f"   Bentuk y: {y.shape}")

        # Scaling target
        self.scaler.fit(y.reshape(-1, 1))
        y_scaled = self.scaler.transform(y.reshape(-1, 1)).flatten()

        return X, y_scaled, all_meta, y

    # =====================================================
    # 4. BUILD & TRAIN MODEL
    # =====================================================
    def build_model(self, input_shape):
        model = Sequential([
            GRU(64, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            GRU(32),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        return model

    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=16):
        self.model = self.build_model((X_train.shape[1], X_train.shape[2]))

        early_stop = EarlyStopping(monitor='val_loss', patience=15,
                                    restore_best_weights=True)
        checkpoint = ModelCheckpoint('best_model_real.keras',
                                      monitor='val_loss', save_best_only=True)

        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, checkpoint],
            verbose=1
        )
        return history

    def predict(self, X):
        return self.model.predict(X, verbose=0)


# =========================================================
# MAIN
# =========================================================
def main():
    print("=" * 65)
    print("  PREDIKSI DURASI PERJALANAN KAPAL - CABANG SINGKIL 2025")
    print("  Model: Gated Recurrent Unit (GRU)")
    print("=" * 65)

    FILE_PATH = "Data Trip Singkil 2025.xlsx"   # sesuaikan jika perlu

    predictor = KapalGRUReal(sequence_length=5)

    # 1. Load data
    df = predictor.load_data(FILE_PATH)

    # 2. Feature engineering
    df = predictor.feature_engineering(df)

    if len(df) < 30:
        print("\n⚠ Data terlalu sedikit untuk training. Minimal 30 baris.")
        return

    # 3. Buat sequences
    X, y_scaled, meta, y_original = predictor.prepare_sequences(df)

    if len(X) < 20:
        print(f"\n⚠ Sequence terlalu sedikit ({len(X)}). Minimal 20.")
        return

    # 4. Split data (time-based, JANGAN shuffle)
    split1 = int(len(X) * 0.7)
    split2 = int(len(X) * 0.85)

    X_train, y_train = X[:split1], y_scaled[:split1]
    X_val,   y_val   = X[split1:split2], y_scaled[split1:split2]
    X_test,  y_test  = X[split2:], y_scaled[split2:]

    y_test_orig = y_original[split2:]
    meta_test = meta[split2:]

    print(f"\n📈 Split data:")
    print(f"   Train : {len(X_train)}")
    print(f"   Val   : {len(X_val)}")
    print(f"   Test  : {len(X_test)}")

    # 5. Training
    print("\n🚀 Training model...")
    history = predictor.train(X_train, y_train, X_val, y_val,
                              epochs=100, batch_size=16)

    # 6. Evaluasi
    print("\n📊 Evaluasi model...")
    y_pred_scaled = predictor.predict(X_test).flatten()
    y_pred_orig = predictor.scaler.inverse_transform(
        y_pred_scaled.reshape(-1, 1)
    ).flatten()

    mae  = mean_absolute_error(y_test_orig, y_pred_orig)
    rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
    r2   = r2_score(y_test_orig, y_pred_orig)
    mape = np.mean(np.abs((y_test_orig - y_pred_orig) / y_test_orig)) * 100

    print("\n" + "=" * 45)
    print("       METRIK EVALUASI")
    print("=" * 45)
    print(f"  MAE  : {mae:.2f} jam")
    print(f"  RMSE : {rmse:.2f} jam")
    print(f"  R²   : {r2:.4f}")
    print(f"  MAPE : {mape:.2f}%")
    print("=" * 45)

    # 7. Visualisasi
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    axes[0, 0].plot(history.history['loss'], label='Train')
    axes[0, 0].plot(history.history['val_loss'], label='Val')
    axes[0, 0].set_title('Training History')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss (MSE)')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(y_test_orig, label='Aktual', marker='o')
    axes[0, 1].plot(y_pred_orig, label='Prediksi', marker='x')
    axes[0, 1].set_title('Aktual vs Prediksi (Test Set)')
    axes[0, 1].set_xlabel('Sample')
    axes[0, 1].set_ylabel('Durasi (jam)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].scatter(y_test_orig, y_pred_orig, alpha=0.6)
    lim = [min(y_test_orig.min(), y_pred_orig.min()) - 1,
           max(y_test_orig.max(), y_pred_orig.max()) + 1]
    axes[1, 0].plot(lim, lim, 'r--')
    axes[1, 0].set_xlabel('Aktual (jam)')
    axes[1, 0].set_ylabel('Prediksi (jam)')
    axes[1, 0].set_title('Scatter Aktual vs Prediksi')
    axes[1, 0].grid(True)

    residuals = y_test_orig - y_pred_orig
    axes[1, 1].hist(residuals, bins=15, edgecolor='black', alpha=0.7)
    axes[1, 1].axvline(0, color='r', linestyle='--')
    axes[1, 1].set_title(f'Distribusi Residual (mean={residuals.mean():.2f} jam)')
    axes[1, 1].set_xlabel('Error (jam)')
    axes[1, 1].set_ylabel('Frekuensi')
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig('hasil_prediksi_kapal.png', dpi=100, bbox_inches='tight')
    plt.show()

    # 8. Simpan hasil ke CSV
    hasil = pd.DataFrame({
        'kapal': [m['kapal'] for m in meta_test],
        'tanggal': [m['tanggal'] for m in meta_test],
        'lintasan': [m['lintasan'] for m in meta_test],
        'jam_berangkat': [m['jam_berangkat'] for m in meta_test],
        'durasi_aktual_jam': y_test_orig,
        'durasi_prediksi_jam': y_pred_orig,
        'error_jam': residuals
    })
    hasil.to_csv('hasil_prediksi_kapal.csv', index=False)
    print("\n💾 Hasil disimpan ke: hasil_prediksi_kapal.csv")
    print("💾 Grafik disimpan ke: hasil_prediksi_kapal.png")

    # 9. Insight
    print("\n" + "=" * 65)
    print("  INSIGHT DARI DATA")
    print("=" * 65)

    print(f"\n  Rata-rata durasi per kapal:")
    for kapal in df['KAPAL'].unique():
        sub = df[df['KAPAL'] == kapal]
        print(f"    {kapal:25s}: {sub['DURASI'].mean():6.2f} jam ({len(sub)} trip)")

    print(f"\n  Rata-rata durasi berdasarkan gangguan:")
    gangguan_cols = ['CUACA_BURUK', 'INAPORTNET', 'SPB', 'MUATAN']
    for col in gangguan_cols:
        normal = df[df[col] == 0]['DURASI'].mean()
        gangguan = df[df[col] == 1]['DURASI'].mean()
        if not pd.isna(gangguan):
            delta = gangguan - normal
            print(f"    {col:12s}: Normal={normal:5.2f}j | "
                  f"Gangguan={gangguan:5.2f}j | Δ={delta:+.2f}j")

    print(f"\n  Rata-rata durasi berdasarkan lintasan (top 5):")
    for lint in df['LINTASAN'].value_counts().head(5).index:
        sub = df[df['LINTASAN'] == lint]
        print(f"    {lint:32s}: {sub['DURASI'].mean():6.2f} jam ({len(sub)} trip)")

    print("\n" + "=" * 65)
    print("  ✅ Program selesai!")
    print("=" * 65)


if __name__ == "__main__":
    main()