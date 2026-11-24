import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import warnings
warnings.filterwarnings('ignore')

# Set seed untuk reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class KapalPredictionGRU:
    def __init__(self, sequence_length=24):
        """
        Inisialisasi model GRU untuk prediksi kedatangan kapal
        
        Parameters:
        -----------
        sequence_length : int
            Jumlah data historis yang digunakan untuk memprediksi (time steps)
        """
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler()
        self.model = None
        
    def generate_synthetic_data(self, n_samples=1000):
        """
        Membuat data sintetis untuk simulasi kedatangan kapal
        
        Data mencakup:
        - Tanggal dan waktu
        - Kecepatan kapal (knots)
        - Jarak dari pelabuhan (km)
        - Cuaca (1=baik, 2=sedang, 3=buruk)
        - Hari dalam minggu (1-7)
        - Jumlah kapal antri
        - Kedatangan aktual (target)
        """
        np.random.seed(42)
        
        # Generate tanggal
        dates = pd.date_range(start='2023-01-01', periods=n_samples, freq='h')
        
        # Fitur-fitur
        kecepatan = np.random.normal(15, 5, n_samples)  # knots
        kecepatan = np.clip(kecepatan, 5, 30)
        
        jarak = np.random.uniform(50, 200, n_samples)  # km
        jarak = np.clip(jarak, 20, 300)
        
        cuaca = np.random.choice([1, 2, 3], n_samples, p=[0.5, 0.3, 0.2])
        
        hari = dates.dayofweek + 1  # 1-7
        
        antrian = np.random.poisson(5, n_samples)
        antrian = np.clip(antrian, 0, 15)
        
        # Target: waktu kedatangan (dalam jam) - dipengaruhi oleh berbagai faktor
        # Semakin tinggi kecepatan, semakin cepat sampai
        # Semakin jauh jarak, semakin lama
        # Cuaca buruk memperlambat
        waktu_kedatangan = (jarak / kecepatan) * 0.8 + np.random.normal(0, 0.5, n_samples)
        waktu_kedatangan += cuaca * 0.5  # Cuaca buruk menambah waktu
        waktu_kedatangan += antrian * 0.1  # Antrian menambah waktu
        waktu_kedatangan = np.clip(waktu_kedatangan, 1, 24)  # 1-24 jam
        
        # Buat DataFrame
        df = pd.DataFrame({
            'tanggal': dates,
            'kecepatan': kecepatan,
            'jarak': jarak,
            'cuaca': cuaca,
            'hari': hari,
            'antrian': antrian,
            'waktu_kedatangan': waktu_kedatangan
        })
        
        return df
    
    def prepare_data(self, data):
        """
        Mempersiapkan data untuk training GRU
        
        Parameters:
        -----------
        data : DataFrame
            Data yang akan diproses
        
        Returns:
        --------
        X : array
            Data input (fitur)
        y : array
            Data target
        """
        # Pilih fitur untuk prediksi
        features = ['kecepatan', 'jarak', 'cuaca', 'hari', 'antrian']
        target = 'waktu_kedatangan'
        
        # Normalisasi data
        data_scaled = self.scaler.fit_transform(data[features + [target]])
        
        X, y = [], []
        
        for i in range(self.sequence_length, len(data_scaled)):
            X.append(data_scaled[i-self.sequence_length:i, :len(features)])
            y.append(data_scaled[i, len(features)])  # Target adalah kolom terakhir
        
        return np.array(X), np.array(y)
    
    def build_model(self, input_shape):
        """
        Membangun arsitektur model GRU
        
        Parameters:
        -----------
        input_shape : tuple
            Bentuk input data (sequence_length, n_features)
        """
        model = Sequential([
            GRU(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            GRU(64, return_sequences=True),
            Dropout(0.2),
            GRU(32),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)  # Output: waktu kedatangan
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """
        Melatih model GRU
        
        Parameters:
        -----------
        X_train, y_train : array
            Data training
        X_val, y_val : array
            Data validasi
        epochs : int
            Jumlah epoch training
        batch_size : int
            Batch size
        """
        # Bangun model
        self.model = self.build_model((X_train.shape[1], X_train.shape[2]))
        
        # Callbacks
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        checkpoint = ModelCheckpoint('best_model.keras', monitor='val_loss', save_best_only=True)
        
        # Training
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
        """
        Melakukan prediksi dengan model yang sudah dilatih
        
        Parameters:
        -----------
        X : array
            Data input
        
        Returns:
        --------
        predictions : array
            Hasil prediksi
        """
        if self.model is None:
            raise ValueError("Model belum dilatih. Panggil metode train() terlebih dahulu.")
        
        predictions = self.model.predict(X)
        return predictions
    
    def inverse_transform(self, predictions):
        """
        Mengembalikan prediksi ke skala asli
        
        Parameters:
        -----------
        predictions : array
            Data yang sudah dinormalisasi
        
        Returns:
        --------
        original_scale : array
            Data dalam skala asli
        """
        # Buat array dummy untuk inverse transform
        dummy = np.zeros((len(predictions), self.scaler.scale_.shape[0]))
        dummy[:, -1] = predictions.flatten()  # Target adalah kolom terakhir
        return self.scaler.inverse_transform(dummy)[:, -1]
    
    def evaluate_model(self, y_true, y_pred):
        """
        Mengevaluasi performa model
        
        Parameters:
        -----------
        y_true : array
            Nilai aktual
        y_pred : array
            Nilai prediksi
        
        Returns:
        --------
        metrics : dict
            Dictionary berisi metrik evaluasi
        """
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        metrics = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R2': r2,
            'MAPE': mape
        }
        
        return metrics

def plot_results(y_test, y_pred, history=None):
    """
    Visualisasi hasil prediksi dan training history
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Prediksi vs Aktual
    axes[0, 0].scatter(y_test, y_pred, alpha=0.5)
    axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel('Aktual Waktu Kedatangan (jam)')
    axes[0, 0].set_ylabel('Prediksi Waktu Kedatangan (jam)')
    axes[0, 0].set_title('Prediksi vs Aktual')
    axes[0, 0].grid(True)
    
    # Plot 2: Residual
    residuals = y_test - y_pred
    axes[0, 1].scatter(y_pred, residuals, alpha=0.5)
    axes[0, 1].axhline(y=0, color='r', linestyle='--')
    axes[0, 1].set_xlabel('Prediksi Waktu Kedatangan (jam)')
    axes[0, 1].set_ylabel('Residual')
    axes[0, 1].set_title('Residual Plot')
    axes[0, 1].grid(True)
    
    # Plot 3: Histogram Residual
    axes[1, 0].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    axes[1, 0].set_xlabel('Residual')
    axes[1, 0].set_ylabel('Frekuensi')
    axes[1, 0].set_title('Distribusi Residual')
    axes[1, 0].grid(True)
    
    # Plot 4: Training History
    if history:
        axes[1, 1].plot(history.history['loss'], label='Training Loss')
        axes[1, 1].plot(history.history['val_loss'], label='Validation Loss')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].set_title('Training History')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Fungsi utama untuk menjalankan program
    """
    print("="*60)
    print("PENERAPAN MODEL GRU UNTUK PREDIKSI KEDATANGAN KAPAL")
    print("="*60)
    
    # 1. Inisialisasi
    print("\n[1] Inisialisasi model...")
    predictor = KapalPredictionGRU(sequence_length=24)  # 24 jam ke belakang
    
    # 2. Generate data sintetis
    print("\n[2] Membangkitkan data sintetis...")
    data = predictor.generate_synthetic_data(n_samples=2000)
    print(f"Total data: {len(data)} sampel")
    print(f"Fitur-fitur: {data.columns.tolist()}")
    print("\n5 data pertama:")
    print(data.head())
    print("\nStatistik data:")
    print(data.describe())
    
    # 3. Persiapan data untuk GRU
    print("\n[3] Mempersiapkan data untuk training...")
    X, y = predictor.prepare_data(data)
    print(f"Bentuk X: {X.shape}")
    print(f"Bentuk y: {y.shape}")
    
    # 4. Split data
    print("\n[4] Membagi data training dan testing...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Split training menjadi train dan validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    print(f"Data training: {X_train.shape[0]} sampel")
    print(f"Data validasi: {X_val.shape[0]} sampel")
    print(f"Data testing: {X_test.shape[0]} sampel")
    
    # 5. Training model
    print("\n[5] Melatih model GRU...")
    history = predictor.train(
        X_train, y_train, X_val, y_val,
        epochs=50,
        batch_size=32
    )
    
    # 6. Prediksi
    print("\n[6] Melakukan prediksi...")
    y_pred_scaled = predictor.predict(X_test)
    
    # 7. Inverse transform
    y_test_original = predictor.inverse_transform(y_test.reshape(-1, 1))
    y_pred_original = predictor.inverse_transform(y_pred_scaled)
    
    # 8. Evaluasi model
    print("\n[7] Evaluasi model...")
    metrics = predictor.evaluate_model(y_test_original, y_pred_original)
    
    print("\n--- METRIK EVALUASI ---")
    print(f"Mean Absolute Error (MAE)     : {metrics['MAE']:.4f} jam")
    print(f"Mean Squared Error (MSE)      : {metrics['MSE']:.4f}")
    print(f"Root Mean Squared Error (RMSE): {metrics['RMSE']:.4f} jam")
    print(f"R-squared (R²)                : {metrics['R2']:.4f}")
    print(f"Mean Absolute Percentage Error: {metrics['MAPE']:.2f}%")
    
    # 9. Visualisasi hasil
    print("\n[8] Menampilkan visualisasi...")
    plot_results(y_test_original, y_pred_original, history)
    
    # 10. Contoh prediksi baru
    print("\n[9] Contoh prediksi untuk data baru...")
    # Ambil sample data terakhir untuk prediksi
    sample_data = data.iloc[-24:][['kecepatan', 'jarak', 'cuaca', 'hari', 'antrian']]
    sample_scaled = predictor.scaler.transform(sample_data.values)
    sample_X = sample_scaled.reshape(1, 24, 5)
    
    prediksi = predictor.predict(sample_X)
    prediksi_original = predictor.inverse_transform(prediksi)[0]
    
    print(f"\nData terakhir (24 jam ke belakang):")
    print(f"Kecepatan rata-rata: {sample_data['kecepatan'].mean():.2f} knots")
    print(f"Jarak rata-rata: {sample_data['jarak'].mean():.2f} km")
    print(f"Cuaca dominan: {sample_data['cuaca'].mode()[0]} (1=Baik, 2=Sedang, 3=Buruk)")
    print(f"\nPrediksi waktu kedatangan: {prediksi_original:.2f} jam")
    
    # Hitung interval kepercayaan (contoh sederhana)
    std_residual = np.std(y_test_original - y_pred_original)
    print(f"Interval kepercayaan 95%: {prediksi_original - 1.96*std_residual:.2f} - {prediksi_original + 1.96*std_residual:.2f} jam")
    
    print("\n" + "="*60)
    print("Program selesai dieksekusi!")
    print("="*60)

if __name__ == "__main__":
    main()