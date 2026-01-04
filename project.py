# ==========================================
# IDENTITAS MAHASISWA
# Nama  : Muhammad Fuad Abdullah
# NIM   : 1304211050
# Prodi : S1 Informatika PJJ
# Tugas : Project Team Based (Individu) - SubCLO-11-1-1
# ==========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import load_breast_cancer
from collections import Counter

# ==========================================
# BAGIAN 1: PEMUATAN DAN EKSPLORASI DATA
# ==========================================

def load_and_explore_data():
    """
    Dataset: Breast Cancer Wisconsin (Diagnostic)
    Sumber Link: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
    
    Deskripsi:
    Dataset ini digunakan untuk memprediksi apakah kanker payudara bersifat
    Malignant (Ganas - 0) atau Benign (Jinak - 1) berdasarkan fitur citra digital.
    """
    print("--- 1. LOADING DATA ---")
    print("Nama Dataset : Breast Cancer Wisconsin (Diagnostic)")
    print("Link Sumber  : https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic")
    print("Tujuan       : Klasifikasi Tumor Ganas (Malignant) vs Jinak (Benign)")
    print("-" * 50)

    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    
    print(f"Dataset Shape: {df.shape}")
    print("\n5 Baris Pertama Data:")
    print(df.head())
    
    print("\n--- 2. DATA QUALITY CHECK ---")
    print(df.info())
    print("\nMissing Values:")
    print(df.isnull().sum()) # Cek data kosong
    
    print("\nStatistik Deskriptif:")
    print(df.describe())
    
    return df

def plot_eda(df):
    """
    Menampilkan visualisasi data untuk Bagian-1 Laporan.
    """
    print("\n--- 3. VISUALISASI DATA (EDA) ---")
    
    # 1. Distribusi Target
    plt.figure(figsize=(6, 4))
    sns.countplot(x='target', data=df)
    plt.title('Distribusi Kelas (0: Malignant, 1: Benign)')
    plt.xlabel('Target Kelas')
    plt.ylabel('Jumlah Sampel')
    plt.show()
    
    # 2. Korelasi antar fitur (Heatmap)
    plt.figure(figsize=(10, 8))
    subset_features = df.iloc[:, :10]
    correlation_matrix = subset_features.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Heatmap Korelasi (10 Fitur Mean)')
    plt.show()

# ==========================================
# BAGIAN 2: PRE-PROCESSING
# ==========================================

def preprocess_data(df):
    print("\n--- 4. DATA PREPROCESSING ---")
    
    # Memisahkan Fitur (X) dan Target (y)
    X = df.drop('target', axis=1).values
    y = df['target'].values
    
    # Split Data (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Mengubah skala data agar mean=0 dan std=1
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print("Data berhasil dibagi dan dinormalisasi (StandardScaler).")
    print(f"Jumlah Training Data: {X_train.shape[0]}")
    print(f"Jumlah Testing Data: {X_test.shape[0]}")
    
    return X_train, X_test, y_train, y_test

# ==========================================
# BAGIAN 3: IMPLEMENTASI ALGORITMA
# ==========================================

# --- ALGORITMA 1: NAIVE BAYES (Menggunakan Library sklearn) ---
def run_naive_bayes(X_train, X_test, y_train, y_test):
    print("\n>>> ALGORITMA 1: NAIVE BAYES (GaussianNB) <<<")
    
    # Inisialisasi model Gaussian Naive Bayes
    nb_model = GaussianNB()
    
    # Training model
    nb_model.fit(X_train, y_train)
    
    # Prediksi
    y_pred = nb_model.predict(X_test)
    
    # Evaluasi
    acc = accuracy_score(y_test, y_pred)
    print(f"Akurasi Naive Bayes: {acc:.4f}")
    print("\nClassification Report (Naive Bayes):")
    print(classification_report(y_test, y_pred))
    
    return acc

# --- ALGORITMA 2: k-NN (MANUAL / FROM SCRATCH) ---
class KNNManual:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        """Menyimpan data training"""
        self.X_train = X
        self.y_train = y

    def euclidean_distance(self, x1, x2):
        """Menghitung jarak Euclidean antar dua titik"""
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def predict(self, X):
        """Memprediksi label untuk data baru X"""
        y_pred = [self._predict(x) for x in X]
        return np.array(y_pred)

    def _predict(self, x):
        # 1. Hitung jarak antara x dengan semua sampel di data training
        distances = [self.euclidean_distance(x, x_train) for x_train in self.X_train]
        
        # 2. Urutkan jarak dari terkecil dan ambil indeks k teratas
        k_indices = np.argsort(distances)[:self.k]
        
        # 3. Ambil label dari k tetangga terdekat tersebut
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        
        # 4. Voting mayoritas (mengambil label yang paling sering muncul)
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]

def run_knn_scratch(X_train, X_test, y_train, y_test, k_value=5):
    print(f"\n>>> ALGORITMA 2: k-NN MANUAL (k={k_value}) <<<")
    
    # Menggunakan Class KNNManual yang kita buat sendiri
    knn_manual = KNNManual(k=k_value)
    knn_manual.fit(X_train, y_train)
    y_pred = knn_manual.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"Akurasi k-NN (Manual): {acc:.4f}")
    
    return acc

# ==========================================
# MAIN PROGRAM (EKSEKUSI UTAMA)
# ==========================================

if __name__ == "__main__":
    # 1. Load Data
    df = load_and_explore_data()
    
    # 2. EDA (Visualisasi)
    plot_eda(df)
    
    # 3. Preprocessing (Split & Scaling)
    X_train, X_test, y_train, y_test = preprocess_data(df)
    
    # 4. Jalankan Algoritma 1: Naive Bayes
    acc_nb = run_naive_bayes(X_train, X_test, y_train, y_test)
    
    # 5. Jalankan Algoritma 2: k-NN (Manual) dengan variasi Hyperparameter K
    print("\n--- Analisis Hyperparameter k-NN ---")
    k_values = [3, 5, 7, 9]
    knn_accuracies = []
    
    for k in k_values:
        acc = run_knn_scratch(X_train, X_test, y_train, y_test, k_value=k)
        knn_accuracies.append(acc)

    # 6. Kesimpulan & Perbandingan
    print("\n==========================================")
    print("KESIMPULAN AKHIR")
    print("==========================================")
    print(f"Akurasi Naive Bayes : {acc_nb:.4f}")
    
    # Mencari k terbaik
    best_k_idx = np.argmax(knn_accuracies)
    best_k = k_values[best_k_idx]
    best_knn_acc = knn_accuracies[best_k_idx]
    
    print(f"Akurasi k-NN Terbaik (k={best_k}) : {best_knn_acc:.4f}")
    
    if acc_nb > best_knn_acc:
        print("-> Algoritma Naive Bayes sedikit lebih unggul.")
    else:
        print(f"-> Algoritma k-NN (k={best_k}) sedikit lebih unggul atau setara.")

    # Plot Grafik Perbandingan
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, knn_accuracies, marker='o', label='k-NN Accuracy', linewidth=2)
    plt.axhline(y=acc_nb, color='r', linestyle='--', label='Naive Bayes Accuracy', linewidth=2)
    plt.title(f'Perbandingan Akurasi: Naive Bayes vs k-NN')
    plt.xlabel('Nilai K (Neighbors)')
    plt.ylabel('Akurasi')
    plt.legend()
    plt.grid(True)
    plt.show()