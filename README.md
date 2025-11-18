import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

NAMA_FILE_DATASET = 'nama_file_dataset.csv'

def muat_data(nama_file):
    """Memuat data dari file CSV."""
    try:
        data = pd.read_csv(nama_file)
        print(f"Dataset '{nama_file}' berhasil dimuat.")
        print(f"Jumlah baris: {len(data)}, Jumlah kolom: {data.shape[1]}")
        return data
    except FileNotFoundError:
        print(f"ERROR: File '{nama_file}' tidak ditemukan.")
        print("Silakan unduh dataset dari UCI Repository dan letakkan di folder yang benar.")
        return None
    except Exception as e:
        print(f"Terjadi error saat memuat data: {e}")
        return None

def pra_pemrosesan_data(df):
    """Melakukan pra-pemrosesan data (encoding dan normalisasi) sesuai proposal."""
    
    TARGET_COLUMN_NAME = 'NAMA_KOLOM_TARGET' # GANTI INI
    
     Contoh (HARUS DISESUAIKAN):
    kolom_kategorikal = ['Gender'] # GANTI INI dengan semua kolom kategorikal
    kolom_numerik = ['Age', 'StudyHours'] # GANTI INI dengan semua kolom numerik
    
     Pisahkan fitur (X) dan target (y)
    try:
        X = df.drop(TARGET_COLUMN_NAME, axis=1)
        y = df[TARGET_COLUMN_NAME]
    except KeyError:
        print(f"ERROR: Kolom target '{TARGET_COLUMN_NAME}' tidak ditemukan di dataset.")
        print("Silakan perbarui variabel TARGET_COLUMN_NAME.")
        return None, None, None

     Membuat pipeline untuk transformasi
     1. Untuk data numerik: Normalisasi/Standardisasi
    numeric_transformer = StandardScaler()

     2. Untuk data kategorikal: Encoding
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

     Gabungkan transformer menggunakan ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, kolom_numerik),
            ('cat', categorical_transformer, kolom_kategorikal)
        ],
        remainder='passthrough' # Biarkan kolom lain (jika ada) tidak berubah
    )
    
    print("Pipeline pra-pemrosesan siap.")
    return X, y, preprocessor

def main():
     1. Pengumpulan Data 
    df = muat_data(NAMA_FILE_DATASET)
    if df is None:
        return

     2. Pra-pemrosesan Data (Definisi) 
    X, y, preprocessor = pra_pemrosesan_data(df)
    if X is None:
        return

     3. Pembagian Data (80% train, 20% test) 
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
        print("Data berhasil dibagi: 80% data latih, 20% data uji.")
    except Exception as e:
        print(f"Error saat membagi data: {e}")
        print("Pastikan kolom kategorikal/numerik sudah didefinisikan dengan benar.")
        return

     4. Pelatihan Model (Membuat pipeline lengkap SVM) 
     Menggabungkan preprocessor dengan model SVM
    model_svm = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', SVC(kernel='linear')) # Anda bisa mengganti kernel (misal: 'rbf')
    ])
    
    print("Memulai pelatihan model SVM...")
    model_svm.fit(X_train, y_train)
    print("Model SVM berhasil dilatih.")

     5. Evaluasi Model 
    print("\n--- Hasil Evaluasi Model pada Data Uji ---")
    y_pred = model_svm.predict(X_test)
    
     Menghitung metrik
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    print("\nConfusion Matrix:")
    print(cm)

if __name__ == "__main__":
    main()
