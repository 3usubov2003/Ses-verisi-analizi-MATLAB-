import os
from pathlib import Path
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

# Terminalde tqdm yüklemek için: pip install tqdm
# Veri seti klasörü
DATA_DIR = Path(".")

data_list = []

# Tüm .wav dosyalarını iç içe klasörler dahil bul
wav_files = list(DATA_DIR.rglob("*.wav"))
print(f"Toplam {len(wav_files)} adet ses dosyası bulundu. İşlem başlatılıyor...")

for file_path in tqdm(wav_files, desc="Ses Dosyaları İşleniyor"):
    filename = file_path.name
    parts = filename.split('-')
    
    if len(parts) >= 7:
        emotion_code = parts[2]
        actor_id = int(parts[6].split('.')[0])
        gender = "Female" if actor_id % 2 == 0 else "Male"
        
        # 16 kHz ile hızlı yükleme (bellek ve işlemci tasarrufu)
        y, sr = librosa.load(file_path, sr=16000)
        
        # ZCR ve RMS hesaplama
        rms = librosa.feature.rms(y=y)[0]
        zcr = librosa.feature.zero_crossing_rate(y=y)[0]
        
        # Frekans Öznitelikleri
        spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        
        # MFCC
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        
        # Hızlı NumPy Skewness ve Kurtosis hesaplaması
        y_mean = np.mean(y)
        y_std = np.std(y)
        skewness = np.mean(((y - y_mean) / (y_std + 1e-8)) ** 3)
        kurtosis = np.mean(((y - y_mean) / (y_std + 1e-8)) ** 4) - 3
        
        row = {
            "file_name": filename,
            "actor_id": actor_id,
            "gender": gender,
            "emotion_code": emotion_code,
            "rms_mean": float(np.mean(rms)),
            "rms_std": float(np.std(rms)),
            "zcr_mean": float(np.mean(zcr)),
            "spec_cent_mean": float(np.mean(spec_cent)),
            "spec_bw_mean": float(np.mean(spec_bw)),
            "skewness": float(skewness),
            "kurtosis": float(kurtosis)
        }
        
        for i in range(5):
            row[f"mfcc_{i+1}_mean"] = float(np.mean(mfccs[i]))
            
        data_list.append(row)

# DataFrame oluştur ve CSV olarak kaydet
df = pd.DataFrame(data_list)
print("\n--- Analiz Tamamlandı ---")
print(f"İşlenen Dosya Sayısı: {len(df)}")
print("\nCinsiyete Göre Ortalama Spektral Değerler:")
print(df.groupby("gender")[["spec_cent_mean", "rms_mean", "zcr_mean"]].mean())

df.to_csv("ravdess_stats_summary.csv", index=False)
print("\nSonuçlar 'ravdess_stats_summary.csv' dosyasına kaydedildi.")