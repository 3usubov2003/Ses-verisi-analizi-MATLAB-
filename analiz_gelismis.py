import os
from pathlib import Path
import librosa
import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

DATA_DIR = Path(".")

data_list = []
wav_files = list(DATA_DIR.rglob("*.wav"))
print(f"Toplam {len(wav_files)} adet ses dosyası bulundu. Genişletilmiş öznitelik çıkarımı başlatılıyor...")

for file_path in tqdm(wav_files, desc="Gelişmiş Ses Analizi"):
    filename = file_path.name
    parts = filename.split('-')
    
    if len(parts) >= 7:
        emotion_code = parts[2]
        actor_id = int(parts[6].split('.')[0])
        gender = "Female" if actor_id % 2 == 0 else "Male"
        
        # 16 kHz ile yükleme
        y, sr = librosa.load(file_path, sr=16000)
        
        # Sesteki sessiz kısımları kırpma (Trim silence)
        y, _ = librosa.effects.trim(y, top_db=20)
        
        row = {
            "file_name": filename,
            "actor_id": actor_id,
            "gender": gender,
            "emotion_code": emotion_code
        }
        
        # 1. ZCR & RMS İstatistikleri
        rms = librosa.feature.rms(y=y)[0]
        zcr = librosa.feature.zero_crossing_rate(y=y)[0]
        spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        
        # Temel zaman-frekans istatistikleri
        row["rms_mean"] = float(np.mean(rms))
        row["rms_std"] = float(np.std(rms))
        row["rms_max"] = float(np.max(rms))
        row["zcr_mean"] = float(np.mean(zcr))
        row["zcr_std"] = float(np.std(zcr))
        row["spec_cent_mean"] = float(np.mean(spec_cent))
        row["spec_cent_std"] = float(np.std(spec_cent))
        row["spec_bw_mean"] = float(np.mean(spec_bw))
        row["spec_rolloff_mean"] = float(np.mean(spec_rolloff))
        row["chroma_mean"] = float(np.mean(chroma))
        
        # 2. MFCC, Delta ve Delta-Delta Katsayıları (13 Katsayı)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        
        for i in range(13):
            # Ham MFCC Momentleri
            row[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
            row[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))
            row[f"mfcc_{i+1}_max"] = float(np.max(mfcc[i]))
            row[f"mfcc_{i+1}_min"] = float(np.min(mfcc[i]))
            
            # Delta MFCC (Hız)
            row[f"mfcc_delta_{i+1}_mean"] = float(np.mean(mfcc_delta[i]))
            row[f"mfcc_delta_{i+1}_std"] = float(np.std(mfcc_delta[i]))
            
            # Delta-2 MFCC (İvme)
            row[f"mfcc_delta2_{i+1}_mean"] = float(np.mean(mfcc_delta2[i]))
            row[f"mfcc_delta2_{i+1}_std"] = float(np.std(mfcc_delta2[i]))
            
        data_list.append(row)

df = pd.DataFrame(data_list)
df.to_csv("ravdess_advanced_features.csv", index=False)
print(f"\nİşlem tamamlandı! {df.shape[1] - 4} adet gelişmiş öznitelik 'ravdess_advanced_features.csv' dosyasına kaydedildi.")