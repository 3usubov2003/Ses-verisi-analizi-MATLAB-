from pathlib import Path
import pandas as pd
import librosa
import numpy as np

ROOT = Path(r"C:\Users\TOSHİBA\Downloads\Radvess")

emotion_names = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"
}

rows = []

for path in ROOT.glob("Actor_*/*.wav"):
    parts = path.stem.split("-")
    if len(parts) != 7:
        continue

    modality, channel, emotion, intensity, statement, repetition, actor = parts

    # Bu analiz yalnızca audio-only konuşma dosyalarını kullanır.
    if modality != "03" or channel != "01":
        continue

    y, sr = librosa.load(path, sr=None)
    duration = librosa.get_duration(y=y, sr=sr)
    rms = float(np.mean(librosa.feature.rms(y=y)))
    f0, voiced, _ = librosa.pyin(
        y, fmin=65, fmax=500, sr=sr
    )
    mean_f0 = float(np.nanmean(f0)) if np.any(np.isfinite(f0)) else np.nan

    rows.append({
        "file": path.name,
        "actor": int(actor),
        "gender_code": "male" if int(actor) % 2 == 1 else "female",
        "emotion": emotion_names[emotion],
        "intensity": "normal" if intensity == "01" else "strong",
        "statement": int(statement),
        "repetition": int(repetition),
        "duration_s": duration,
        "rms": rms,
        "mean_f0_hz": mean_f0
    })

df = pd.DataFrame(rows)
print(df.shape)
print(df.head())
df.to_csv("ravdess_features.csv", index=False)
