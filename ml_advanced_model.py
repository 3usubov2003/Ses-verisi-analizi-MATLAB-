import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# 1. Veri Yükleme
df = pd.read_csv("ravdess_advanced_features.csv")

emotion_map = {
    1: 'Neutral', 2: 'Calm', 3: 'Happy', 4: 'Sad',
    5: 'Angry', 6: 'Fearful', 7: 'Disgust', 8: 'Surprised',
    '01': 'Neutral', '02': 'Calm', '03': 'Happy', '04': 'Sad',
    '05': 'Angry', '06': 'Fearful', '07': 'Disgust', '08': 'Surprised'
}
df['emotion_label'] = df['emotion_code'].map(emotion_map)

# Giriş ve Çıkış Değişkenleri
drop_cols = ['file_name', 'actor_id', 'gender', 'emotion_code', 'emotion_label']
X = df.drop(columns=[col for col in drop_cols if col in df.columns])
y = df['emotion_label']

# 2. Train-Test Ayrımı (%80 Train, %20 Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Model Eğitimi & Karşılaştırması
models = {
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42),
    "Extra Trees": ExtraTreesClassifier(n_estimators=300, random_state=42),
    "SVM (RBF)": SVC(kernel='rbf', C=10.0, gamma='scale', random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=42)
}

print("==================================================")
print("     GELİŞMİŞ ÖZNİTELİKLERLE MODEL BAŞARIMLARI    ")
print("==================================================\n")

best_acc = 0
best_model_name = ""
best_pred = None

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"-> {name} Test Doğruluğu (Accuracy): %{acc * 100:.2f}")
    
    if acc > best_acc:
        best_acc = acc
        best_model_name = name
        best_pred = y_pred

print(f"\nEn Yüksek Başarımı Veren Model: {best_model_name} (%{best_acc * 100:.2f})")
print("\n--- En İyi Model Sınıflandırma Raporu ---")
print(classification_report(y_test, best_pred))

# 4. Karmaşıklık Matrisi (Confusion Matrix) Grafiği
plt.figure(figsize=(10, 7))
labels = sorted(y.unique())
cm = confusion_matrix(y_test, best_pred, labels=labels)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title(f"En İyi Model Karmaşıklık Matrisi ({best_model_name} - %{best_acc*100:.1f})")
plt.xlabel("Tahmin Edilen Sınıf")
plt.ylabel("Gerçek Sınıf")
plt.tight_layout()
plt.savefig("advanced_confusion_matrix.png", dpi=300)
print("\nKarmaşıklık matrisi 'advanced_confusion_matrix.png' dosyasına kaydedildi.")