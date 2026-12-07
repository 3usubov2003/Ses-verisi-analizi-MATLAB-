import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

# 1. Veri Setini Yükleme
df = pd.read_csv("ravdess_stats_summary.csv")

# Duygu kodlarını isimlere dönüştürme (Hem sayı hem string için esnek haritalama)
emotion_map = {
    1: 'Neutral', 2: 'Calm', 3: 'Happy', 4: 'Sad',
    5: 'Angry', 6: 'Fearful', 7: 'Disgust', 8: 'Surprised',
    '1': 'Neutral', '2': 'Calm', '3': 'Happy', '4': 'Sad',
    '5': 'Angry', '6': 'Fearful', '7': 'Disgust', '8': 'Surprised',
    '01': 'Neutral', '02': 'Calm', '03': 'Happy', '04': 'Sad',
    '05': 'Angry', '06': 'Fearful', '07': 'Disgust', '08': 'Surprised'
}

df['emotion_label'] = df['emotion_code'].map(emotion_map)

# Öznitelik kolonlarını seçme
feature_cols = [
    'rms_mean', 'rms_std', 'zcr_mean', 'spec_cent_mean', 'spec_bw_mean',
    'skewness', 'kurtosis', 'mfcc_1_mean', 'mfcc_2_mean', 'mfcc_3_mean',
    'mfcc_4_mean', 'mfcc_5_mean'
]

X = df[feature_cols]
y = df['emotion_label']

# 2. Ölçeklendirme (Standardization)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Temel Bileşenler Analizi (PCA)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

df_pca = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
df_pca['Emotion'] = y
df_pca['Gender'] = df['gender']

print("==================================================")
print("             PCA (TEMEL BİLEŞENLER ANALİZİ)       ")
print("==================================================")
print(f"PC1 Açıklanan Varyans Oranı: %{pca.explained_variance_ratio_[0]*100:.2f}")
print(f"PC2 Açıklanan Varyans Oranı: %{pca.explained_variance_ratio_[1]*100:.2f}")
print(f"Toplam Açıklanan Varyans  : %{sum(pca.explained_variance_ratio_)*100:.2f}\n")

# 4. Makine Öğrenmesi Modelleri (Train / Test Split)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# A. Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

# B. Support Vector Machine (SVM)
svm_model = SVC(kernel='rbf', C=1.0, random_state=42)
svm_model.fit(X_train, y_train)
y_pred_svm = svm_model.predict(X_test)

print("==================================================")
print("             MAKİNE ÖĞRENMESİ PERFORMANSI         ")
print("==================================================")
print(f"Random Forest Başarım Doğruluğu (Accuracy): %{accuracy_score(y_test, y_pred_rf)*100:.2f}")
print(f"SVM Başarım Doğruluğu (Accuracy)          : %{accuracy_score(y_test, y_pred_svm)*100:.2f}\n")

print("--- Random Forest Sınıflandırma Raporu ---")
print(classification_report(y_test, y_pred_rf))

# 5. Görselleştirme ve Grafik Kaydetme
plt.figure(figsize=(16, 5))

# Sol Grafik: PCA 2D İzdüşümü (Duygulara Göre)
plt.subplot(1, 3, 1)
sns.scatterplot(x='PC1', y='PC2', hue='Emotion', data=df_pca, palette='tab10', alpha=0.7)
plt.title("PCA: Duyguların 2D Dağılımı")
plt.xlabel(f"PC1 (%{pca.explained_variance_ratio_[0]*100:.1f})")
plt.ylabel(f"PC2 (%{pca.explained_variance_ratio_[1]*100:.1f})")

# Orta Grafik: PCA 2D İzdüşümü (Cinsiyete Göre)
plt.subplot(1, 3, 2)
sns.scatterplot(x='PC1', y='PC2', hue='Gender', data=df_pca, palette='Set1', alpha=0.7)
plt.title("PCA: Cinsiyet Ayrışması")
plt.xlabel(f"PC1 (%{pca.explained_variance_ratio_[0]*100:.1f})")
plt.ylabel(f"PC2 (%{pca.explained_variance_ratio_[1]*100:.1f})")

# Sağ Grafik: Random Forest Öznitelik Önem Düzeyleri (Feature Importance)
importances = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values()
plt.subplot(1, 3, 3)
importances.plot(kind='barh', color='teal')
plt.title("Random Forest Öznitelik Önem Düzeyleri")
plt.xlabel("Önem Skoru")

plt.tight_layout()
plt.savefig("pca_ml_sonuclari.png", dpi=300)
print("Grafikler 'pca_ml_sonuclari.png' dosyasına kaydedildi.")