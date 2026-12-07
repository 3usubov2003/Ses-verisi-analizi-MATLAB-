# Ses-verisi-analizi-MATLAB-
<img width="3600" height="1500" alt="image" src="https://github.com/user-attachments/assets/288b9ac1-85d4-4395-9dbf-97d9e3dabab5" />

# RAVDESS Ses Verisi Analizi ve Duygu Sınıflandırma (SER)

Bu proje, **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song) konuşma veri seti üzerinde akustik ve spektral öznitelik çıkarımı, paramagrafik hipotez testleri, Temel Bileşenler Analizi (PCA) ve yüksek başarımlı Makine Öğrenmesi (ML) modelleri ile Duygu Tanıma (Speech Emotion Recognition) süreçlerini kapsamaktadır.

---

## 🏗️ Proje Mimarısı ve Yöntem

Proje 3 temel aşamadan oluşmaktadır:

1. **Gelişmiş Öznitelik Çıkarımı (`analiz_gelismis.py`):**
   - **Sinyal Ön İşleme:** Sessiz kısımların kırpılması (`librosa.effects.trim`, top_db=20) ve 16 kHz alt-örnekleme (downsampling).
   - **Zaman/Frekans Öznitelikleri:** Root Mean Square (RMS) enerjisi, Zero-Crossing Rate (ZCR), Spectral Centroid, Spectral Bandwidth, Spectral Rolloff, Chroma STFT.
   - **MFCC, Delta & Delta-Delta:** 13 MFCC bileşeninin momentleri (Mean, Std, Min, Max) ile birlikte sesin zaman içindeki hız (Delta) ve ivme (Delta-Delta) değişimlerini temsil eden toplam **114 öznitelik** çıkarılmıştır.

     <img width="3000" height="2100" alt="image" src="https://github.com/user-attachments/assets/85808187-bec1-4673-8d87-0fed20a1c272" />
<img width="4800" height="1500" alt="image" src="https://github.com/user-attachments/assets/2697170a-a650-4958-a9fe-8ef172274cd8" />


2. **İstatistiksel Hipotez Testleri (`hipotez_testleri.py`):**
   - **Cinsiyet Farkı (Spectral Centroid):** Kadın ve erkek seslerinin spektral ağırlık merkezleri arasındaki fark Mann-Whitney U testi ile sınanmıştır ($U = 329290.0, p = 2.70 \times 10^{-29}$).
   - **Duygu Durumları Farkı (RMS Enerjisi):** Duygular arasındaki ses enerjisi değişimi Kruskal-Wallis H testi ile doğrulanmıştır ($H = 595.74, p = 2.01 \times 10^{-124}$).
  
     

3. **Boyut İndirgeme ve Makine Öğrenmesi (`ml_advanced_model.py`):**
   - **PCA:** 114 öznitelik üzerindeki varyans yapısı incelenmiştir.
   - **Model Karşılaştırması:** Zenginleştirilmiş öznitelik matrisi üzerinde Random Forest, Extra Trees, Gradient Boosting ve Support Vector Machine (SVM) modelleri eğitilmiştir.

---

## 📊 Makine Öğrenmesi Performansı

Eğitilen modeller arasında en yüksek başarım **RBF çekirdekli SVM (Support Vector Machine)** modeli ile elde edilmiştir:

| Model | Test Doğruluğu (Accuracy) |
| :--- | :--- |
| **SVM (RBF Kernel)** | **%78.21** |
| **Random Forest (300 Trees)** | **%73.21** |
| **Extra Trees Classifier** | **%70.36** |
| **Gradient Boosting** | **%69.29** |

### En İyi Model Sınıflandırma Raporu (SVM - %78.21 Accuracy)

```text
              precision    recall  f1-score   support

       Angry       0.89      0.89      0.89        37
        Calm       0.73      0.89      0.80        37
     Disgust       0.78      0.92      0.84        38
     Fearful       0.79      0.61      0.69        38
       Happy       0.79      0.70      0.74        37
     Neutral       0.72      0.72      0.72        18
         Sad       0.79      0.59      0.68        37
   Surprised       0.76      0.89      0.82        38

    accuracy                           0.78       280
   macro avg       0.78      0.78      0.77       280
weighted avg       0.78      0.78      0.78       280
