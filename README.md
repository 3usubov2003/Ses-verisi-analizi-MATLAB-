# RAVDESS Ses Verisi Analizi ve Konuşmacıdan Bağımsız Duygu Sınıflandırma (SER)

Bu proje, **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song) konuşma veri seti üzerinde akustik ve spektral öznitelik çıkarımı, parametrik olmayan hipotez testleri, Bonferroni düzeltmeli post-hoc analizi, Temel Bileşenler Analizi (PCA) ve **konuşmacıdan bağımsız (Speaker-Independent)** Makine Öğrenmesi (ML) modelleri ile Duygu Tanıma (Speech Emotion Recognition) süreçlerini kapsamaktadır.

---

## 🏗️ Proje Mimarisi ve Yöntem

Proje 4 temel aşamadan oluşmaktadır:

1. **Gelişmiş Öznitelik Çıkarımı (`analiz_gelismis.py`):**
   - **Sinyal Ön İşleme:** Sessiz kısımların kırpılması (`librosa.effects.trim`, `top_db=20`) ve 16 kHz alt-örnekleme (downsampling).
   - **Zaman/Frekans Öznitelikleri:** Root Mean Square (RMS) enerjisi, Zero-Crossing Rate (ZCR), Spectral Centroid, Spectral Bandwidth, Spectral Rolloff, Chroma STFT.
   - **MFCC, Delta & Delta-Delta:** 13 MFCC bileşeninin istatistiksel momentleri (Mean, Std, Min, Max) ile birlikte sesin zaman içindeki hız (Delta) ve ivme (Delta-Delta) değişimlerini temsil eden toplam **114 öznitelik** çıkarılmıştır.

2. **İstatistiksel Hipotez ve Post-Hoc Analizleri (`hipotez_testleri.py` & `posthoc_analiz.py`):**
   - **Cinsiyet Farkı (Spectral Centroid):** Kadın ve erkek konuşmacıların spektral ağırlık merkezleri Mann-Whitney U testi ile sınanmış ve anlamlı bir fark bulunmuştur ($U = 329290.0, p = 2.70 \times 10^{-29}$).
   - **Duygu Durumları Farkı (RMS Enerjisi):** Duygular arasındaki ses enerjisi değişimi Kruskal-Wallis H testi ile doğrulanmıştır ($H = 595.74, p = 2.01 \times 10^{-124}$).
   - **Dunn's Post-Hoc Testi (Bonferroni Düzeltmeli):** 28 duygu çifti ikili olarak karşılaştırılmış, 24 çift arasında $p_{adj} < 0.05$ düzeyinde anlamlı fark bulunmuştur. `Calm - Neutral` ($p_{adj} = 1.0$) ve `Fearful - Happy` ($p_{adj} = 1.0$) çiftleri arasında genlik profili açısından fark olmadığı matematiksel olarak kanıtlanmıştır.

3. **Boyut İndirgeme (`ml_pca_analiz.py`):**
   - PCA uygulanarak ilk 2 temel bileşenin (PC1 & PC2) toplam varyansın **%61.26**'sını tek başına açıkladığı gösterilmiştir.

4. **Konuşmacıdan Bağımsız Doğrulama (`ml_advanced_model.py`):**
   - Data Leakage (Veri Sızıntısı) riskini önlemek amacıyla **GroupKFold (5-Fold Cross Validation)** yöntemi kullanılarak konuşmacı-bağımsız (Leave-Actors-Out) değerlendirme yapılmıştır.

---
<img width="3000" height="2100" alt="image" src="https://github.com/user-attachments/assets/82bea4d3-5f69-43fc-acb3-68409cf11302" />
<img width="3000" height="2400" alt="image" src="https://github.com/user-attachments/assets/c0556ff5-eda0-45b4-b639-1a025b4d6324" />
<img width="3600" height="1500" alt="image" src="https://github.com/user-attachments/assets/3ea8e9b3-597f-427d-93f6-1f2e5cef3ae4" />
<img width="3000" height="2100" alt="image" src="https://github.com/user-attachments/assets/c3437433-7a60-4d74-960d-43372fe287fb" />
<img width="4800" height="1500" alt="image" src="https://github.com/user-attachments/assets/7eaaa718-706c-401e-ac58-e7012774b224" />


## 📊 Makine Öğrenmesi Performansı

Konuşmacıdan bağımsız (Speaker-Independent / GroupKFold) testlerde elde edilen ortalama doğruluk değerleri aşağıdadır:

| Model | Ortalama Accuracy (GroupKFold) | Standart Sapma |
| :--- | :---: | :---: |
| **SVM (RBF Kernel)** | **%53.24** | **± %4.45** |
| **Gradient Boosting** | **%49.79** | **± %3.37** |
| **Extra Trees Classifier** | **%49.74** | **± %3.47** |
| **Random Forest (300 Trees)** | **%48.54** | **± %3.84** |

> **Not:** 8 sınıflı bir duygu tanırma probleminde şans eseri doğru tahmin oranı **%12.5**'tir. En iyi modelimiz (SVM), modelin daha önce hiç karşılaşmadığı yabancı bir konuşmacının sesinden **%53.24** doğruluk (rastgele tahminin 4.25 katı) yakalamıştır. Rastgele train/test ayrımında ise aynı model %78.21 başarıma ulaşmaktadır.

### Konuşmacıdan Bağımsız Sınıflandırma Raporu (SVM - %53.24 Accuracy)

```text
              precision    recall  f1-score   support

       Angry       0.65      0.69      0.67       184
        Calm       0.66      0.64      0.65       184
     Disgust       0.58      0.67      0.62       192
     Fearful       0.44      0.54      0.48       188
       Happy       0.44      0.41      0.42       184
     Neutral       0.51      0.35      0.41        92
         Sad       0.40      0.40      0.40       184
   Surprised       0.60      0.50      0.54       192
    accuracy                           0.54      1400
   macro avg       0.53      0.52      0.52      1400
weighted avg       0.54      0.54      0.53      1400



   macro avg       0.53      0.52      0.52      1400
weighted avg       0.54      0.54      0.53      1400
