import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Oluşturduğumuz özet CSV dosyasını okuyalım
df = pd.read_csv("ravdess_stats_summary.csv")

print("==================================================")
print("     RAVDESS İSTATİSTİKSEL HİPOTEZ TESTLERİ       ")
print("==================================================\n")

# --- TEST 1: Cinsiyetler Arasında Spektral Ağırlık Merkezi Farklı mı? ---
# H0: Erkek ve kadınların spektral ağırlık merkezleri eşittir.
# H1: Kadınların spektral ağırlık merkezi erkeklerden büyüktür.

female_cent = df[df["gender"] == "Female"]["spec_cent_mean"]
male_cent = df[df["gender"] == "Male"]["spec_cent_mean"]

# Normallik Testi (Shapiro-Wilk)
_, p_norm_f = stats.shapiro(female_cent)
_, p_norm_m = stats.shapiro(male_cent)

print("[1] CİNSİYET VE SPEKTRAL AĞIRLIK MERKEZİ (Spectral Centroid)")
if p_norm_f > 0.05 and p_norm_m > 0.05:
    # Parametrik t-Testi
    t_stat, p_val = stats.ttest_ind(female_cent, male_cent)
    print(f"-> İki Örneklem t-Testi Sonucu: t = {t_stat:.4f}, p = {p_val:.4e}")
else:
    # Non-Parametrik Mann-Whitney U Testi
    u_stat, p_val = stats.mannwhitneyu(female_cent, male_cent, alternative='greater')
    print(f"-> Mann-Whitney U Testi Sonucu: U = {u_stat:.4f}, p = {p_val:.4e}")

if p_val < 0.05:
    print("-> Karar: H0 REDDEDİLDİ. Cinsiyetler arasında istatistiksel olarak anlamlı fark vardır.\n")
else:
    print("-> Karar: H0 REDDEDİLEMEDİ. Cinsiyetler arasında anlamlı fark bulunamadı.\n")


# --- TEST 2: Duygu Durumları Arasında RMS (Ses Enerjisi) Farklı mı? ---
# H0: Tüm duygulardaki ortalama RMS ses enerjisi eşittir.
# H1: En az bir duygunun ses enerjisi diğerlerinden farklıdır.

print("[2] DUYGU DURUMLARI VE RMS SES ENERJİSİ (Kruskal-Wallis)")
emotion_groups = [group["rms_mean"].values for _, group in df.groupby("emotion_code")]

h_stat, p_val_emotion = stats.kruskal(*emotion_groups)
print(f"-> Kruskal-Wallis H Testi Sonucu: H = {h_stat:.4f}, p = {p_val_emotion:.4e}")

if p_val_emotion < 0.05:
    print("-> Karar: H0 REDDEDİLDİ. Duygu durumları arasında ses enerjisi bakımından anlamlı fark vardır.\n")
else:
    print("-> Karar: H0 REDDEDİLEMEDİ.\n")


# --- TEST 3: Spektral Öznitelikler Arası Korelasyon ---
print("[3] ÖZNİTELİKLER ARASI SPEARMAN KORELASYON MATRİSİ")
corr_cols = ["rms_mean", "zcr_mean", "spec_cent_mean", "spec_bw_mean", "skewness", "kurtosis"]
corr_matrix = df[corr_cols].corr(method="spearman")
print(corr_matrix.round(3))


# --- 4. Grafik Kaydetme ---
plt.figure(figsize=(12, 5))

# Sol Grafik: Cinsiyete Göre Spectral Centroid Boxplot
plt.subplot(1, 2, 1)
sns.boxplot(x="gender", y="spec_cent_mean", data=df, hue="gender", palette="Set2", legend=False)
plt.title("Cinsiyete Göre Spektral Ağırlık Merkezi (Hz)")
plt.xlabel("Cinsiyet")
plt.ylabel("Spectral Centroid Mean")

# Sağ Grafik: Duygu Kodlarına Göre RMS Enerji Boxplot
plt.subplot(1, 2, 2)
sns.boxplot(x="emotion_code", y="rms_mean", data=df, hue="emotion_code", palette="coolwarm", legend=False)
plt.title("Duygu Kodlarına Göre RMS Enerjisi")
plt.xlabel("Duygu Kodu (01: Neutral, 05: Angry vb.)")
plt.ylabel("RMS Mean")

plt.tight_layout()
plt.savefig("ravdess_analiz_grafikleri.png", dpi=300)
print("\nAnaliz grafikleri 'ravdess_analiz_grafikleri.png' dosyasına kaydedildi.")