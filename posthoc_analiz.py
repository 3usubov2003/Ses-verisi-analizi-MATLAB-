import pandas as pd
import scipy.stats as stats
import scikit_posthocs as sp
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Veri setini okuma
df = pd.read_csv("ravdess_stats_summary.csv")

emotion_map = {
    1: 'Neutral', 2: 'Calm', 3: 'Happy', 4: 'Sad',
    5: 'Angry', 6: 'Fearful', 7: 'Disgust', 8: 'Surprised',
    '01': 'Neutral', '02': 'Calm', '03': 'Happy', '04': 'Sad',
    '05': 'Angry', '06': 'Fearful', '07': 'Disgust', '08': 'Surprised'
}
df['emotion_name'] = df['emotion_code'].map(emotion_map)

# 2. Dunn's Testi (Bonferroni Düzeltmeli)
dunn_df = sp.posthoc_dunn(df, val_col='rms_mean', group_col='emotion_name', p_adjust='bonferroni')

print("==================================================")
print("     DUYGU ÇİFTLERİ ARASI DUNN'S TESTİ (p-adj)    ")
print("==================================================\n")
print(dunn_df.round(4))

# 3. Anlamlı Derecede Farklı Olan İkilileri Listeleme
print("\n--- ANLAMLI DERECEDE FARKLI DUYGU ÇİFTLERİ (p < 0.05) ---")
significant_pairs = []
emotions = dunn_df.columns

for i in range(len(emotions)):
    for j in range(i + 1, len(emotions)):
        p_val = dunn_df.iloc[i, j]
        if p_val < 0.05:
            significant_pairs.append((emotions[i], emotions[j], p_val))

# p-değerine göre küçükten büyüğe sırala
significant_pairs.sort(key=lambda x: x[2])

for e1, e2, p_val in significant_pairs:
    print(f"* {e1:<10} - {e2:<10} : p_adj = {p_val:.4e}")

# 4. Heatmap Grafiği Oluşturma ve Kaydetme
plt.figure(figsize=(10, 8))
sns.heatmap(dunn_df < 0.05, annot=dunn_df.round(3), cmap='Reds', cbar=False, fmt='.3f')
plt.title("Dunn's Test p-değerleri Matrix (Kırmızı = Anlamlı Fark p < 0.05)")
plt.tight_layout()
plt.savefig("dunn_test_matrix.png", dpi=300)
print("\nIsı haritası 'dunn_test_matrix.png' olarak kaydedildi.")