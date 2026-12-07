import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# 1. Veri Yükleme
df = pd.read_csv("ravdess_advanced_features.csv")
df = df.copy()  # PerformanceWarning engelleme

emotion_map = {
    1: 'Neutral', 2: 'Calm', 3: 'Happy', 4: 'Sad',
    5: 'Angry', 6: 'Fearful', 7: 'Disgust', 8: 'Surprised',
    '01': 'Neutral', '02': 'Calm', '03': 'Happy', '04': 'Sad',
    '05': 'Angry', '06': 'Fearful', '07': 'Disgust', '08': 'Surprised'
}
df['emotion_label'] = df['emotion_code'].map(emotion_map)

# Giriş Değişkenleri, Hedef Etiket ve Grup (Aktör ID)
drop_cols = ['file_name', 'actor_id', 'gender', 'emotion_code', 'emotion_label']
X = df.drop(columns=[col for col in drop_cols if col in df.columns])
y = df['emotion_label']
groups = df['actor_id']  # Konuşmacı grupları

# 2. GroupKFold (5-Fold Cross Validation - Aktör Bağımsız)
gkf = GroupKFold(n_splits=5)

models = {
    "SVM (RBF)": SVC(kernel='rbf', C=10.0, gamma='scale', random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42),
    "Extra Trees": ExtraTreesClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=42)
}

print("==================================================")
print("  SPEAKER-INDEPENDENT (GroupKFold) PERFORMANSLARI ")
print("==================================================\n")

best_overall_acc = 0
best_model_name = ""
best_y_true_all = []
best_y_pred_all = []

for name, model in models.items():
    fold_accuracies = []
    y_true_accumulated = []
    y_pred_accumulated = []
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Her fold içinde bağımsız ölçeklendirme (Data Leakage engelleme)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(acc)
        
        y_true_accumulated.extend(y_test)
        y_pred_accumulated.extend(y_pred)
        
    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    print(f"-> {name:<20}: Ortalama Accuracy = %{mean_acc*100:.2f} (± %{std_acc*100:.2f})")
    
    if mean_acc > best_overall_acc:
        best_overall_acc = mean_acc
        best_model_name = name
        best_y_true_all = y_true_accumulated
        best_y_pred_all = y_pred_accumulated

print(f"\nEn Başarılı Konuşmacı-Bağımsız Model: {best_model_name} (%{best_overall_acc * 100:.2f})")
print("\n--- Tüm Fold'ların Toplam Sınıflandırma Raporu ---")
print(classification_report(best_y_true_all, best_y_pred_all))

# 3. Karmaşıklık Matrisi (Confusion Matrix) Grafiği
plt.figure(figsize=(10, 7))
labels = sorted(y.unique())
cm = confusion_matrix(best_y_true_all, best_y_pred_all, labels=labels)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title(f"Speaker-Independent Confusion Matrix ({best_model_name} - %{best_overall_acc*100:.1f})")
plt.xlabel("Tahmin Edilen Sınıf")
plt.ylabel("Gerçek Sınıf")
plt.tight_layout()
plt.savefig("speaker_independent_confusion_matrix.png", dpi=300)
print("\nKarmaşıklık matrisi 'speaker_independent_confusion_matrix.png' olarak kaydedildi.")