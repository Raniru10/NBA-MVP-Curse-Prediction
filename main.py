import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

print("--- Machine Learning Pipeline: The MVP Curse ---")

# ==========================================
# 1. טעינה וניקוי נתונים
# ==========================================
print("[*] Loading and cleaning data...")
file_path = r"/Users/ranirubin/Downloads/NBA Finals and MVP.csv"
df = pd.read_csv(file_path, encoding='latin-1')
df = df.dropna().copy()

# ==========================================
# 2.  מאפיינים (Feature Engineering)
# ==========================================
print("[*] Performing Feature Engineering...")

# יצירת משתנה המטרה (Target): 1 אם קבוצת ה-MVP זכתה באליפות, 0 אם לא
df['MVP_Won_Ring'] = (df['MVP Team'] == df['NBA Champion']).astype(int)

# יצירת מאפיין של עשור כדי לתפוס יותר
df['Decade'] = (df['Year'] // 10) * 10

# בחירת מאפיינים  של המודל
features = ['MVP Height (m)', 'MVP Position', 'Decade']
X = df[features]
y = df['MVP_Won_Ring']

# One-Hot Encoding: המרת עמדות השחקן לטבלה של 0 ו-1
X = pd.get_dummies(X, columns=['MVP Position'])

# ==========================================
# 3. אימון מודל  (Random Forest)
# ==========================================
print("[*] Training the Random Forest Model...")

# חלוקה ל-80% אימון ו-20% מבחן עם random_state
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# הקמת 100 עצי החלטה ואימון המודל
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf_model.fit(X_train, y_train)

# ביצוע התחזית על קבוצת המבחן שהמודל לא ראה
y_pred = rf_model.predict(X_test)

# ==========================================
# 4. הערכת ביצועים ומטריצת בלבול
# ==========================================
print("\n--- Model Evaluation ---")
acc = accuracy_score(y_test, y_pred)
print(f"Overall Accuracy: {acc * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# ==========================================
# 5.  גרפים
# ==========================================
print("[*] Generating visual reports...")
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

#   מטריצת בלבול
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Predicted: No Ring', 'Predicted: Won Ring'],
            yticklabels=['Actual: No Ring', 'Actual: Won Ring'],
            ax=axes[0])
axes[0].set_title('Confusion Matrix: Prediction vs Reality', fontsize=14, fontweight='bold')
axes[0].tick_params(axis='y', rotation=0)

#  חשיבות מאפיינים ---
# חיבור השמות של העמודות לציונים שהמודל חילק להן
feature_importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)

# שימוש ב-hue כדי למנוע את אזהרת ה-FutureWarning
sns.barplot(x=feature_importances.values, y=feature_importances.index,
            hue=feature_importances.index, palette='magma', legend=False, ax=axes[1])
axes[1].set_title('Feature Importance: What drives a Championship?', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Importance Score', fontsize=12)
axes[1].set_ylabel('Features', fontsize=12)

plt.tight_layout()
plt.show()

print("\n--- Pipeline Finished Successfully ---")