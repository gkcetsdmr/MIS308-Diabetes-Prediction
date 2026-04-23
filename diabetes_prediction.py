
# ============================================================
# MIS 308 - Data Science Project
# Diabetes Prediction from Medical Records
# ============================================================
# Dataset: Predict Diabetes From Medical Records (Kaggle)
# Source: https://www.kaggle.com/datasets/whenamancodes/predict-diabities
# ============================================================

# --- 1. IMPORTS ---
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve,
                             precision_score, recall_score, f1_score)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

import os

# ============================================================
# Output directory for plots
# ============================================================
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATA
# ============================================================
print("=" * 60)
print("MIS 308 - Diabetes Prediction Project")
print("=" * 60)

# Try to load from local file first, else use built-in data
try:
    df = pd.read_csv("diabetes.csv")
    print(f"[OK] 'diabetes.csv' loaded from disk. Shape: {df.shape}")
except FileNotFoundError:
    print("[INFO] 'diabetes.csv' not found locally. Using embedded Pima Indians Diabetes dataset...")
    # Pima Indians Diabetes Dataset - embedded as fallback
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    cols = ['Pregnancies','Glucose','BloodPressure','SkinThickness',
            'Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']
    df = pd.read_csv(url, header=None, names=cols)
    print(f"[OK] Dataset fetched from URL. Shape: {df.shape}")

# ============================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
print("\n--- Basic Info ---")
print(df.head(10).to_string())
print(f"\nShape: {df.shape}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nDescriptive Statistics:\n{df.describe().to_string()}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nClass Distribution:\n{df['Outcome'].value_counts()}")
print(f"Diabetic Rate: {df['Outcome'].mean()*100:.1f}%")

# ---- Plot 1: Class Distribution ----
fig, ax = plt.subplots(figsize=(7, 5))
counts = df['Outcome'].value_counts()
colors = ['#3498db', '#e74c3c']
bars = ax.bar(['No Diabetes (0)', 'Diabetes (1)'], counts.values, color=colors, edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f'{val}\n({val/len(df)*100:.1f}%)', ha='center', va='bottom', fontweight='bold', fontsize=12)
ax.set_title('Class Distribution: Diabetes vs No Diabetes', fontsize=14, fontweight='bold', pad=15)
ax.set_ylabel('Number of Patients', fontsize=12)
ax.set_ylim(0, max(counts.values) * 1.2)
ax.grid(axis='y', alpha=0.4)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/01_class_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/01_class_distribution.png")

# ---- Plot 2: Feature Distributions ----
features = ['Pregnancies','Glucose','BloodPressure','SkinThickness',
            'Insulin','BMI','DiabetesPedigreeFunction','Age']
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
fig.suptitle('Feature Distributions by Diabetes Outcome', fontsize=16, fontweight='bold', y=1.01)
axes = axes.flatten()
for i, feat in enumerate(features):
    ax = axes[i]
    for outcome, color, label in [(0, '#3498db', 'No Diabetes'), (1, '#e74c3c', 'Diabetes')]:
        data = df[df['Outcome'] == outcome][feat]
        ax.hist(data, bins=25, alpha=0.65, color=color, label=label, edgecolor='white')
    ax.set_title(feat, fontsize=12, fontweight='bold')
    ax.set_xlabel('Value', fontsize=10)
    ax.set_ylabel('Count', fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/02_feature_distributions.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/02_feature_distributions.png")

# ---- Plot 3: Correlation Heatmap ----
fig, ax = plt.subplots(figsize=(10, 8))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
            ax=ax, square=True, linewidths=0.5, cbar_kws={'shrink': 0.8},
            annot_kws={'size': 10})
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/03_correlation_heatmap.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/03_correlation_heatmap.png")

# ---- Plot 4: Boxplots ----
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
fig.suptitle('Boxplot: Feature vs Diabetes Outcome', fontsize=16, fontweight='bold')
axes = axes.flatten()
for i, feat in enumerate(features):
    ax = axes[i]
    data_no = df[df['Outcome'] == 0][feat]
    data_yes = df[df['Outcome'] == 1][feat]
    bp = ax.boxplot([data_no, data_yes], patch_artist=True,
                    labels=['No Diabetes', 'Diabetes'],
                    medianprops={'color': 'black', 'linewidth': 2})
    bp['boxes'][0].set_facecolor('#3498db')
    bp['boxes'][1].set_facecolor('#e74c3c')
    for patch in bp['boxes']:
        patch.set_alpha(0.75)
    ax.set_title(feat, fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/04_boxplots.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/04_boxplots.png")

# ============================================================
# 4. DATA PREPROCESSING
# ============================================================
print("\n--- Data Preprocessing ---")

# Replace 0s with NaN for medical features that can't be 0
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df_clean = df.copy()
for col in zero_cols:
    n_zeros = (df_clean[col] == 0).sum()
    print(f"  {col}: {n_zeros} zero values -> replaced with median")
    df_clean[col] = df_clean[col].replace(0, np.nan)
    df_clean[col].fillna(df_clean[col].median(), inplace=True)

print("\nAfter cleaning - descriptive stats:")
print(df_clean.describe().to_string())

# Features and target
X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nTrain set: {X_train.shape[0]} samples")
print(f"Test  set: {X_test.shape[0]} samples")

# Feature Scaling
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
X_all_sc   = scaler.transform(X)

print("[OK] Standard scaling applied.")

# ============================================================
# 5. MODEL TRAINING & EVALUATION
# ============================================================
print("\n--- Model Training ---")

models = {
    "Logistic Regression":    LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":          DecisionTreeClassifier(random_state=42, max_depth=6),
    "Random Forest":          RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting":      GradientBoostingClassifier(n_estimators=200, random_state=42),
    "SVM (RBF Kernel)":       SVC(kernel='rbf', probability=True, random_state=42),
    "K-Nearest Neighbors":    KNeighborsClassifier(n_neighbors=9),
    "Naive Bayes":            GaussianNB(),
}

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

results = []
trained_models = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    trained_models[name] = model
    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:, 1]
    cv_scores = cross_val_score(model, X_all_sc, y, cv=cv, scoring='accuracy')
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_proba)
    cv_m = cv_scores.mean()
    cv_s = cv_scores.std()
    results.append({
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1,
        'AUC-ROC': auc,
        'CV Accuracy': cv_m,
        'CV Std': cv_s,
    })
    print(f"  [{name:25s}]  Acc={acc:.4f}  AUC={auc:.4f}  CV={cv_m:.4f}(±{cv_s:.4f})")

results_df = pd.DataFrame(results).sort_values('AUC-ROC', ascending=False)
print("\n=== FULL RESULTS TABLE ===")
print(results_df.to_string(index=False))

# ---- Plot 5: Model Comparison Bar Chart ----
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
x = np.arange(len(results_df))
width = 0.15
fig, ax = plt.subplots(figsize=(16, 7))
palette = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']
for i, metric in enumerate(metrics):
    bars = ax.bar(x + i * width, results_df[metric], width, label=metric,
                  color=palette[i], edgecolor='white', alpha=0.88)
ax.set_xticks(x + width * 2)
ax.set_xticklabels(results_df['Model'], rotation=25, ha='right', fontsize=10)
ax.set_ylim(0, 1.15)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Comparison: All Metrics', fontsize=15, fontweight='bold', pad=15)
ax.legend(loc='upper right', fontsize=10)
ax.axhline(y=0.8, color='gray', linestyle='--', alpha=0.5, linewidth=1)
ax.grid(axis='y', alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/05_model_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/05_model_comparison.png")

# ---- Plot 6: ROC Curves ----
fig, ax = plt.subplots(figsize=(10, 8))
colors_roc = ['#e74c3c','#3498db','#2ecc71','#f39c12','#9b59b6','#1abc9c','#e67e22']
for (name, model), color in zip(trained_models.items(), colors_roc):
    y_proba = model.predict_proba(X_test_sc)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', color=color, linewidth=2)
ax.plot([0,1],[0,1],'k--', linewidth=1.5, alpha=0.6, label='Random Classifier')
ax.fill_between([0,1],[0,1], alpha=0.05, color='gray')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - All Models', fontsize=14, fontweight='bold', pad=15)
ax.legend(loc='lower right', fontsize=9, framealpha=0.9)
ax.grid(alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/06_roc_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/06_roc_curves.png")

# ---- Plot 7: Confusion Matrices for Top 3 Models ----
top3 = results_df.head(3)['Model'].tolist()
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Confusion Matrices - Top 3 Models', fontsize=14, fontweight='bold')
for ax, name in zip(axes, top3):
    model = trained_models[name]
    y_pred = model.predict(X_test_sc)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'],
                linewidths=1, linecolor='white',
                annot_kws={'size': 14, 'weight': 'bold'})
    ax.set_title(name, fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel('Predicted', fontsize=10)
    ax.set_ylabel('Actual', fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/07_confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/07_confusion_matrices.png")

# ---- Plot 8: Feature Importance (Random Forest) ----
rf_model = trained_models["Random Forest"]
importances = rf_model.feature_importances_
feat_names = X.columns
sorted_idx = np.argsort(importances)[::-1]
fig, ax = plt.subplots(figsize=(10, 6))
palette_fi = sns.color_palette("viridis", len(feat_names))
bars = ax.barh(range(len(feat_names)), importances[sorted_idx[::-1]], 
               color=[palette_fi[i] for i in range(len(feat_names))], edgecolor='white')
ax.set_yticks(range(len(feat_names)))
ax.set_yticklabels([feat_names[i] for i in sorted_idx[::-1]], fontsize=11)
ax.set_xlabel('Feature Importance Score', fontsize=12)
ax.set_title('Feature Importance - Random Forest', fontsize=14, fontweight='bold', pad=15)
for bar, val in zip(bars, importances[sorted_idx[::-1]]):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=10)
ax.grid(axis='x', alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/08_feature_importance.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/08_feature_importance.png")

# ---- Plot 9: Cross-Validation Scores ----
fig, ax = plt.subplots(figsize=(12, 6))
model_names = results_df['Model'].tolist()
cv_means = results_df['CV Accuracy'].tolist()
cv_stds  = results_df['CV Std'].tolist()
x_pos = np.arange(len(model_names))
bars = ax.bar(x_pos, cv_means, yerr=cv_stds, capsize=7,
              color=sns.color_palette("rocket", len(model_names)),
              edgecolor='white', error_kw={'linewidth': 2, 'ecolor': '#2c3e50'})
for bar, val in zip(bars, cv_means):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
            f'{val:.3f}', ha='center', fontsize=10, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(model_names, rotation=30, ha='right', fontsize=10)
ax.set_ylim(0, 1.1)
ax.set_ylabel('10-Fold CV Accuracy', fontsize=12)
ax.set_title('Cross-Validation Accuracy (10-Fold StratifiedKFold)', fontsize=14, fontweight='bold', pad=15)
ax.axhline(y=0.8, color='gray', linestyle='--', alpha=0.5)
ax.grid(axis='y', alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/09_crossvalidation.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {OUTPUT_DIR}/09_crossvalidation.png")

# ============================================================
# 6. HYPERPARAMETER TUNING (Best Model)
# ============================================================
print("\n--- Hyperparameter Tuning (Random Forest) ---")
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 5, 10, 15],
    'min_samples_split': [2, 5, 10],
    'max_features': ['sqrt', 'log2']
}
gs = GridSearchCV(RandomForestClassifier(random_state=42),
                  param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=0)
gs.fit(X_train_sc, y_train)
best_rf = gs.best_estimator_
y_pred_best  = best_rf.predict(X_test_sc)
y_proba_best = best_rf.predict_proba(X_test_sc)[:, 1]
print(f"Best Params: {gs.best_params_}")
print(f"Best CV AUC: {gs.best_score_:.4f}")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Test AUC-ROC:  {roc_auc_score(y_test, y_proba_best):.4f}")
print("\nClassification Report (Tuned Random Forest):")
print(classification_report(y_test, y_pred_best, target_names=['No Diabetes', 'Diabetes']))

# ============================================================
# 7. FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("FINAL RESULTS SUMMARY")
print("=" * 60)
best_model_name = results_df.iloc[0]['Model']
best_row = results_df.iloc[0]
print(f"Best Model    : {best_model_name}")
print(f"Accuracy      : {best_row['Accuracy']:.4f} ({best_row['Accuracy']*100:.2f}%)")
print(f"Precision     : {best_row['Precision']:.4f}")
print(f"Recall        : {best_row['Recall']:.4f}")
print(f"F1-Score      : {best_row['F1-Score']:.4f}")
print(f"AUC-ROC       : {best_row['AUC-ROC']:.4f}")
print(f"CV Accuracy   : {best_row['CV Accuracy']:.4f} (±{best_row['CV Std']:.4f})")
print("=" * 60)
print(f"\nAll plots saved to './{OUTPUT_DIR}/' folder.")
print("\nProject completed successfully!")
