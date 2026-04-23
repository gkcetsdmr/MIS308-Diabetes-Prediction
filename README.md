# 🩺 MIS 308 - Diabetes Prediction from Medical Records

> **MIS 308 Data Science** | 2025-2026 Spring Semester  
> **Dataset**: [Predict Diabetes From Medical Records – Kaggle](https://www.kaggle.com/datasets/whenamancodes/predict-diabities)

---

## 📋 Project Overview

This project predicts whether a patient has **diabetes** based on 8 medical measurements using **7 different Machine Learning algorithms**.

## 📊 Dataset

- **768 patients** (Pima Indians Diabetes Database)
- **8 features**: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
- **Target**: Outcome (0 = No Diabetes, 1 = Diabetes)

## 🤖 Algorithms Compared

| Algorithm | AUC-ROC | Accuracy |
|---|---|---|
| **Gradient Boosting** ⭐ | **0.826** | **75.97%** |
| Random Forest | 0.816 | 74.03% |
| Logistic Regression | 0.813 | 70.78% |
| SVM (RBF) | 0.796 | 74.03% |
| K-Nearest Neighbors | 0.795 | 74.03% |
| Decision Tree | 0.790 | 74.68% |
| Naive Bayes | 0.765 | 70.13% |

## 📁 Files

| File | Description |
|---|---|
| `MIS308_Diabetes_Prediction.ipynb` | Main Jupyter Notebook |
| `diabetes_prediction.py` | Python script version |
| `diabetes.csv` | Dataset (place here before running) |
| `outputs/` | Generated plots and visualizations |
| `PROJECT_REPORT.md` | Full project report |

## 🚀 How to Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
jupyter notebook MIS308_Diabetes_Prediction.ipynb
```

Or run the Python script directly:
```bash
python diabetes_prediction.py
```

## 📈 Key Results

- **Best Model**: Gradient Boosting (AUC-ROC: 0.826)
- **Most Important Feature**: Glucose level
- **Cross-Validation**: 10-fold Stratified KFold used throughout
- **Preprocessing**: Zero-value imputation with median for medical features

---

*MIS 308 Data Science | Ostim Teknik Üniversitesi*
