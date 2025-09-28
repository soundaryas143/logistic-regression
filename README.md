# Logistic Regression Classification – Breast Cancer Dataset

## 📌 Project Overview

This project demonstrates how to build a **binary classification model** using **Logistic Regression** on the **Breast Cancer Wisconsin Dataset**.
The goal is to classify tumors as **Malignant (M)** or **Benign (B)** based on various cell nucleus features.

---

## 🛠️ Tools & Libraries

* Python 3.x
* NumPy
* Pandas
* Matplotlib / Seaborn (for visualization)
* Scikit-learn (for ML model & metrics)

---

## 📂 Dataset

The dataset used is **Breast Cancer Wisconsin (Diagnostic)**.

* File name: `data.csv`
* Source: [Kaggle Dataset](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
* Target column: `diagnosis`

  * `M` = Malignant → encoded as **1**
  * `B` = Benign → encoded as **0**

---

## 🚀 Steps Implemented

1. **Load Dataset** → read `data.csv` using Pandas.
2. **Preprocessing** → remove unnecessary columns (`id`, `Unnamed: 32`), encode target.
3. **Train/Test Split** → 80% training, 20% testing.
4. **Feature Scaling** → Standardize input features using `StandardScaler`.
5. **Model Training** → Fit Logistic Regression with scikit-learn.
6. **Evaluation** → Confusion Matrix, Classification Report (Precision, Recall, F1), ROC Curve & AUC score.
7. **Threshold Tuning** → Adjust decision threshold (e.g., 0.4 instead of default 0.5).
8. **Sigmoid Function** → Visualize how logistic regression maps inputs to probabilities.

---

## 📊 Sample Outputs

* **Confusion Matrix Heatmap**
* **ROC Curve with AUC score**
* **Classification Report** (Precision, Recall, F1-score, Accuracy)
* **Sigmoid function plot**

---

## ▶️ How to Run

1. Clone the repository:

   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```
2. Install dependencies:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn
   ```
3. Make sure the dataset file `data.csv` is in the project folder.
4. Run the script:

   ```bash
   python logistic_regression.py
   ```

---

## 📌 Example Results

* Accuracy: ~95%
* AUC Score: ~0.99

---

## 📜 License

This project is for **educational purposes** only.
Dataset credit: UCI ML Repository & Kaggle contributors.
