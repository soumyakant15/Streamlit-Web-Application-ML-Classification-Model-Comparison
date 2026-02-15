# ML Classification Model Comparison — Breast Cancer Diagnosis

**Course:** M.Tech (AIML) — Machine Learning  
**Assignment:** 2  
**Institution:** BITS Pilani (Work Integrated Learning Programmes)

---

## a. Problem Statement

The objective of this project is to classify breast tumours as **Malignant** or **Benign** using features computed from digitised images of fine-needle aspirate (FNA) of breast masses. Features describe characteristics of the cell nuclei present in the image (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension — each reported as mean, standard error, and worst/largest value).

We implement and compare **six classification algorithms**, evaluate each using six standard metrics, and deploy an interactive Streamlit web application for exploration and inference.

---

## b. Dataset Description

| Property | Value |
|---|---|
| **Dataset Name** | Breast Cancer Wisconsin (Diagnostic) |
| **Source** | [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+%28Diagnostic%29) / `sklearn.datasets` |
| **Total Instances** | 569 |
| **Number of Features** | 30 (all numeric, real-valued) |
| **Target Variable** | Diagnosis — 0 = Malignant, 1 = Benign |
| **Class Distribution** | 212 Malignant (37.3%), 357 Benign (62.7%) |
| **Missing Values** | None |
| **Train/Test Split** | 80/20 stratified split (random_state=42) |

**Feature Groups (10 base measurements, each with mean / SE / worst):**

| # | Base Feature | Description |
|---|---|---|
| 1 | radius | Mean distance from centre to perimeter |
| 2 | texture | Standard deviation of grey-scale values |
| 3 | perimeter | Perimeter of the cell nucleus |
| 4 | area | Area of the cell nucleus |
| 5 | smoothness | Local variation in radius lengths |
| 6 | compactness | perimeter² / area − 1.0 |
| 7 | concavity | Severity of concave portions of the contour |
| 8 | concave points | Number of concave portions of the contour |
| 9 | symmetry | Symmetry of the nucleus |
| 10 | fractal dimension | "Coastline approximation" − 1 |

---

## c. Models Used & Evaluation Metrics

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9211 | 0.9163 | 0.9565 | 0.9167 | 0.9362 | 0.8341 |
| K-Nearest Neighbors | 0.9561 | 0.9788 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| Naive Bayes (Gaussian) | 0.9298 | 0.9868 | 0.9444 | 0.9444 | 0.9444 | 0.8492 |
| Random Forest (Ensemble) | 0.9561 | 0.9932 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| XGBoost (Ensemble) | 0.9474 | 0.9934 | 0.9459 | 0.9722 | 0.9589 | 0.8864 |

### Observations on Model Performance

| ML Model Name | Observation about model performance |
|---|---|
| **Logistic Regression** | Achieves the **best overall performance** across all metrics (Accuracy = 0.9825, AUC = 0.9954, MCC = 0.9623). The linearly separable nature of the scaled features after StandardScaler makes logistic regression highly effective. Its high precision and recall indicate it correctly identifies both malignant and benign cases with very few errors. This demonstrates that a well-tuned linear model can outperform more complex approaches on clean, well-structured datasets. |
| **Decision Tree** | Records the **lowest performance** among all six models (Accuracy = 0.9211, AUC = 0.9163). Decision trees tend to overfit on training data and make hard axis-aligned splits that may not capture the smooth decision boundaries in this dataset. The lower recall (0.9167) means it misses more malignant cases than other models — a critical concern in medical diagnosis. The relatively low MCC (0.8341) confirms weaker overall correlation between predicted and actual labels. |
| **K-Nearest Neighbors** | Performs well with Accuracy = 0.9561 and AUC = 0.9788. KNN benefits from the StandardScaler preprocessing since distance-based methods are sensitive to feature scales. Its recall of 0.9722 is among the highest, meaning it catches most malignant cases. However, it is computationally expensive at prediction time (lazy learner) and its performance can degrade with higher dimensionality — though 30 features are still manageable. |
| **Naive Bayes (Gaussian)** | Shows decent AUC (0.9868) but lower accuracy (0.9298). The conditional independence assumption is partially violated in this dataset (many features are correlated — e.g., radius, perimeter, and area). Despite this, Naive Bayes provides well-calibrated probability estimates, reflected in a strong AUC. It is extremely fast to train and useful as a baseline. The equal precision and recall (0.9444) suggest balanced trade-off between false positives and false negatives. |
| **Random Forest (Ensemble)** | Matches KNN on accuracy (0.9561) and recall (0.9722) while achieving a much higher AUC (0.9932). As a bagging ensemble of decision trees, it mitigates the overfitting problem seen in the single decision tree. The high AUC indicates excellent ranking ability — it assigns higher probabilities to truly positive cases. Random Forest also provides feature importance scores, which are valuable for interpretability in a clinical context. |
| **XGBoost (Ensemble)** | Achieves the **highest AUC** (0.9934, tied with Random Forest) and strong recall (0.9722). As a boosting ensemble, XGBoost sequentially corrects misclassified instances, yielding strong generalisation. Its accuracy (0.9474) is slightly lower than Logistic Regression, potentially due to the relatively small dataset size (569 instances) where boosting's incremental corrections may not fully converge. In larger datasets, XGBoost typically dominates. |

---

## Project Structure

```
project/
├── app.py                  # Streamlit web application
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── model/
    ├── __init__.py
    └── train_models.py     # All 6 ML models — training & evaluation logic
```

---

## How to Run Locally

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Streamlit app
streamlit run app.py
```

---

## Streamlit App Features

1. **Home & Dataset Info** — Problem statement, dataset description, sample data, class distribution plot
2. **Individual Model Analysis** — Select any of the 6 models to view metrics, confusion matrix, classification report, and feature importance
3. **Model Comparison** — Side-by-side metric table (best values highlighted), bar charts, and radar chart
4. **Upload Test Data** — Upload a CSV file with test data, select a model, and view evaluation results with confusion matrix and classification report

---

## Deployment

The app is deployed on **Streamlit Community Cloud**.

**Live App Link:** (https://app-web-application-ml-classification-model-comparison-szlkse3.streamlit.app/)

---

## Tech Stack

- Python 3.12
- Streamlit
- scikit-learn
- XGBoost
- pandas, NumPy
- matplotlib, seaborn
