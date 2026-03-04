# Loan Payback Prediction using Machine Learning

## Project Overview

This project focuses on predicting whether a borrower will repay a loan using machine learning techniques.  
The dataset contains financial and demographic attributes of borrowers, and the goal is to build a predictive model capable of distinguishing between loans that will be repaid and those that may default.

The project follows a complete **end-to-end data science workflow**, including exploratory data analysis, feature engineering, model training, and evaluation.

The final model achieved an **ROC-AUC score of ~0.92** using LightGBM with stratified cross-validation.

---

## Dataset

The dataset contains **593,994 training samples** and **254,569 test samples** with the following features:

| Feature | Description |
|------|------|
| annual_income | Borrower's annual income |
| debt_to_income_ratio | Ratio of debt to income |
| credit_score | Creditworthiness score |
| loan_amount | Amount of loan issued |
| interest_rate | Loan interest rate |
| gender | Borrower's gender |
| marital_status | Marital status |
| education_level | Educational background |
| employment_status | Employment category |
| loan_purpose | Purpose of loan |
| grade_subgrade | Lending risk grade |
| loan_paid_back | Target variable (1 = repaid, 0 = default) |

---

## Project Workflow

### 1. Data Exploration (EDA)

Exploratory analysis was conducted to understand the structure and distribution of the data.

Key steps included:

- Dataset inspection
- Target distribution analysis
- Numerical feature distributions
- Outlier detection using boxplots
- Categorical feature analysis
- Correlation analysis

The dataset shows a **class imbalance**, with approximately **80% of loans being repaid**.

---

### 2. Risk Analysis

Risk curves were constructed to understand how repayment probability varies across financial indicators.

Key observations:

- Higher **credit scores** correspond to higher repayment probability.
- Higher **debt-to-income ratios** increase default risk.
- **Interest rates** tend to be higher for riskier borrowers.

---

### 3. Feature Engineering

Financially meaningful features were created to improve predictive performance:

- **loan_to_income_ratio**  
  Ratio of loan amount to borrower income.

- **interest_income_ratio**  
  Relative interest burden compared to income.

- **credit_score_bucket**  
  Categorization of credit scores into risk tiers.

- **dti_risk**  
  Categorization of debt-to-income levels.

These engineered variables help capture nonlinear financial risk relationships.

---

### 4. Data Preprocessing

Categorical variables were encoded using **Label Encoding** to prepare the data for machine learning models.

Features used in the final model include both original variables and engineered features.

---

### 5. Model Training

The model was trained using **LightGBM**, a gradient boosting framework well-suited for tabular datasets.

Key training strategy:

- **Stratified 5-Fold Cross Validation**
- **Early stopping**
- **Gradient boosting decision trees**

Example parameters:
n_estimators = 1500
learning_rate = 0.01
max_depth = 6
num_leaves = 31
subsample = 0.8
colsample_bytree = 0.8


---

## Model Performance

Cross-validation results:

| Fold | ROC-AUC |
|-----|------|
| Fold 1 | 0.921 |
| Fold 2 | 0.920 |
| Fold 3 | 0.919 |
| Fold 4 | 0.920 |
| Fold 5 | 0.919 |

**Overall ROC-AUC: 0.920**

This indicates strong discriminative ability between loans likely to be repaid and those likely to default.

---

## Model Evaluation

Several evaluation techniques were used:

- ROC Curve
- Confusion Matrix
- Prediction Probability Distribution
- Precision–Recall Curve

These plots provide insights into the model's classification performance and class separation.

---

## Feature Importance

The model identified several key predictors:

1. Credit score
2. Debt-to-income ratio
3. Employment status
4. Loan grade
5. Interest rate

These factors strongly influence the likelihood of loan repayment.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- LightGBM
- Jupyter Notebook

---

## Repository Structure
loan-payback-prediction/
│

├── notebook/

│ loan_prediction.ipynb

│

├── playground-series-s5e11.zip/

│ train.csv

│ test.csv

│ submission.csv

│

└── README.md


---

## Key Insights

- Credit score is one of the strongest predictors of loan repayment.
- Borrowers with higher debt-to-income ratios exhibit higher default risk.
- Employment status significantly influences repayment probability.
- Feature engineering improves model interpretability and predictive performance.

---

## Future Improvements

Potential improvements include:

- Hyperparameter optimization with **Optuna**
- Model ensembling (LightGBM + CatBoost + XGBoost)
- Additional financial interaction features
- Calibration of probability outputs

---

## Author

**Deepali Pandey**

Physics Graduate transitioning into Data Science.
