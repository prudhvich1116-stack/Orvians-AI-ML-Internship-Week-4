\# Orvians AI/ML Internship – Week 4



\## Project Title

Invoice Payment Status Classification and Data Quality Investigation



\## Project Overview

Week 4 focuses on invoice classification using Machine Learning techniques. The project includes dataset preparation, feature engineering, model development, model evaluation, threshold analysis, and time-aware validation.



\## Technologies Used

\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- XGBoost

\- Matplotlib

\- Seaborn

\- Joblib



\## Project Workflow



1\. Dataset Preparation

2\. Data Cleaning and Feature Engineering

3\. Exploratory Data Analysis

4\. Chronological Train-Test Split

5\. Logistic Regression

6\. Random Forest Classification

7\. XGBoost Classification

8\. Model Evaluation

9\. Threshold Analysis

10\. Time-Aware Validation

11\. Feature Signal Analysis

12\. Final Data Quality Investigation



\## Dataset Information



\- Total original records: 2,500,000

\- Training records: 1,559,799

\- Testing records: 389,950

\- Target classes:

&#x20; - 0: Not recorded as overdue

&#x20; - 1: Recorded as overdue



\## Model Performance



| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |

|---|---:|---:|---:|---:|---:|

| Logistic Regression | 47.19% | 12.89% | 54.07% | 20.81% | 0.5012 |

| Random Forest | 69.53% | 12.72% | 23.45% | 16.50% | 0.4991 |

| XGBoost | 87.17% | 0% | 0% | 0% | 0.5002 |



\## Important Findings



The investigation identified significant limitations in the original dataset.



\- The original `paid\_late\_flag` contains no positive late-payment examples.

\- Payment dates and payment statuses have inconsistencies.

\- Numerical and categorical features show very weak relationships with the target.

\- The trained models demonstrate almost no meaningful predictive discrimination.



Therefore, the models are exploratory and should not be considered production-ready.



\## Time-Aware Validation



TimeSeriesSplit was used to evaluate model performance across five chronological folds.



The validation results indicated that the majority-class baseline cannot identify overdue invoices.



\## Conclusion



Week 4 provided practical experience in:



\- Machine Learning classification

\- Feature engineering

\- Imbalanced classification

\- Model evaluation

\- Threshold optimization

\- Time-aware validation

\- Data quality investigation

\- Git and GitHub version control



A corrected historical payment dataset with verified late-payment labels is required to develop a reliable late-payment prediction model.



\## Installation



Clone the repository:



```bash

git clone https://github.com/prudhvich1116-stack/Orvians-AI-ML-Internship-Week-4.git

```



Install dependencies:



```bash

pip install -r requirements.txt

```



\## Author



Prudhvi Chalapareddy



GitHub: https://github.com/prudhvich1116-stack

