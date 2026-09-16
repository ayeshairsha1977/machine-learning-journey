# 🚗 EV Purchase Prediction

## 📌 About This Project

This is a Machine Learning project I am building while learning and improving my ML skills.

The goal is to predict whether a person will buy an Electric Vehicle (EV) using personal, financial, commuting, charging, and environmental factors.

I am also using this project as part of my preparation for taking on **Kaggle challenges and competitions**.

## 🎯 Problem Statement

Predict the target variable:

`Will_Buy_EV`

This is a **binary classification problem**.

- `1` → Will buy an EV
- `0` → Will not buy an EV

## 📊 Features

The dataset contains features such as:

- Age
- Annual Income
- Daily Commute Distance
- Number of Cars Owned
- Charging Stations Near Home
- Charging Stations Near Work
- Environmental Concern Level
- Gender
- City Type
- Current Car Type
- Home Charging Possibility
- Subsidy Availability
- Range Anxiety Level

## 🛠️ Tools & Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Jupyter Notebook

## 🔄 Machine Learning Workflow

```text
Data Understanding
      ↓
Exploratory Data Analysis
      ↓
Data Preprocessing
      ↓
Categorical Encoding
      ↓
Train-Test Split
      ↓
Model Training
      ↓
Model Evaluation
      ↓
Feature Analysis
      ↓
Prediction
```

## 🧹 Data Preprocessing

Categorical features are converted into numerical features using **One-Hot Encoding**.

The `id` column is removed because it is an identifier rather than a meaningful predictive feature.

The data is divided into:

- `X` → input features
- `y` → target variable

## 🤖 Models

### Logistic Regression

Used as a baseline classification model.

### XGBoost

Used as a tree-based boosting model to experiment with and compare against the baseline.

## 📈 Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The goal is to understand model performance rather than focusing only on one metric.

## 🔍 Feature Analysis

Correlation analysis is used to understand relationships between the features and the target.

`Environmental_Concern_Level` showed a relatively strong positive relationship with `Will_Buy_EV` in this dataset.

Correlation does not by itself imply causation.

## 📚 What I Am Learning

This project helps me practice:

- Data preprocessing
- Exploratory Data Analysis
- Feature encoding
- Classification
- Model training
- Model evaluation
- Comparing ML algorithms
- Feature analysis
- Building an end-to-end ML workflow

## 🚀 My ML Learning Journey

I am currently learning Machine Learning through hands-on projects and preparing to participate in **Kaggle challenges**.

My focus is on understanding the complete ML workflow instead of only studying algorithms theoretically.

### Next Steps

- Practice more Kaggle datasets
- Improve EDA
- Learn feature engineering
- Learn cross-validation
- Learn hyperparameter tuning
- Practice handling imbalanced datasets
- Experiment with ensemble models
- Participate in Kaggle competitions
- Improve model performance through experimentation

## 📁 Project Structure

```text
EV-Purchase-Prediction/
│
├── Will_buy_EV.ipynb
├── README.md
└── dataset.csv
```

## ▶️ Installation

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

Open the notebook with Jupyter:

```bash
jupyter notebook
```

## 👩‍💻 Author

**Mohammed Ayesha Firdouse**

BTech - Artificial Intelligence & Machine Learning

*Learning ML by building, experimenting, and taking on Kaggle challenges.*
