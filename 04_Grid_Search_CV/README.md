# GridSearchCV with SVM on Iris Dataset

## 📌 Overview

This project demonstrates how to use **GridSearchCV** with a **Support Vector Classifier (SVC)** to find the optimal hyperparameters for classifying Iris flowers.

The Iris dataset contains four numerical features:
- **Sepal Length**
- **Sepal Width**
- **Petal Length**
- **Petal Width**

The target variable is the Iris species:
- **Setosa**
- **Versicolor**
- **Virginica**

---

## 🎯 Objective

The main objective is to understand:
- What hyperparameters are and how they affect model performance
- How `GridSearchCV` automates hyperparameter search
- How cross-validation works under the hood
- How to systematically evaluate and select the best hyperparameter configuration

---

## 🛠️ Technologies Used

- **Python**
- **Pandas**
- **NumPy**
- **Seaborn**
- **Scikit-learn**
- **Jupyter Notebook / Google Colab**

---

## 📊 Dataset & Setup

The dataset is loaded using Seaborn:

```python
import seaborn as sns

df = sns.load_dataset('iris')
```

The dataset contains 150 observations across 5 columns. 

### Feature and Target Selection

```python
X = df.drop(columns=['species'])
y = df['species']
```

- **`X`**: Input features (Sepal Length, Sepal Width, Petal Length, Petal Width)
- **`y`**: Target variable (`species`)

---

## 🤖 Model & Hyperparameter Tuning

A **Support Vector Classifier (SVC)** is used as the base model:

```python
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

model = SVC(gamma='auto')
```

### Grid Search Setup

The parameter grid tested:

```python
param_grid = {
    'C': [1, 10, 20, 25, 30],
    'kernel': ['rbf', 'linear']
}
```

- **Combinations**: 5 values of `C` $\times$ 2 `kernel` types = **10 combinations**
- **Cross-Validation**: 5-fold CV (`cv=5`)
- **Total Model Fits**: $10 \text{ combinations} \times 5 \text{ folds} = \mathbf{50 \text{ fits}}$

```python
classifier = GridSearchCV(model, param_grid, cv=5)
classifier.fit(X, y)
```

---

## 📈 Results

### Mean Cross-Validation Scores

| `C` | `kernel` | Mean CV Score |
| :---: | :---: | :---: |
| **1** | **rbf** | **0.9800** |
| **1** | **linear** | **0.9800** |
| **10** | **rbf** | **0.9800** |
| 10 | linear | 0.9733 |
| 20 | rbf | 0.9667 |
| 20 | linear | 0.9667 |
| 25 | rbf | 0.9667 |
| 25 | linear | 0.9600 |
| 30 | rbf | 0.9600 |
| 30 | linear | 0.9600 |

### Key Result & Note on Tying Parameters

The highest mean cross-validation score achieved was **0.98 (98%)**.

> 📌 **Note:** `GridSearchCV` did **not** produce a single unique winner based solely on mean score. Three distinct configurations tied for the top score of **0.98**:
> 1. `C = 1, kernel = 'rbf'`
> 2. `C = 1, kernel = 'linear'`
> 3. `C = 10, kernel = 'rbf'`
> 
> By default, `GridSearchCV.best_estimator_` selects `SVC(C=1, kernel='rbf', gamma='auto')` because it appears first in the parameter grid. However, all three perform equally well under 5-fold cross-validation.

---

## 🔁 Workflow

```
Iris Dataset
     ↓
Separate Features (X) & Target (y)
     ↓
Instantiate Base SVC Model
     ↓
Define Hyperparameter Grid (C, kernel)
     ↓
Run GridSearchCV (5-Fold CV)
     ↓
Evaluate 50 Fits Across 10 Combinations
     ↓
Compare CV Scores & Identify Top Configurations
```

---

## 💡 Key Takeaways

1. **Hyperparameters vs. Parameters**: Hyperparameters (like `C` and `kernel`) are set before training and control the learning process, unlike parameters learned during fitting.
2. **Systematic Optimization**: `GridSearchCV` replaces manual trial-and-error by exhaustively trying all specified parameter combinations.
3. **Cross-Validation Reliability**: 5-fold CV ensures the selected scores aren't an artifact of a single train/test split.
4. **Handling Ties**: When multiple hyperparameter sets achieve identical top scores, simpler models (e.g., lower `C` values to prevent overfitting) are generally preferred in practice.

---

## 📁 Project Structure

```text
GridSearchCV-Iris/
│
├── Notebook.ipynb
└── README.md
```

---

## 👩‍💻 Conclusion

This experiment demonstrates hyperparameter tuning on the Iris dataset using Scikit-Learn's `GridSearchCV` and `SVC`. Evaluating 10 parameter combinations across 5 cross-validation folds showed that simpler configurations (like $C=1$ with either `rbf` or `linear` kernels) achieve a **98% mean CV accuracy**, matching higher complexity settings while minimizing the risk of overfitting.
