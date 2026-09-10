
# RandomizedSearchCV with SVM on Iris Dataset

## 📌 Overview

This project demonstrates the use of **RandomizedSearchCV** with a **Support Vector Classifier (SVC)** on the Iris dataset.

RandomizedSearchCV randomly selects a specified number of hyperparameter combinations instead of testing every possible combination. This can reduce computational cost.

---

## 🎯 Objective

The main objectives of this experiment are:

* To understand RandomizedSearchCV
* To understand hyperparameter tuning
* To compare different SVM configurations
* To use cross-validation
* To find the best hyperparameters with fewer model fits

---

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Seaborn
* Scikit-learn
* Google Colab / Jupyter Notebook

---

## 📊 Dataset

The **Iris dataset** was loaded using Seaborn:

```python
df = sns.load_dataset('iris')
```

The dataset contains **150 observations** with four input features:

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

The target column is:

```text
species
```

The three target classes are:

* Setosa
* Versicolor
* Virginica

---

## 🔹 Feature and Target Selection

The features and target were separated as follows:

```python
X = df.drop(columns=['species'])
y = df['species']
```

Where:

* `X` → Input features
* `y` → Target variable

---

## 🤖 SVM Model

A **Support Vector Classifier (SVC)** was used:

```python
from sklearn.svm import SVC

model = SVC(gamma='auto')
```

---

## 🔍 RandomizedSearchCV

RandomizedSearchCV was used to randomly select **4 combinations** from the given hyperparameter search space.

The hyperparameters were:

```python
{
    'C': [1, 2, 10, 15, 20, 30, 12, 42],
    'kernel': ['rbf', 'linear']
}
```

There are:

```text
8 C values × 2 kernel values = 16 possible combinations
```

However, instead of testing all 16 combinations, the notebook uses:

```python
n_iter = 4
```

Therefore, only **4 randomly selected combinations** were evaluated.

---

## 🔄 Cross-Validation

The experiment uses:

```python
cv = 5
```

This means **5-fold cross-validation** was performed.

Therefore:

```text
4 selected combinations × 5 folds = 20 model fits
```

If GridSearchCV had tested all 16 combinations:

```text
16 combinations × 5 folds = 80 model fits
```

Thus, RandomizedSearchCV reduces the number of model fits in this experiment.

---

## 💻 Implementation

```python
from sklearn.model_selection import RandomizedSearchCV
from sklearn.svm import SVC

model = SVC(gamma='auto')

classifier = RandomizedSearchCV(
    model,
    {
        'C': [1, 2, 10, 15, 20, 30, 12, 42],
        'kernel': ['rbf', 'linear']
    },
    n_iter=4,
    cv=5
)

classifier.fit(X, y)
```

---

## 📈 Results

The notebook randomly selected the following four combinations:

| C  | Kernel | Mean CV Score |
| -- | ------ | ------------- |
| 10 | rbf    | 0.9800        |
| 15 | rbf    | 0.9733        |
| 30 | linear | 0.9600        |
| 30 | rbf    | 0.9600        |

The highest mean cross-validation score was:

```text
0.98 = 98%
```

The best combination found by RandomizedSearchCV was:

```text
C = 10
Kernel = rbf
```

The notebook's best estimator was:

```text
SVC(C=10, gamma='auto')
```

---

## 🧠 Why RandomizedSearchCV?

GridSearchCV tests **every possible combination**.

RandomizedSearchCV tests only a selected number of combinations.

For example:

```text
GridSearchCV
16 combinations
       ↓
80 model fits
```

Compared with:

```text
RandomizedSearchCV
4 combinations
       ↓
20 model fits
```

This makes RandomizedSearchCV useful when the hyperparameter search space is large.

---

## ⚠️ Limitation

RandomizedSearchCV does not guarantee that the absolute best combination will be tested.

For example, if the best combination is not among the randomly selected combinations, RandomizedSearchCV cannot discover it.

Therefore:

```text
RandomizedSearchCV
        ↓
Faster search
        ↓
May miss the true best combination
```

The result is the **best combination among the combinations that were randomly selected and tested**.

---

## 🔁 Workflow

```text
              Iris Dataset
                    ↓
          Separate Features
              and Target
                    ↓
             Create SVC Model
                    ↓
       Define Hyperparameter Space
                    ↓
          RandomizedSearchCV
                    ↓
       Randomly Select 4 Combinations
                    ↓
        5-Fold Cross-Validation
                    ↓
          Compare Mean Scores
                    ↓
          Select Best Parameters
```

---

## 📝 Key Concepts

### Hyperparameters

Hyperparameters are model settings selected before training.

Examples used in this experiment:

* `C`
* `kernel`

### Randomized Search

Randomized search selects a limited number of combinations from the specified search space.

### Cross-Validation

Cross-validation evaluates the model on different portions of the dataset.

In this experiment:

```text
cv = 5
```

means 5-fold cross-validation.

---

## 📁 Project Structure

```text
RandomizedSearchCV-Iris/
│
├── RandomizedSearchCv.ipynb
└── README.md
```

---

## 🏁 Conclusion

This experiment demonstrated the use of **RandomizedSearchCV with SVC** on the Iris dataset.

A total of **16 possible hyperparameter combinations** were available, but only **4 combinations** were randomly selected for evaluation.

Using **5-fold cross-validation**, a total of **20 model fits** were performed.

The best configuration found in the experiment was:

```text
C = 10
Kernel = rbf
Mean CV Score = 0.98
```

RandomizedSearchCV provides a faster alternative to exhaustive GridSearchCV when the hyperparameter search space is large, although it may miss the globally best combination.
