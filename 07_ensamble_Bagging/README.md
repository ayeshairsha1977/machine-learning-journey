# Bagging / Random Forest Classification

## Objective

To implement a classification model using **Random Forest**, an ensemble
learning technique based on multiple Decision Trees.

## Dataset

The **Iris dataset** from Seaborn is used.

It contains measurements of iris flowers and the target variable is
`species`.

### Features

-   Sepal length
-   Sepal width
-   Petal length
-   Petal width

### Target

-   Setosa
-   Versicolor
-   Virginica

## Libraries Used

``` python
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
```

## Steps

1.  Load the Iris dataset using Seaborn.
2.  Separate the input features `X` and target `y`.
3.  Convert the categorical target labels into numerical labels using
    `LabelEncoder`.
4.  Split the dataset into training and testing sets.
5.  Create a `RandomForestClassifier` with 100 trees.
6.  Train the model using the training data.
7.  Predict the classes of the test data.
8.  Calculate the accuracy using `accuracy_score`.

## Implementation

``` python
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

df = sns.load_dataset('iris')
df.head()

X = df.drop(columns=['species'])
y = df['species']

scale = LabelEncoder()
y = scale.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
accuracy
```

## Random Forest

Random Forest is an ensemble learning algorithm that combines multiple
Decision Trees.

It uses:

-   **Bootstrap sampling** to create different training samples.
-   **Random feature selection** while building the trees.
-   **Majority voting** for classification.

The final prediction is obtained by combining the predictions from the
individual trees.

## Important Parameters

### `n_estimators=100`

Creates 100 Decision Trees in the Random Forest.

### `max_depth=None`

Allows the trees to grow without specifying a maximum depth.

### `random_state=42`

Makes the random process reproducible.

## Result

The Random Forest model is trained on the Iris dataset and its
performance is evaluated using **accuracy score**.

The notebook calculates the final accuracy with:

``` python
accuracy_score(y_test, y_pred)
```

## Key Concepts

-   **Bagging:** Bootstrap Aggregating.
-   **Random Forest:** An ensemble of multiple Decision Trees using
    random samples and random feature subsets.
-   **Variance:** Measures how much a model's predictions can change
    when the training data changes.
-   **LabelEncoder:** Converts categorical target labels into numerical
    values.
-   **Accuracy:** Measures the proportion of correct predictions.

## Conclusion

The Iris dataset was successfully classified using a **Random Forest
Classifier**. Multiple Decision Trees were combined to make the final
classification, helping create a more stable and robust model than
relying on a single Decision Tree.
