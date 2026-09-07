## Cross-Validation

Cross-validation is used to evaluate how well the machine learning model performs on unseen data.

In this project, **5-Fold Cross-Validation** is used.

### How 5-Fold Cross-Validation Works

The dataset is divided into **5 equal parts (folds)**.

- 4 parts are used for training.
- 1 part is used for testing.
- This process is repeated 5 times.
- Each part gets a chance to be used as the testing data.
- Finally, the scores from all 5 rounds are averaged.

Example:

| Round | Training Data   | Testing Data |
| ----- | --------------- | ------------ |
| 1     | Fold 2, 3, 4, 5 | Fold 1       |
| 2     | Fold 1, 3, 4, 5 | Fold 2       |
| 3     | Fold 1, 2, 4, 5 | Fold 3       |
| 4     | Fold 1, 2, 3, 5 | Fold 4       |
| 5     | Fold 1, 2, 3, 4 | Fold 5       |

### Why Cross-Validation?

Instead of depending on just one train-test split, cross-validation tests the model multiple times using different portions of the dataset.

This gives a more reliable estimate of the model's performance.

### Implementation

```python
from sklearn.model_selection import cross_val_score

score = cross_val_score(
    model,
    X_scale,
    y,
    cv=5,
    scoring='accuracy'
)

print(score)
print(score.mean())
```
