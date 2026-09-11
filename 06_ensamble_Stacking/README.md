
# Stacking Ensemble Learning

## 1. What is Stacking?

**Stacking** is an ensemble learning technique where multiple **base models** are trained, and their predictions are given as inputs to another model called the **meta-model (final estimator)**.

The meta-model learns how to combine the predictions of the base models to make the final prediction.

### Basic idea

```text
Original Data
     ↓
Base Models
     ↓
Predictions
     ↓
Meta Model
     ↓
Final Prediction
```

---

## 2. Models Used in My Example

In my Stacking program:

### Base Models

* Decision Tree
* SVM
* Logistic Regression

### Meta Model

* Logistic Regression

The notebook uses `StackingClassifier` with `cv=5`.

---

# 3. Dataset

I used the **Iris dataset**.

It contains:

* `sepal_length`
* `sepal_width`
* `petal_length`
* `petal_width`
* `species`

The `species` column is the target.

The target is converted from class names into numbers using `LabelEncoder`.

---

# 4. Train-Test Split

First, the complete dataset is divided into:

```text
100% Data
    ↓
80% Training Data
20% Testing Data
```

My code uses:

```python
X_train, x_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

So:

* `test_size=0.2` → 20% is kept for testing.
* `random_state=42` → gives the same random split every time.
* `stratify=y` → maintains the class distribution in training and testing data.

### Important

The **20% test data is kept aside**.

It is not used to train the stacking model.

It is used only at the end to check how well the complete model performs.

---

# 5. What Happens Inside Stacking?

This is the most important part.

Suppose:

```text
80 Training Samples
        ↓
     5-Fold CV
```

The 80 training samples are divided into 5 folds:

```text
Fold 1 → 16
Fold 2 → 16
Fold 3 → 16
Fold 4 → 16
Fold 5 → 16
```

Because:

```text
80 ÷ 5 = 16
```

---

# 6. Cross-Validation of Base Models

Take one base model, for example **Decision Tree**.

### Round 1

```text
Train → Fold 2 + Fold 3 + Fold 4 + Fold 5
         = 64 samples

Predict → Fold 1
          = 16 samples
```

### Round 2

```text
Train → Fold 1 + Fold 3 + Fold 4 + Fold 5
         = 64 samples

Predict → Fold 2
          = 16 samples
```

The same process happens for Fold 3, Fold 4 and Fold 5.

Therefore:

```text
16 + 16 + 16 + 16 + 16
        = 80 predictions
```

So one base model produces **80 out-of-fold predictions**.

The same happens for every base model.

---

# 7. What are Out-of-Fold Predictions?

**Out-of-Fold (OOF) prediction** means that a sample is predicted by a model that **was not trained on that sample**.

Example:

```text
Fold 1
   ↓
Model trains on other 4 folds
   ↓
Model predicts Fold 1
```

This is important because we don't want the model to predict data that it already used for training.

After 5-fold CV, every training sample gets one OOF prediction.

---

# 8. Predictions Become New Features

Suppose there are 3 base models:

```text
Decision Tree
SVM
Logistic Regression
```

For one training sample, they might produce:

```text
Decision Tree       → 1
SVM                 → 0
Logistic Regression → 1
```

These predictions become the input/features for the meta-model:

```text
[1, 0, 1]
```

So the meta-model does **not directly receive the original features**.

Instead, it receives the **predictions of the base models**.

### Important distinction

Original features:

```text
sepal_length
sepal_width
petal_length
petal_width
```

Meta-model features:

```text
Decision Tree prediction
SVM prediction
Logistic Regression prediction
```

---

# 9. Training the Meta-Model

The OOF predictions from all the base models are used to train the meta-model.

```text
        OOF Predictions
              ↓
    ┌─────────┼─────────┐
    ↓         ↓         ↓
   Tree      SVM        LR
    ↓         ↓         ↓
    └─────────┼─────────┘
              ↓
        Meta Model
       (Logistic Regression)
              ↓
       Learns how to combine
       the base predictions
```

The meta-model learns which combinations of base-model predictions are associated with the correct target.

For a model such as Logistic Regression, this learning involves coefficients/weights.

For example, conceptually:

```text
Tree prediction × weight
+
SVM prediction × weight
+
LR prediction × weight
+
bias
        ↓
Final prediction
```

The exact way the meta-model combines inputs depends on the meta-model being used.

---

# 10. Why Not Just Use Voting?

In **Voting**, we directly combine the predictions.

Example:

```text
Tree → 1
SVM  → 0
KNN  → 1

Majority → 1
```

In **Stacking**, we don't simply count votes.

```text
Tree → 1
SVM  → 0
KNN  → 1
       ↓
   Meta Model
       ↓
Final Prediction
```

The meta-model **learns how to combine the predictions**.

### Easy difference

```text
Voting:
Predictions → Vote → Final prediction

Stacking:
Predictions → Meta-model → Final prediction
```

---

# 11. What Happens After Training the Meta-Model?

Once the OOF predictions have been generated and the meta-model has been trained, the base models are fitted using the complete training data.

```text
80% Training Data
       ↓
 ┌─────┼─────┐
 ↓     ↓     ↓
Tree  SVM    LR
```

Now the base models have learned from all the available training samples.

---

# 12. Prediction on the 20% Test Data

Now we finally use the **20% test data**.

The test data goes through all the trained base models.

```text
20% Test Data
      ↓
 ┌────┼────┐
 ↓    ↓    ↓
Tree SVM  LR
 ↓    ↓    ↓
Predictions
      ↓
 Meta Model
      ↓
Final Prediction
```

For example:

```text
Tree → 1
SVM  → 0
LR   → 1
```

The meta-model receives:

```text
[1, 0, 1]
```

and produces:

```text
Final Prediction → 1
```

---

# 13. How is Accuracy Calculated?

The final predictions are compared with the **actual labels of the 20% test data**.

```text
Actual       Prediction
  1              1       ✓
  0              0       ✓
  1              0       ✗
  1              1       ✓
```

Then:

```text
Accuracy = Correct Predictions / Total Predictions
```

In my notebook, the calculated accuracy is:

```text
0.9666666666666667
```

which is approximately:

**96.67% accuracy**.

---

# 14. Complete Internal Flow

```text
                    IRIS DATASET
                         ↓
              ┌──────────┴──────────┐
              ↓                     ↓
        80% Training            20% Testing
              ↓                     │
         5-Fold CV                  │
              ↓                     │
      ┌───────┼────────┐            │
      ↓       ↓        ↓            │
     Tree    SVM       LR           │
      ↓       ↓        ↓            │
      └───────┼────────┘            │
              ↓                     │
       OOF Predictions              │
              ↓                     │
        Meta Model Training         │
              ↓                     │
        Meta Model Learns           │
        how to combine predictions  │
                                    │
                                    ↓
                          Test data → Base Models
                                    ↓
                            Base Predictions
                                    ↓
                               Meta Model
                                    ↓
                             Final Prediction
                                    ↓
                          Compare with Actual
                                    ↓
                                 Accuracy
```

---

# 15. The Most Important Concept

The entire stacking process can be remembered in **two stages**.

### Stage 1: Training

```text
Training Data
     ↓
5-Fold Cross-Validation
     ↓
Base Models
     ↓
OOF Predictions
     ↓
Meta Model
     ↓
Meta Model is trained
```

### Stage 2: Testing

```text
Unseen Test Data
     ↓
Trained Base Models
     ↓
Base Predictions
     ↓
Trained Meta Model
     ↓
Final Prediction
     ↓
Compare with Actual Test Labels
     ↓
Accuracy
```

---

# 16. Why Do We Use OOF Predictions?

We use OOF predictions so that the meta-model learns from **predictions made on samples that the base model did not train on**.

Without this, the base models could make predictions on the same data they were trained on, which could give overly optimistic predictions.

So:

```text
Wrong idea:
Train → Predict same training data → Meta Model

Correct idea:
Train on some folds → Predict another fold
                   ↓
             OOF Predictions
                   ↓
              Meta Model
```

---

# 17. Numbers to Remember

For my example:

```text
Total data       = 150 Iris samples
Training data    = 80%
Testing data     = 20%
CV               = 5 folds
Base models      = 3
Meta model       = Logistic Regression
```

With 5-fold CV:

```text
Each fold = 80 / 5 = 16 samples
```

For each base model:

```text
16 × 5 = 80 OOF predictions
```

For 3 base models:

```text
80 × 3 = 240 OOF predictions
```

These form approximately:

```text
80 samples × 3 base-model outputs
```

which are used as input to the meta-model.

---

# 18. Important Terms

### Base Model

A model that makes the first-level predictions.

### Meta-Model

The model that receives the base-model predictions and makes the final prediction.

### Cross-Validation

Splits the training data into folds so models can train on some folds and predict another fold.

### OOF Prediction

Prediction made for a sample by a model that did not train on that sample.

### Final Prediction

Prediction produced by the meta-model.

---

# 19. One-Line Memory Trick

> **Split → Cross-Validate Base Models → Generate OOF Predictions → Train Meta-Model → Predict Test Data → Send Base Predictions to Meta-Model → Final Prediction → Accuracy**

## Final Understanding

**Stacking does not simply take the majority vote.**

It first lets several base models make predictions. During training, cross-validation creates OOF predictions so the meta-model gets reliable training inputs. The meta-model learns how to combine those predictions. During testing, the unseen test data goes through the trained base models, their predictions go to the trained meta-model, and the meta-model produces the final prediction.

**Base models learn from the original data.
Meta-model learns from the predictions of the base models.**
