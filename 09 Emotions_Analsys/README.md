# Emotion Analysis Using Machine Learning

## Overview

This project classifies a text sentence into one of six emotion categories using Natural Language Processing (NLP) and the Multinomial Naive Bayes algorithm.

The notebook explores two ways to convert text into numerical features:
- **TF-IDF Vectorization**
- **Count Vectorization (Bag of Words)**

## Emotion Classes

The dataset contains these six emotion labels:

- Sadness
- Anger
- Love
- Surprise
- Fear
- Joy

The notebook maps the labels to numerical values for model training.

## Project Workflow

1. **Load the dataset**  
   Read `train.txt` into a Pandas DataFrame with two columns: `text` and `emotion`.

2. **Inspect the data**  
   Check the first few records and identify missing values.

3. **Encode emotion labels**  
   Convert the six emotion categories into numerical labels.

4. **Preprocess the text**
   - Convert text to lowercase.
   - Remove punctuation.
   - Remove numeric characters.
   - Remove non-ASCII characters (this also removes many emoji characters).
   - Tokenize the text and remove English stop words using NLTK.

5. **Split the dataset**  
   Use an 80:20 train-test split with `random_state=42`.

6. **Convert text into numerical features**
   - TF-IDF: `TfidfVectorizer`
   - Bag of Words: `CountVectorizer`

   Fit the vectorizer on the training text and use the same fitted vectorizer to transform the test text. This keeps the feature vocabulary consistent and avoids learning vocabulary from the test set.

7. **Train the classifier**  
   Train `MultinomialNB` (Multinomial Naive Bayes) on the vectorized training data.

8. **Evaluate the model**  
   Generate predictions for the test data and calculate accuracy using `accuracy_score`.

## Results

The notebook reports the following test accuracies:

| Feature extraction method | Classifier | Accuracy |
|---|---|---:|
| TF-IDF | Multinomial Naive Bayes | 66.09% |
| Count Vectorizer (BoW) | Multinomial Naive Bayes | 76.78% |

In this notebook's experiment, Count Vectorizer achieved higher accuracy than TF-IDF. These results are specific to the dataset split and preprocessing steps used.

## Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn
- Jupyter Notebook / Google Colab

## Requirements

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn nltk scikit-learn jupyter
```

NLTK resources used by the notebook:

```python
import nltk
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")
```

## Dataset Setup

The notebook expects a file named `train.txt` in the runtime's `/content/` directory (as used in Google Colab).

The file is loaded with:

```python
df = pd.read_csv(
    "/content/train.txt",
    sep=";",
    header=None,
    names=["text", "emotion"]
)
```

Make sure the dataset is available at that path before running the notebook. The dataset itself is not included in this repository.

## How to Run

1. Clone or download this repository.
2. Open `Emothion_Analsys.ipynb` in Jupyter Notebook or upload it to Google Colab.
3. Add the required `train.txt` dataset to `/content/` if using Google Colab, or update the dataset path in the notebook.
4. Install the dependencies listed above.
5. Run the notebook cells in order.

## Project Structure

```text
.
├── Emothion_Analsys.ipynb
├── train.txt                  # Required dataset; not included
└── README.md
```

## Notes and Limitations

- The reported accuracy is based on one train-test split; it is not a guarantee of performance on unseen real-world text.
- Removing stop words can sometimes remove useful emotional context. For example, negation words such as "not" can change the meaning of a sentence. Review the stop-word preprocessing if improving the model.
- Removing all non-ASCII characters is a simple cleaning approach and may discard useful text.
- The notebook evaluates accuracy but does not currently report precision, recall, F1-score, a confusion matrix, or cross-validation results.

## Future Improvements

- Compare additional models such as Logistic Regression and Support Vector Machines.
- Evaluate using precision, recall, F1-score, and a confusion matrix.
- Use stratified splitting and cross-validation.
- Review preprocessing choices, especially stop-word removal and negation handling.
- Test the trained model on new sentences not present in the dataset.
