# SMS Spam Detection

A natural language processing project that classifies SMS messages as legitimate (`ham`) or unwanted (`spam`) using a reproducible scikit-learn pipeline.

## Problem

Spam filters need to catch unwanted messages without hiding legitimate ones. Accuracy alone can be misleading because SMS spam datasets are imbalanced: most messages are legitimate, so a weak model can still look accurate if it rarely predicts spam.

This project builds a text classification pipeline and reports evaluation outputs that make the ham/spam tradeoff visible.

## Dataset / Source

The dataset is [SMSSpamCollection.csv](SMSSpamCollection.csv), based on the SMS Spam Collection dataset.

| Class | Messages |
|---|---:|
| `ham` | 4,825 |
| `spam` | 747 |

| Column | Meaning |
|---|---|
| `label` | Message class: `ham` or `spam` |
| `message` | Raw SMS message text |

## Tech Stack

- Python
- pandas
- scikit-learn
- NLTK
- Jupyter Notebook

## Architecture / Workflow

```mermaid
flowchart LR
    A[SMS dataset] --> B[Text cleaning]
    B --> C[Bag-of-words vectorization]
    C --> D[TF-IDF weighting]
    D --> E[Multinomial Naive Bayes]
    E --> F[Accuracy, confusion matrix, classification report]
```

The training script uses:

- Punctuation removal
- Lowercasing and tokenization
- English stopword removal with NLTK
- `CountVectorizer`
- `TfidfTransformer`
- `MultinomialNB`
- Stratified train/test split with `random_state=42`

## Project Files

| File | Purpose |
|---|---|
| [nlp.ipynb](nlp.ipynb) | Exploratory notebook with EDA, preprocessing, training, and evaluation |
| [train_model.py](train_model.py) | Reproducible model training script |
| [SMSSpamCollection.csv](SMSSpamCollection.csv) | SMS dataset |
| [requirements.txt](requirements.txt) | Python dependencies |

## Results / Metrics

Example output from the training script:

```text
SMS Spam Detection Model
========================
Rows: 5,572
Class counts:
ham     4825
spam     747

Accuracy: 0.963
Confusion matrix (labels: ham, spam):
[[1448    0]
 [  62  162]]
```

The model is conservative about predicting spam. In this run, it avoids false spam flags for legitimate messages but misses some spam messages. That is a reasonable tradeoff when false positives are costly.

## How to Run

1. Clone the repository.

```bash
git clone https://github.com/LukeOpany/nlp-spam-filter.git
cd nlp-spam-filter
```

2. Create and activate a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies.

```bash
pip install -r requirements.txt
```

4. Run the training script.

```bash
python train_model.py
```

5. Open the notebook for the full walkthrough.

```bash
jupyter notebook nlp.ipynb
```

## What I Learned / Production Improvements

This project demonstrates:

- Building an NLP classification workflow with scikit-learn.
- Handling imbalanced classes with metrics beyond accuracy.
- Packaging notebook work into a reproducible script.
- Explaining model tradeoffs through a confusion matrix.

Production next steps:

- Add precision, recall, and F1-score to the README after each script run.
- Save the trained pipeline with `joblib`.
- Add sample inference for new SMS messages.
- Add tests for text preprocessing.
- Compare Naive Bayes with Logistic Regression or Linear SVM.
