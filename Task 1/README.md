# Customer Support Ticket Classifier

Week 3 – Day 5, Task 1: Dataset Preparation

## Project objective
Predict two labels from a support ticket's text: the category of the issue and its priority. The prepared splits will be used in a later task to train and evaluate TF-IDF + Logistic Regression baselines.

## Dataset description

The dataset is synthetic and was created specifically for this educational project using the reproducible Python script `prepare_dataset.py`. It contains no real customer records or personal information and was not downloaded from a public source. The script combines manually authored issue descriptions, context statements and urgency/impact statements. Priority is assigned according to the simulated urgency and impact. The raw dataset contains 615 rows, including 15 deliberately added case/whitespace duplicate variants. After cleaning, there are 600 unique tickets and no missing values.

| Column | Description |
| --- | --- |
| `text` | English-language customer support message (model input) |
| `category` | billing, technical, account, delivery, product |
| `priority` | low, medium, high |

Each of the five categories has 120 tickets; each priority has 200 tickets. All 15 category-priority combinations have 40 tickets. The dataset is intentionally balanced.

## Preprocessing and split

Text is converted to lowercase, trimmed, normalized for whitespace and deduplicated by cleaned text. Missing/empty inputs are removed, and conflicting labels for duplicate text are rejected. Using scikit-learn's `train_test_split` with seed 42, the dataset is first split into 70% training and 30% temporary data; the latter is divided equally into validation and test. The combined category-priority label is used for stratification at both stages, retaining the balance of both labels. That combined label is not a model input.

| Split | Rows | Share |
| --- | ---: | ---: |
| Train | 420 | 70% |
| Validation | 90 | 15% |
| Test | 90 | 15% |
| Total | 600 | 100% |

Each split has equal representation across categories and across priorities. Automated checks verify unique cleaned text, class balance, row counts, full split coverage and zero exact-text overlap. Fit TF-IDF only on training text in the next task; use validation for model selection and reserve test for final evaluation.

## Limitations

The tickets are template-based and the splits share linguistic patterns. Zero exact-text overlap does not guarantee independence from near-duplicates or shared templates. Scores may be optimistic and should not be interpreted as evidence of real-world performance. Real support tickets, independently authored examples or a template-grouped external holdout would be needed for more realistic evaluation.

## Reproduce

```powershell
python -m pip install -r requirements.txt
python prepare_dataset.py
```

CSV files are written to `data/`; reports are written to `reports/`. The assignment branch is `feature/ticket-classifier` (create it locally using Git before committing).
