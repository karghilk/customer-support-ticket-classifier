# Week 3 – Day 5 – Task 2: Support Ticket Classifier

Two independent multiclass classifiers predict category and priority for each ticket (multi-output classification). Task 1's synthetic dataset is reused without regenerating it. The script reads only train.csv (420 rows) and validation.csv (90 rows). Test data is reserved for later evaluation.

## Run on Windows PowerShell
Extract this project into `D:\pykar\Deep learning\Day 5\Task 2`, with Task 1 beside it. From Task 2:

```powershell
& "..\Task 1\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& "..\Task 1\.venv\Scripts\python.exe" train_baseline.py
& "..\Task 1\.venv\Scripts\python.exe" predict_ticket.py "My card was charged twice and I need immediate assistance."
```

Use `--data-dir` to specify a different location for train.csv and validation.csv. By default outputs go to this project's models and reports folders. The package includes reference reports from a verified run; models are regenerated locally to avoid scikit-learn version incompatibility. Only load joblib files you trust.

## Method
The baseline pipeline uses word TF-IDF and LogisticRegression. GridSearchCV tunes word n-grams (1,1), (1,2) and C (0.1, 1, 10), with five shuffled stratified folds (seed 42). Macro F1 selects the best pipeline, refitted on all training rows. Each pipeline fits TF-IDF within the fold to avoid vocabulary leakage. The bonus uses FeatureUnion of word and character-within-word TF-IDF, tuning character ranges (3,4) and (3,5) as well. Ties are resolved by GridSearchCV's deterministic candidate order. Validation is never used for CV.

## Results and limitations
Reference execution: word and word+character models both achieved 1.00 validation accuracy and macro F1 for both targets, and 1.00 mean CV macro F1. The character features did not improve validation accuracy on this dataset. Perfect scores are explained by recurring synthetic issue and urgency templates shared across folds and splits, not evidence of real-world reliability. Exact text disjointness does not prevent template overlap. Future evaluation should use unseen templates or real anonymized tickets. No test metrics are reported.

Error analysis lists 10 distinct validation tickets, incorrect predictions first, then the smallest top-two model probability gap. Since the reference run had no mistakes, all 10 are correctly predicted low-margin cases. Feature contributions provide tentative explanations, not proven causes or calibrated uncertainty.

## Outputs
- `models/baseline.joblib`: dictionary containing both fitted word pipelines; separate word and word+char model files are also produced. Save/reload predictions checked.
- `reports/baseline_summary.txt`: metrics, matrices, and all ten error-analysis entries.
- `reports/model_comparison.csv`, `baseline_metrics.json`: numeric model comparison.
- `reports/top_10_confusing_tickets.csv`: full texts and explanation hypotheses.
- `reports/*_confusion.csv`, `*_confusion.png`: confusion matrices (rows actual, columns predicted).
- `reports/*_cv_results.csv`: grid-search evidence.

## Submission
Submit the training script, README, baseline summary, confusion matrix plots, top-ten CSV and locally generated baseline.joblib. Keep test.csv unused until final evaluation. Runtime and tied hyperparameters may vary across dependency versions.
