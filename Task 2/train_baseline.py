"""Train two independent ticket classifiers and compare word/character TF-IDF."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, FeatureUnion
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SEED = 42
TARGETS = ('category', 'priority')


def load_data(data_dir):
    train = pd.read_csv(data_dir / 'train.csv')
    val = pd.read_csv(data_dir / 'validation.csv')
    required = ['text', *TARGETS]
    for name, frame in [('train', train), ('validation', val)]:
        if not set(required).issubset(frame.columns):
            raise ValueError(f'{name}: missing required columns')
        if frame[required].isna().any().any():
            raise ValueError(f'{name}: missing values')
        frame['text'] = frame['text'].astype(str).str.lower().str.strip().str.replace(r'\s+', ' ', regex=True)
        if frame['text'].eq('').any() or not frame['text'].is_unique:
            raise ValueError(f'{name}: blank or duplicate tickets')
    if set(train.text) & set(val.text):
        raise ValueError('Train/validation text overlap')
    for target in TARGETS:
        if set(train[target]) != set(val[target]) or train[target].value_counts().min() < 5:
            raise ValueError(f'{target}: labels differ or insufficient data for 5-fold CV')
    return train, val


def make_search(bonus=False):
    word = TfidfVectorizer(sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000, random_state=SEED)
    if bonus:
        features = FeatureUnion([
            ('word', word),
            ('char', TfidfVectorizer(analyzer='char_wb', sublinear_tf=True)),
        ])
        pipe = Pipeline([('features', features), ('clf', clf)])
        grid = {'features__word__ngram_range': [(1, 1), (1, 2)],
                'features__char__ngram_range': [(3, 4), (3, 5)],
                'clf__C': [0.1, 1, 10]}
    else:
        pipe = Pipeline([('tfidf', word), ('clf', clf)])
        grid = {'tfidf__ngram_range': [(1, 1), (1, 2)], 'clf__C': [0.1, 1, 10]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return GridSearchCV(pipe, grid, cv=cv, scoring={'accuracy': 'accuracy', 'macro_f1': 'f1_macro'},
                        refit='macro_f1', n_jobs=1, error_score='raise')


def fit_model(train, val, target, variant, output):
    search = make_search(bonus=(variant == 'word_char'))
    start = perf_counter()
    with threadpool_limits(limits=1):
        search.fit(train.text, train[target])
    elapsed = perf_counter() - start
    model = search.best_estimator_
    pred = model.predict(val.text)
    probs = model.predict_proba(val.text)
    classes = model.classes_
    cm = confusion_matrix(val[target], pred, labels=classes)
    stem = f'{variant}_{target}'
    pd.DataFrame(cm, index=classes, columns=classes).rename_axis('actual').to_csv(output / 'reports' / f'{stem}_confusion.csv')
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'{variant.replace("_", " + ")} / {target} (validation)')
    fig.tight_layout()
    fig.savefig(output / 'reports' / f'{stem}_confusion.png', dpi=150)
    plt.close(fig)
    pd.DataFrame(search.cv_results_).to_csv(output / 'reports' / f'{stem}_cv_results.csv', index=False)
    model_path = output / 'models' / f'{stem}.joblib'
    joblib.dump(model, model_path)
    restored = joblib.load(model_path)
    np.testing.assert_array_equal(pred, restored.predict(val.text))
    np.testing.assert_allclose(probs, restored.predict_proba(val.text))
    assert cm.sum() == len(val)
    order = np.argsort(-probs, axis=1)
    stats = {'target': target, 'variant': variant, 'best_params': search.best_params_,
             'cv_macro_f1': float(search.best_score_),
             'cv_accuracy': float(search.cv_results_['mean_test_accuracy'][search.best_index_]),
             'validation_accuracy': float(accuracy_score(val[target], pred)),
             'validation_macro_f1': float(f1_score(val[target], pred, average='macro', zero_division=0)),
             'validation_errors': int(np.sum(pred != val[target].to_numpy())),
             'fit_seconds': round(elapsed, 3), 'reload_verified': True}
    print(f'{variant} / {target}: accuracy {stats["validation_accuracy"]:.4f}, macro F1 {stats["validation_macro_f1"]:.4f} | CV F1 {stats["cv_macro_f1"]:.4f}')
    print('Best parameters:', search.best_params_)
    print(pd.DataFrame(cm, index=classes, columns=classes).rename_axis('actual').to_string(), '\n')
    return stats, {'model': model, 'pred': pred, 'confidence': probs[np.arange(len(val)), order[:, 0]],
                   'runner_up': classes[order[:, 1]], 'margin': probs[np.arange(len(val)), order[:, 0]] - probs[np.arange(len(val)), order[:, 1]]}


def supporting_terms(model, ticket, label, other):
    """Largest positive TF-IDF contributions favoring label over other (word baseline)."""
    tfidf = model.named_steps['tfidf']
    clf = model.named_steps['clf']
    x = tfidf.transform([ticket])
    names = tfidf.get_feature_names_out()
    if len(clf.classes_) == 2:
        weights = clf.coef_[0] if label == clf.classes_[1] else -clf.coef_[0]
    else:
        i = list(clf.classes_).index(label)
        j = list(clf.classes_).index(other)
        weights = clf.coef_[i] - clf.coef_[j]
    contributions = x.data * weights[x.indices]
    ranked = np.argsort(-contributions)
    return ', '.join(str(names[x.indices[k]]) for k in ranked if contributions[k] > 0) if len(ranked) <= 3 else ', '.join(str(names[x.indices[k]]) for k in ranked[:3] if contributions[k] > 0)


def confusing_examples(val, results):
    rows = []
    for i, ticket in enumerate(val.text):
        incorrect = [t for t in TARGETS if results[t]['pred'][i] != val.iloc[i][t]]
        focus = min(incorrect or TARGETS, key=lambda t: results[t]['margin'][i])
        res = results[focus]
        pred, actual, runner = res['pred'][i], val.iloc[i][focus], res['runner_up'][i]
        rival = actual if pred != actual else runner
        terms = supporting_terms(res['model'], ticket, pred, rival)
        rival_terms = supporting_terms(res['model'], ticket, rival, pred)
        if incorrect:
            guess = f'Model may overweight cues for {pred} ({terms or "no strong positive terms"}) relative to {actual}; competing cues: {rival_terms or "none identified"}.'
        else:
            guess = f'Correct but relatively ambiguous: {pred} and {runner} compete; cues for each: {terms or "none identified"} / {rival_terms or "none identified"}. Reused synthetic context may dilute distinguishing cues.'
        row = {'validation_row': i + 1, 'text': ticket, 'status': 'misclassified' if incorrect else 'correct_low_margin',
               'incorrect_targets': ','.join(incorrect), 'focus': focus, 'runner_up': runner,
               'confidence': float(res['confidence'][i]), 'margin': float(res['margin'][i]), 'guess_why': guess}
        for t in TARGETS:
            row[f'actual_{t}'] = val.iloc[i][t]
            row[f'predicted_{t}'] = results[t]['pred'][i]
        rows.append(row)
    return pd.DataFrame(rows).sort_values(['status', 'margin'], ascending=[False, True]).head(10).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT.parent / 'Task 1' / 'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    args = parser.parse_args()
    output = args.output_dir
    for folder in ('models', 'reports'):
        (output / folder).mkdir(parents=True, exist_ok=True)
    train, val = load_data(args.data_dir)
    print(f'Training rows: {len(train)} | Validation rows: {len(val)} | Test set: not loaded')
    summary, baseline = [], {}
    for variant in ('word', 'word_char'):
        for target in TARGETS:
            stats, result = fit_model(train, val, target, variant, output)
            summary.append(stats)
            if variant == 'word':
                baseline[target] = result
    bundle = {target: baseline[target]['model'] for target in TARGETS}
    bundle_path = output / 'models' / 'baseline.joblib'
    joblib.dump(bundle, bundle_path)
    restored = joblib.load(bundle_path)
    for target in TARGETS:
        np.testing.assert_array_equal(baseline[target]['pred'], restored[target].predict(val.text))
    errors = confusing_examples(val, baseline)
    errors.to_csv(output / 'reports' / 'top_10_confusing_tickets.csv', index=False)
    lines = ['CUSTOMER SUPPORT TICKET CLASSIFIER - BASELINE',
             f'Train: {len(train)} | Validation: {len(val)} | Test: untouched',
             '5-fold stratified cross-validation on training only; refit by macro F1.', '']
    for row in summary:
        lines.append(f'{row["variant"]} / {row["target"]}: accuracy {row["validation_accuracy"]:.4f}, macro F1 {row["validation_macro_f1"]:.4f}, CV macro F1 {row["cv_macro_f1"]:.4f}, errors {row["validation_errors"]}, fit {row["fit_seconds"]:.3f}s')
        lines.append(f'  Best parameters: {row["best_params"]}')
        lines.append(f'  Confusion matrix (rows actual, columns predicted):\n{pd.read_csv(output / "reports" / (row["variant"] + "_" + row["target"] + "_confusion.csv"), index_col=0).to_string()}')
    lines += ['', 'BONUS COMPARISON (word + char minus word, validation):']
    for target in TARGETS:
        a = next(s for s in summary if s['variant'] == 'word' and s['target'] == target)
        b = next(s for s in summary if s['variant'] == 'word_char' and s['target'] == target)
        lines.append(f'{target}: accuracy delta {b["validation_accuracy"]-a["validation_accuracy"]:+.4f}; macro F1 delta {b["validation_macro_f1"]-a["validation_macro_f1"]:+.4f}')
    lines += ['', 'TOP 10 CONFUSING VALIDATION TICKETS (actual errors first, then smallest probability margins):']
    for j, row in errors.iterrows():
        lines += [f'{j+1}. [{row.status}] {row.text}', f'   category: {row.actual_category} -> {row.predicted_category}; priority: {row.actual_priority} -> {row.predicted_priority}',
                  f'   focus={row.focus}; probability={row.confidence:.4f}; margin={row.margin:.4f}', f'   Hypothesis: {row.guess_why}']
    lines += ['', 'Limitation: repeated synthetic issue and urgency templates appear across splits; scores are not real-world generalization evidence.', 'Model save/reload verification: PASS']
    report = '\n'.join(lines) + '\n'
    (output / 'reports' / 'baseline_summary.txt').write_text(report, encoding='utf-8')
    (output / 'reports' / 'baseline_metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    pd.DataFrame(summary).to_csv(output / 'reports' / 'model_comparison.csv', index=False)
    print('\n' + report)


if __name__ == '__main__':
    main()
