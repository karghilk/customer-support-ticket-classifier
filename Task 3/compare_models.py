"""Week 3 Day 5: compare word TF-IDF against fine-tuned DistilBERT."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SEED = 42
TARGETS = ('category', 'priority')
MODEL_ID = 'distilbert/distilbert-base-uncased'


def read_split(path):
    frame = pd.read_csv(path)
    required = ['text', *TARGETS]
    if not set(required).issubset(frame.columns) or frame[required].isna().any().any():
        raise ValueError(f'Invalid columns or missing values: {path}')
    frame['text'] = frame.text.str.lower().str.strip().str.replace(r'\s+', ' ', regex=True)
    if frame.text.eq('').any() or not frame.text.is_unique:
        raise ValueError(f'Blank or duplicate text: {path}')
    return frame


def check_split(train, other):
    if set(train.text) & set(other.text):
        raise ValueError('Exact text overlap between splits')
    for target in TARGETS:
        if set(train[target]) != set(other[target]):
            raise ValueError(f'Inconsistent {target} labels')


def fit_baseline(train, target):
    # Same search space, CV and scoring as Part 1 Task 2.
    pipe = Pipeline([('tfidf', TfidfVectorizer(sublinear_tf=True)),
                     ('clf', LogisticRegression(max_iter=2000, random_state=SEED))])
    search = GridSearchCV(pipe, {'tfidf__ngram_range': [(1, 1), (1, 2)], 'clf__C': [0.1, 1, 10]},
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                          scoring='f1_macro', refit=True, n_jobs=1, error_score='raise')
    start = perf_counter()
    search.fit(train.text, train[target])
    return search.best_estimator_, perf_counter() - start, search.best_params_


def fit_distilbert(train, val, target, args, output):
    import torch
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    set_seed(SEED)
    labels = sorted(train[target].unique())
    label2id = {label: i for i, label in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=len(labels), label2id=label2id,
        id2label={i: label for label, i in label2id.items()}, trust_remote_code=False)

    class TicketDataset(torch.utils.data.Dataset):
        def __init__(self, frame):
            self.encodings = tokenizer(frame.text.tolist(), truncation=True, max_length=args.max_length)
            self.labels = [label2id[label] for label in frame[target]]
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            return {**{key: value[idx] for key, value in self.encodings.items()}, 'labels': self.labels[idx]}

    def compute_metrics(result):
        predicted = np.argmax(result.predictions, axis=-1)
        return {'accuracy': accuracy_score(result.label_ids, predicted),
                'macro_f1': f1_score(result.label_ids, predicted, average='macro', zero_division=0)}

    use_cpu = args.cpu or not torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=str(output / 'checkpoints' / target),
        num_train_epochs=args.epochs, learning_rate=2e-5, weight_decay=0.01,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        eval_strategy='epoch', save_strategy='epoch', logging_strategy='epoch',
        load_best_model_at_end=True, metric_for_best_model='macro_f1', greater_is_better=True,
        save_total_limit=1, report_to='none', seed=SEED, data_seed=SEED,
        use_cpu=use_cpu, dataloader_num_workers=0, dataloader_pin_memory=not use_cpu,
        optim='adamw_torch', save_safetensors=True)
    trainer = Trainer(model=model, args=training_args, train_dataset=TicketDataset(train),
                      eval_dataset=TicketDataset(val), processing_class=tokenizer,
                      data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics)
    start = perf_counter()
    trainer.train()
    if not use_cpu:
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    model_dir = output / 'models' / f'distilbert_{target}'
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    pd.DataFrame(trainer.state.log_history).to_csv(output / 'reports' / f'distilbert_{target}_epochs.csv', index=False)
    device = 'CPU' if use_cpu else torch.cuda.get_device_name(0)
    # Benchmark a freshly reloaded artifact on CPU, matching baseline inference device.
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True).to('cpu').eval()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

    def predict(texts):
        result = []
        with torch.inference_mode():
            for i in range(0, len(texts), args.batch_size):
                batch = tokenizer(list(texts[i:i + args.batch_size]), return_tensors='pt',
                                  padding=True, truncation=True, max_length=args.max_length)
                ids = model(**batch).logits.argmax(dim=-1).tolist()
                result.extend(model.config.id2label[j] for j in ids)
        return np.array(result)

    return predict, elapsed, device, model_dir


def evaluate(predict, frame, target):
    pred = np.asarray(predict(frame.text.tolist()))
    return {'accuracy': float(accuracy_score(frame[target], pred)),
            'macro_f1': float(f1_score(frame[target], pred, average='macro', zero_division=0))}, pred


def benchmark(predict, texts, repeats=2):
    # Same validation examples; batch size 1; exclude model load and network.
    texts = list(texts)
    for text in texts[:5]:
        predict([text])
    start = perf_counter()
    for _ in range(repeats):
        for text in texts:
            predict([text])
    return (perf_counter() - start) * 1000 / (len(texts) * repeats)


def size_mb(path):
    size = path.stat().st_size if path.is_file() else sum(p.stat().st_size for p in path.rglob('*') if p.is_file())
    return size / 1_000_000


def select_model(baseline, deep, min_gain=0.02, max_ms=100.0):
    # Illustrative deployment policy, fixed before inspecting test labels.
    if deep is None:
        return 'TF-IDF + LR', 'DistilBERT not trained for this target.'
    gain = deep['macro_f1'] - baseline['macro_f1']
    if gain >= min_gain and deep['inference_ms_per_ticket'] <= max_ms:
        return 'DistilBERT', f'Validation macro F1 gain {gain:+.4f} meets {min_gain:.2f}; CPU latency is within {max_ms:g} ms.'
    return 'TF-IDF + LR', f'DistilBERT validation macro F1 gain {gain:+.4f} or CPU latency does not meet the preset deployment criteria.'


def disagreement_report(frame, target, split, base, deep, reports):
    actual = frame[target].to_numpy()
    b_ok, d_ok = base == actual, deep == actual
    outcomes = np.select([b_ok & d_ok, ~b_ok & d_ok, b_ok & ~d_ok],
                         ['both_correct', 'distilbert_wins', 'baseline_wins'], default='both_wrong')
    report = pd.DataFrame({'text': frame.text, 'actual': actual, 'baseline': base,
                           'distilbert': deep, 'outcome': outcomes})
    report['hypothesis'] = report.outcome.map({
        'both_correct': 'Both models may recognize clear issue or urgency cues.',
        'distilbert_wins': 'Contextual token representation may help; inspect the wording to confirm.',
        'baseline_wins': 'Direct lexical cues may be sufficient; fine-tuning on limited examples may be less reliable.',
        'both_wrong': 'Ambiguous or competing cues, or insufficient examples, may contribute.'})
    report.to_csv(reports / f'{target}_{split}_error_analysis.csv', index=False)
    counts = report.outcome.value_counts().to_dict()
    lines = [f'{target} / {split}: {counts}']
    for outcome in ['distilbert_wins', 'baseline_wins', 'both_correct', 'both_wrong']:
        subset = report[report.outcome == outcome]
        if subset.empty:
            lines.append(f'  {outcome}: no observed examples.')
        else:
            for row in subset.head(2).itertuples():
                lines.append(f'  {outcome}: {row.text} | actual={row.actual}, baseline={row.baseline}, DistilBERT={row.distilbert}. Hypothesis: {row.hypothesis}')
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT.parent / 'Task 1' / 'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--include-priority', action='store_true')
    parser.add_argument('--baseline-only', action='store_true', help='Preflight only: no test loading or deployment decision')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or not 8 <= args.max_length <= 512:
        parser.error('Positive epochs, batch size, threads and max length between 8 and 512 required')
    output = args.output_dir
    reports = output / 'reports'
    if args.baseline_only:
        # Never overwrite final reports or artifacts when preflighting.
        output = output / 'preflight'
        reports = output / 'reports'
    for directory in [reports, output / 'models']:
        directory.mkdir(parents=True, exist_ok=True)
    train, val = [read_split(args.data_dir / f'{name}.csv') for name in ['train', 'validation']]
    check_split(train, val)
    print(f'Train: {len(train)} | Validation: {len(val)} | Test: not opened', flush=True)
    predictors, records, val_preds, bundle = {}, [], {}, {}
    deep_targets = [] if args.baseline_only else list(TARGETS if args.include_priority else ['category'])
    if deep_targets:
        import torch
        torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        for target in TARGETS:
            model, elapsed, params = fit_baseline(train, target)
            path = output / 'models' / f'word_{target}.joblib'
            joblib.dump(model, path)
            model = joblib.load(path)
            bundle[target] = model
            predictors['TF-IDF + LR', target] = (model.predict, elapsed, 'CPU', path)
            print(f'Baseline {target} best params: {params}', flush=True)
        joblib.dump(bundle, output / 'models' / 'baseline.joblib')
        for target in deep_targets:
            print(f'Fine-tuning DistilBERT for {target}...', flush=True)
            predictors['DistilBERT', target] = fit_distilbert(train, val, target, args, output)
        for (name, target), (predict, elapsed, device, path) in predictors.items():
            metrics, pred = evaluate(predict, val, target)
            latency = benchmark(predict, val.text)
            row = {'model': name, 'target': target, 'split': 'validation', **metrics,
                   'training_seconds': elapsed, 'inference_ms_per_ticket': latency,
                   'training_device': device, 'inference_device': 'CPU', 'artifact_mb': size_mb(path)}
            records.append(row)
            val_preds[name, target] = pred
            print(f'{name} / {target}: {metrics}, {latency:.3f} ms/ticket', flush=True)
        pd.DataFrame(records).to_csv(reports / 'validation_comparison.csv', index=False)
        if args.baseline_only:
            print('Baseline-only preflight complete. Test set remains unopened.')
            return
        selections, analysis = {}, []
        for target in TARGETS:
            base = next(r for r in records if r['model'] == 'TF-IDF + LR' and r['target'] == target)
            deep = next((r for r in records if r['model'] == 'DistilBERT' and r['target'] == target), None)
            chosen, reason = select_model(base, deep)
            path = predictors[chosen, target][3]
            selections[target] = {'model': chosen, 'reason': reason, 'path': path.relative_to(output).as_posix(),
                                  'max_length': args.max_length if chosen == 'DistilBERT' else None}
            if deep:
                analysis += disagreement_report(val, target, 'validation', val_preds['TF-IDF + LR', target], val_preds['DistilBERT', target], reports)
        (reports / 'deployment_selection.json').write_text(json.dumps(selections, indent=2), encoding='utf-8')
        print('Deployment selection frozen using validation only. Now opening test data.', flush=True)
        test = read_split(args.data_dir / 'test.csv')
        check_split(train, test)
        check_split(val, test)
        test_preds = {}
        for row in list(records):
            key = row['model'], row['target']
            metrics, pred = evaluate(predictors[key][0], test, row['target'])
            test_preds[key] = pred
            records.append({**row, **metrics, 'split': 'test'})
            labels = sorted(train[row['target']].unique())
            for split, frame, preds in [('validation', val, val_preds[key]), ('test', test, pred)]:
                cm = confusion_matrix(frame[row['target']], preds, labels=labels)
                pd.DataFrame(cm, index=labels, columns=labels).rename_axis('actual').to_csv(reports / f'{row["model"].replace(" + ", "_").lower()}_{row["target"]}_{split}_confusion.csv')
        for target in deep_targets:
            analysis += disagreement_report(test, target, 'test', test_preds['TF-IDF + LR', target], test_preds['DistilBERT', target], reports)
    table = pd.DataFrame(records)
    table.to_csv(reports / 'model_comparison.csv', index=False)
    columns = ['model', 'target', 'split', 'accuracy', 'macro_f1', 'training_seconds', 'inference_ms_per_ticket', 'artifact_mb']
    text = table[columns].to_string(index=False, float_format=lambda v: f'{v:.4f}')
    metadata = {'training_rows': len(train), 'validation_rows': len(val), 'test_rows': len(test),
                'platform': platform.platform(), 'processor': platform.processor() or platform.machine(),
                'threads': args.threads, 'seed': SEED, 'epochs': args.epochs, 'max_length': args.max_length,
                'inference_benchmark': 'CPU, validation texts, batch size 1, 5 warmups, 2 passes; no model load or network',
                'training_timing': 'Baseline CV + refit; DistilBERT Trainer.train includes validation and checkpoints; excludes model download/tokenization setup.'}
    (reports / 'benchmark_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    selected = '; '.join(f'{target}: {item["model"]}' for target, item in selections.items())
    cat = selections['category']['model']
    cat_metrics = next(r for r in records if r['target']=='category' and r['model']==cat and r['split']=='validation')
    justification = [f'1. Deploy {selected}; the choice was frozen on validation results before test evaluation.',
                     f'2. The chosen category model achieved validation accuracy {cat_metrics["accuracy"]:.4f} and macro F1 {cat_metrics["macro_f1"]:.4f}.',
                     f'3. Category CPU inference averages {cat_metrics["inference_ms_per_ticket"]:.3f} ms/ticket; saved model size is {cat_metrics["artifact_mb"]:.2f} MB.',
                     '4. TF-IDF generally needs less compute and memory; DistilBERT is justified only by sufficient measured validation improvement and acceptable latency. Actual hosting cost requires workload and pricing data.',
                     '5. Repeated synthetic templates limit generalization; validate on real, independently collected tickets before production use.']
    (reports / 'deployment_justification.txt').write_text('\n'.join(justification)+'\n', encoding='utf-8')
    (reports / 'error_analysis.txt').write_text('\n'.join(analysis)+'\n', encoding='utf-8')
    summary = '\n'.join(['MODEL COMPARISON', text, '', 'DEPLOYMENT JUSTIFICATION', *justification, '',
                         'Validation-only selection reasons:', *[f'{t}: {v["reason"]}' for t,v in selections.items()], '',
                         'Timing: see benchmark_metadata.json; latency measured on validation for both split rows.', '', 'ERROR ANALYSIS', *analysis])
    (reports / 'comparison_summary.txt').write_text(summary+'\n', encoding='utf-8')
    print('\n'+summary, flush=True)


if __name__ == '__main__':
    main()
