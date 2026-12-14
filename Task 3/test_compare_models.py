"""Local tests of model selection, dataset checks, and reporting (no downloads)."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from compare_models import select_model, check_split, evaluate, disagreement_report, benchmark


class ComparisonTests(unittest.TestCase):
    def test_selection(self):
        base = {'macro_f1': 1.0, 'inference_ms_per_ticket': 1}
        deep = {'macro_f1': 1.0, 'inference_ms_per_ticket': 30}
        self.assertEqual(select_model(base, deep)[0], 'TF-IDF + LR')
        base['macro_f1'] = .80
        self.assertEqual(select_model(base, deep)[0], 'DistilBERT')
        deep['inference_ms_per_ticket'] = 101
        self.assertEqual(select_model(base, deep)[0], 'TF-IDF + LR')
        self.assertEqual(select_model(base, None)[0], 'TF-IDF + LR')

    def test_overlap(self):
        df = pd.DataFrame({'text': ['ticket'], 'category': ['a'], 'priority': ['low']})
        with self.assertRaises(ValueError):
            check_split(df, df)
        check_split(df, df.assign(text=['new ticket']))

    def test_metrics_and_disagreement(self):
        frame = pd.DataFrame({'text': ['a1','a2','b1','b2'], 'category': ['a','a','b','b']})
        base = np.array(['a','b','b','a'])
        deep = np.array(['a','a','a','a'])
        metrics, _ = evaluate(lambda _: base, frame, 'category')
        self.assertEqual(metrics['accuracy'], .5)
        self.assertEqual(metrics['macro_f1'], .5)
        with tempfile.TemporaryDirectory() as temp:
            disagreement_report(frame, 'category', 'validation', base, deep, Path(temp))
            report = pd.read_csv(Path(temp) / 'category_validation_error_analysis.csv')
            self.assertEqual(set(report.outcome), {'both_correct','distilbert_wins','baseline_wins','both_wrong'})

    def test_benchmark(self):
        self.assertGreaterEqual(benchmark(lambda texts: ['a']*len(texts), ['test']), 0)


if __name__ == '__main__':
    unittest.main()
