"""Run predictions with the two saved word-level baselines."""
import argparse
from pathlib import Path
import joblib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text', help='Support ticket text')
    args = parser.parse_args()
    text = ' '.join(args.text.lower().split())
    if not text:
        parser.error('Ticket must not be blank')
    models = joblib.load(Path(__file__).resolve().parent / 'models' / 'baseline.joblib')
    for target, model in models.items():
        label = model.predict([text])[0]
        confidence = model.predict_proba([text])[0].max()
        print(f'{target}: {label} | model probability: {confidence:.4f}')


if __name__ == '__main__':
    main()
