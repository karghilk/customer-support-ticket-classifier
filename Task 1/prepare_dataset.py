"""Generate, clean and jointly stratify a synthetic support-ticket dataset."""
from pathlib import Path
import json

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

ISSUES = {
    "billing": [
        "My card was charged twice for the same purchase.",
        "The refund has not appeared in my bank account.",
        "The amount on my invoice differs from the agreed price.",
        "My payment was declined even though funds are available.",
    ],
    "technical": [
        "The mobile app closes whenever I open the checkout screen.",
        "The website returns an error when I submit the form.",
        "The dashboard fails to load after the latest update.",
        "The search page stops responding when I apply filters.",
    ],
    "account": [
        "I cannot sign in with my registered email address.",
        "The password reset message never reaches my inbox.",
        "I cannot change the phone number linked to my profile.",
        "My verification code is rejected even when entered correctly.",
    ],
    "delivery": [
        "My parcel has not arrived by the promised date.",
        "Tracking shows the package as delivered but I did not receive it.",
        "The shipping address on my order is incorrect.",
        "The tracking status has not changed since dispatch.",
    ],
    "product": [
        "The item I received does not match the product description.",
        "A component is missing from the package I received.",
        "The product arrived with visible damage.",
        "The item I bought is incompatible with my existing equipment.",
    ],
}

CONTEXTS = [
    "I noticed this yesterday evening.",
    "This is the first time I have reported this issue.",
    "I already checked the help center.",
    "I contacted support about this earlier.",
    "I checked the information in my confirmation email.",
    "I am following up after reviewing my recent activity.",
    "I noticed the problem while using my phone.",
    "I have included the relevant details in this request.",
    "I checked the available options before contacting you.",
    "I would appreciate guidance on the next steps.",
]

IMPACT = {
    "low": [
        "There is no immediate deadline for this.",
        "I can continue using the service for now.",
        "Please review this whenever convenient.",
        "A response later this week would be fine.",
        "This is not affecting my current plans.",
    ],
    "medium": [
        "I need a response within the next two days.",
        "This is causing inconvenience but I have a temporary workaround.",
        "I would like this resolved before my next scheduled activity.",
        "Part of my planned work is delayed because of this.",
        "Please help me resolve this by tomorrow.",
    ],
    "high": [
        "This is blocking an important activity due today.",
        "I have no workaround and need immediate assistance.",
        "I cannot complete an essential task until this is resolved.",
        "There is a time sensitive deadline approaching today.",
        "The issue has stopped my current work and needs urgent attention.",
    ],
}


def build_dataset():
    records = []
    for category, issues in ISSUES.items():
        for priority, impacts in IMPACT.items():
            for i, issue in enumerate(issues):
                for j, context in enumerate(CONTEXTS):
                    impact = impacts[(i + j) % len(impacts)]
                    text = f"{context} {issue} {impact}" if j % 2 else f"{issue} {impact} {context}"
                    records.append({"text": text, "category": category, "priority": priority})
    raw = pd.DataFrame(records).sample(frac=1, random_state=SEED).reset_index(drop=True)
    # Add 15 formatting variants to demonstrate cleaning and deduplication.
    duplicates = raw.head(15).copy()
    duplicates["text"] = "  " + duplicates["text"].str.upper() + "  "
    return pd.concat([raw, duplicates], ignore_index=True)


def clean_dataset(raw):
    df = raw.dropna(subset=["text", "category", "priority"]).copy()
    df["text"] = df["text"].str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
    df = df[df["text"].ne("")]
    # Do not silently resolve conflicting labels for identical normalized text.
    conflicts = df.groupby("text")[["category", "priority"]].nunique()
    if (conflicts > 1).any().any():
        raise ValueError("Conflicting labels found for duplicate text.")
    return df.drop_duplicates(subset="text").reset_index(drop=True)


def strata(df):
    return df["category"] + "|" + df["priority"]


def split_dataset(df):
    train, remaining = train_test_split(
        df, test_size=0.30, random_state=SEED, stratify=strata(df)
    )
    validation, test = train_test_split(
        remaining, test_size=0.50, random_state=SEED, stratify=strata(remaining)
    )
    return {"train": train, "validation": validation, "test": test}


def verify(df, splits):
    assert len(df) == 600
    assert df["text"].is_unique
    assert not df.isna().any().any()
    assert df["text"].eq(df["text"].str.lower().str.strip()).all()
    assert df.groupby(["category", "priority"]).size().eq(40).all()
    expected = {"train": (420, 28), "validation": (90, 6), "test": (90, 6)}
    seen = set()
    for name, part in splits.items():
        size, per_pair = expected[name]
        assert len(part) == size
        assert part.groupby(["category", "priority"]).size().eq(per_pair).all()
        texts = set(part["text"])
        assert len(texts) == size and not seen.intersection(texts)
        seen.update(texts)
    assert seen == set(df["text"])


def main():
    DATA.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    raw = build_dataset()
    clean = clean_dataset(raw)
    splits = split_dataset(clean)
    verify(clean, splits)
    raw.to_csv(DATA / "raw_tickets.csv", index=False)
    clean.to_csv(DATA / "tickets.csv", index=False)
    for name, part in splits.items():
        part.to_csv(DATA / f"{name}.csv", index=False)

    all_sets = {"total": clean, **splits}
    category_counts = pd.DataFrame({name: part["category"].value_counts() for name, part in all_sets.items()}).sort_index()
    priority_counts = pd.DataFrame({name: part["priority"].value_counts() for name, part in all_sets.items()}).sort_index()
    summary = {
        "source": "Synthetic tickets generated by prepare_dataset.py; no real customer data",
        "random_seed": SEED,
        "raw_rows": len(raw),
        "clean_rows": len(clean),
        "duplicate_rows_removed": len(raw) - len(clean),
        "missing_values_after_cleaning": int(clean.isna().sum().sum()),
        "split_rows": {name: len(part) for name, part in splits.items()},
        "category_counts": category_counts.to_dict(),
        "priority_counts": priority_counts.to_dict(),
        "joint_class_counts": {name: {k: int(v) for k, v in strata(part).value_counts().sort_index().items()} for name, part in all_sets.items()},
        "exact_text_overlap": 0,
        "validation_status": "PASS",
    }
    (REPORTS / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report = (
        "CUSTOMER SUPPORT TICKET CLASSIFIER - DATASET SUMMARY\n"
        f"Raw rows: {len(raw)}\nClean rows: {len(clean)}\n"
        f"Duplicates removed: {len(raw) - len(clean)}\n"
        f"Missing values after cleaning: {summary['missing_values_after_cleaning']}\n\n"
        "SPLIT COUNTS\n" + "\n".join(f"{name}: {len(part)} ({len(part)/len(clean):.0%})" for name, part in splits.items())
        + "\n\nCATEGORY COUNTS\n" + category_counts.to_string()
        + "\n\nPRIORITY COUNTS\n" + priority_counts.to_string()
        + "\n\nAll 15 category-priority pairs: 40 total, 28 train, 6 validation, 6 test each.\n"
        "Exact text overlap between splits: 0\nDataset validation: PASS\n"
    )
    (REPORTS / "dataset_summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
