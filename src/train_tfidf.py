"""Train an interpretable TF-IDF + Logistic Regression bias classifier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data_preprocess"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/tfidf"))
    parser.add_argument("--max-features", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.data_dir / "train.csv")
    test_df = pd.read_csv(args.data_dir / "test.csv")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=args.max_features,
        ngram_range=(1, 2),
    )
    x_train = vectorizer.fit_transform(train_df["text"])
    x_test = vectorizer.transform(test_df["text"])

    classifier = LogisticRegression(
        max_iter=1_000,
        class_weight="balanced",
        random_state=args.seed,
    )
    classifier.fit(x_train, train_df["label"])
    predictions = classifier.predict(x_test)

    precision, recall, f1, _ = precision_recall_fscore_support(
        test_df["label"], predictions, average="macro", zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(test_df["label"], predictions),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }
    with open(args.output_dir / "test_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    output_predictions = test_df.copy()
    output_predictions["prediction"] = predictions
    output_predictions.to_csv(args.output_dir / "test_predictions.csv", index=False)

    feature_names = np.asarray(vectorizer.get_feature_names_out())
    coefficients = classifier.coef_[0]
    feature_df = pd.DataFrame({"feature": feature_names, "coefficient": coefficients})
    feature_df.sort_values("coefficient", ascending=False).to_csv(
        args.output_dir / "feature_coefficients.csv", index=False
    )

    joblib.dump(vectorizer, args.output_dir / "tfidf_vectorizer.joblib")
    joblib.dump(classifier, args.output_dir / "logistic_regression.joblib")

    print(classification_report(test_df["label"], predictions, digits=3))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
