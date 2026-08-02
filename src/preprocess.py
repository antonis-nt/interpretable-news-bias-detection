import os
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

data_path = "Sora_LREC2020_biasedsentences.csv"
output_dir = "data_preprocess"

def to_binary(score):
    # 1,2=not biased and 3,4=biased
    score = int(score)
    return 0 if score in (1, 2) else 1

def main(seed=42, test_size=0.2, val_size=0.1):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path)

    # Build one row per sentence annotation
    rows = []
    for _, r in df.iterrows():
        for i in range(20):
            text = r.get(f"s{i}")
            score = r.get(str(i))

            if pd.isna(text) or pd.isna(score):
                continue

            text = " ".join(str(text).split())
            if not text:
                continue

            score = int(score)
            if score not in (1, 2, 3, 4):
                continue

            rows.append({
                "id_article": r.get("id_article"),
                "id_event": r.get("id_event"),
                "event": r.get("event"),
                "source": r.get("source"),
                "sentence_idx": i,
                "text": text,
                "score_1to4": score,
                "label": to_binary(score),
            })

    data = pd.DataFrame(rows).dropna(subset=["id_article"]).copy()

    print("Total sentences:", len(data))
    print("Label distribution:\n", data["label"].value_counts(normalize=True))

    # Split by article id so to prevent same article appearing in train and test
    groups = data["id_article"].astype(str).values

    # Split train/test
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(data, groups=groups))
    train = data.iloc[train_idx].copy()
    test = data.iloc[test_idx].copy()

    # Validation split from train
    val_rel = val_size / (1 - test_size)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_rel, random_state=seed)
    train_idx2, val_idx = next(gss2.split(train, groups=train["id_article"].astype(str).values))
    val = train.iloc[val_idx].copy()
    train = train.iloc[train_idx2].copy()

    train.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    test.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    print("Train:", len(train), " Val:", len(val), " Test:", len(test))
    print("Train label distribution:\n", train["label"].value_counts(normalize=True))
    print("Unique articles:",
          "train", train["id_article"].nunique(),
          "val", val["id_article"].nunique(),
          "test", test["id_article"].nunique())

if __name__ == "__main__":
    main()