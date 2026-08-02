# Interpretable News Bias Detection

A sentence-level news-bias classification study comparing an interpretable **TF-IDF + Logistic Regression** baseline with a fine-tuned **BERT** model.

The central question is not only whether a transformer performs better, but whether its improvement justifies the loss of direct feature-level interpretability.

## Main findings

- **BERT achieved higher recall for biased sentences**: `0.708` versus `0.556` for TF-IDF.
- **BERT achieved the higher biased-class F1 score**: `0.569` versus `0.516`.
- **TF-IDF achieved slightly higher accuracy**: `0.549` versus `0.535`.
- The linear TF-IDF model allows direct inspection of influential words and bigrams, while BERT captures context but is less transparent.

![Model comparison](figures/model_comparison.png)

## Why this project matters

News bias is contextual and subjective. The same words may be neutral in one sentence and evaluative in another. This makes the task useful for studying the trade-off between:

- contextual representation and interpretability;
- minority-class recall and false positives;
- model complexity and small-data performance.

## Dataset and leakage-safe splitting

The source dataset contains the first 20 sentences of 46 news articles covering four events. Sentences were rated on a four-point bias scale by multiple annotators.

The preprocessing pipeline:

1. reshapes the source data into one row per sentence annotation;
2. maps scores `1–2` to **not biased** and `3–4` to **biased**;
3. normalizes sentence whitespace;
4. creates train, validation, and test splits using `GroupShuffleSplit` by article ID.

Splitting by article is essential because the same article appears multiple times through different annotations. It prevents near-identical sentence content from leaking across data splits.

## Models

### TF-IDF + Logistic Regression

- lowercase text;
- English stop-word removal;
- unigrams and bigrams;
- vocabulary capped at 20,000 features;
- class-balanced Logistic Regression.

The model provides an interpretable baseline through its learned feature coefficients.

![Top TF-IDF features](figures/top_tfidf_features.png)

These indicators describe associations in this dataset; they should not be interpreted as universally biased or unbiased words.

### BERT

- `bert-base-uncased`;
- maximum sequence length of 256 tokens;
- class-weighted cross-entropy;
- three training epochs;
- batch size 8 for training and 16 for evaluation;
- best checkpoint selected using validation F1.

## Test results

| Model | Accuracy | Precision (biased) | Recall (biased) | F1 (biased) |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.549 | 0.482 | 0.556 | 0.516 |
| BERT | 0.535 | 0.475 | **0.708** | **0.569** |

BERT is more sensitive to biased content, but this comes with lower precision and more false-positive bias predictions. TF-IDF remains competitive and is easier to audit.

## Repository structure

```text
interpretable-news-bias-detection/
├── README.md
├── requirements.txt
├── src/
│   ├── preprocess.py
│   ├── train_tfidf.py
│   └── train_bert.py
├── notebooks/
│   └── bert_experiments.ipynb
├── data/
│   └── README.md
├── results/
│   ├── model_metrics.csv
│   ├── bert_test_metrics.json
│   └── top_tfidf_features.csv
└── figures/
    ├── model_comparison.png
    └── top_tfidf_features.png
```

## Installation

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Data preparation

Download the original dataset and place it in the repository root as:

```text
Sora_LREC2020_biasedsentences.csv
```

Then run:

```bash
python src/preprocess.py
```

This generates:

```text
data_preprocess/
├── train.csv
├── val.csv
└── test.csv
```

The original data and generated splits are intentionally excluded from Git.

## Run the TF-IDF model

```bash
python src/train_tfidf.py --data-dir data_preprocess
```

Outputs include test metrics, predictions, feature coefficients, and serialized model artifacts.

## Run the BERT model

```bash
python src/train_bert.py --data-dir data_preprocess --epochs 3
```

A CUDA-capable GPU is recommended. Checkpoints and trained weights are ignored by Git to keep the repository lightweight.

## Limitations

- The dataset is small for transformer fine-tuning.
- Bias labels represent subjective crowd judgments rather than objective ground truth.
- Multiple annotations of the same sentence increase label variability.
- The four news events limit topic diversity and out-of-domain generalization.
- TF-IDF coefficients reveal correlations within this dataset, not universal linguistic causes of bias.

## My contribution

This project was completed with Jessica Boon. My main contributions were:

- implementing the article-grouped preprocessing and data splits;
- implementing and fine-tuning the BERT classifier;
- adding class-weighted training for label imbalance;
- evaluating and analysing the BERT results;

## License

This repository is shared for educational and portfolio purposes. The code may not be copied, redistributed, or reused without permission from the authors.

The original dataset is not included and remains subject to its own terms and conditions.
