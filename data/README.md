# Data setup

This repository does not redistribute the original annotated news-bias dataset.

1. Download the **Biased Sentences in News Articles** dataset released with Lim et al. (2020).
2. Save the source CSV as:

```text
Sora_LREC2020_biasedsentences.csv
```

3. Run:

```bash
python src/preprocess.py
```

The preprocessing script creates article-disjoint `train.csv`, `val.csv`, and `test.csv` files under `data_preprocess/`. Grouping by article prevents sentences from the same article from leaking across splits.
