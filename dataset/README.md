# Dataset Folder

Place the Reddit Mental Health Dataset CSV downloaded from Kaggle in this folder before training.

For local development, this workspace currently uses a synthetic dataset with 5,400 rows:

- `reddit_mental_health_demo.csv`

It is intentionally noisy and overlapping so model evaluation stays realistic. You can regenerate it with:

```bash
python generate_dataset.py
```

Replace it with the real Kaggle dataset when you are ready.

Example:

```text
dataset/reddit_mental_health.csv
```

If your CSV uses different column names, pass them to `train.py` with `--text-column` and `--label-column`.
