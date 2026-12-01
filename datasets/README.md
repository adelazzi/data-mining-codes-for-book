# Datasets

| Folder | Files | Used by |
|---|---|---|
| `small/` | `diabetes.arff` (768 patients), `iris.arff` (150 flowers) | Chapter 3 labs, PCA, Gaussian Naive Bayes |
| `medium/` | `UCI_Credit_Card.csv`, `bank.csv`, `diabetes_012_health_indicators_BRFSS2015.csv` (3,000–4,000-row samples) | Lab 12.4 (credit card); the others are for your own experiments |
| `big/` | `adult.csv`, `online_shoppers_intention.csv`, `diabetic_data.csv` (downloaded) | extra material for larger experiments |

`big/diabetic_data.csv` (19 MB) is not stored in git. Get it with:

```bash
python datasets/download_big.py
```

Each folder's README describes the columns and gives the original source. The labs that
use Iris, breast cancer, digits or 20 Newsgroups load them with scikit-learn
(`load_iris()`, `fetch_20newsgroups()`...), so no file is needed for those.
