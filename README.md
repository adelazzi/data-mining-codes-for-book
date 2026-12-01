# First Step in Data Mining — Lab Code

<div align="center">

*What You Need to Know About Data Mining*

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://github.com/adelazzi/data-mining-codes-for-book/actions/workflows/tests.yml/badge.svg)](https://github.com/adelazzi/data-mining-codes-for-book/actions/workflows/tests.yml)

> **The code for the practical labs of the book *First Step in Data Mining*.**
>
> *One folder per chapter, one section per lab.*

</div>

Every algorithm is here twice: a **short from-scratch version** (NumPy, a few dozen lines)
to see how it works, and the **scikit-learn version** used in practice. Each lab file
follows the book's lab numbers, and every file is kept short (under 80 lines) and easy to read.

---

## 📂 Chapters and labs

| Chapter | Folder | Key files | Labs |
|:--|:--|:--|:--|
| 2. Data preprocessing | [`ch02-preprocessing/`](ch02-preprocessing) | `scaling.py`, `outliers.py`, `pca.py` | 2.1–2.5 |
| 3. Distance measures | [`ch03-distances/`](ch03-distances) | `distances.py` | 3.1–3.5 |
| 4. Performance measures | [`ch04-metrics/`](ch04-metrics) | `metrics.py` | examples |
| 5. K-Nearest Neighbours | [`ch05-knn/`](ch05-knn) | `knn.py` | 5.1–5.12 |
| 6. Naive Bayes | [`ch06-naive-bayes/`](ch06-naive-bayes) | `multinomial_nb.py`, `gaussian_nb.py` | 6.1–6.5 |
| 7. Decision trees | [`ch07-decision-trees/`](ch07-decision-trees) | `decision_tree.py` | 7.1–7.6 |
| 8. Support Vector Machines | [`ch08-svm/`](ch08-svm) | `svm_scratch.py` | 8.1–8.5 |
| 9. Neural networks | [`ch09-neural-networks/`](ch09-neural-networks) | `mlp_scratch.py` | 9.1–9.4 |
| 11. K-Means | [`ch11-kmeans/`](ch11-kmeans) | `kmeans.py` | 11.1–11.4 |
| 12. K-Medoids | [`ch12-kmedoids/`](ch12-kmedoids) | `pam.py`, `clara.py` (extra) | 12.1–12.4 |
| 13. Hierarchical clustering | [`ch13-hierarchical/`](ch13-hierarchical) | `agnes.py`, `diana.py` | 13.1–13.5 |
| 14. DBSCAN | [`ch14-dbscan/`](ch14-dbscan) | `dbscan.py` | 14.1–14.5 |
| 15–16. Parallel computing, MPI | [`ch16-mpi/`](ch16-mpi) | `scatter_gather.py`, `matvec.py`, `speedup.py` | 16.1–16.4 |

The labs are in files named after them (`lab5_1_to_5_6.py`, `lab13_4_13_5.py`, ...), and the
code listings printed in the book are included as they are (`preprocessing_steps.py`,
`knn_sklearn.py`, `kmeans_iris.py`, `hello_mpi.py`, ...). Each folder's README lists every
file. Chapters 1, 10 and 15 are theory only.

**How the code is written.** The from-scratch files reuse ready-made tools for the plumbing
so the idea stays visible: for example `scipy.spatial.distance.cdist` computes all the
distances at once — exactly the `euclidean()` function you write in Chapter 3, applied to
every pair of points.

Other folders: [`datasets/`](datasets) (the data used by the labs) and `tests/` (checks that
every from-scratch algorithm agrees with scikit-learn).

---

## 🚀 Getting started

```bash
git clone https://github.com/adelazzi/data-mining-codes-for-book.git
cd data-mining-codes-for-book
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If installing `mpi4py` fails, install an MPI library first (see *MPI* below), or remove
`mpi4py` from `requirements.txt` if you don't need Chapter 16.

Run any file from the repository root:

```bash
python ch05-knn/knn.py
python ch05-knn/lab5_1_to_5_6.py
```

### MPI (Chapter 16)

`mpi4py` needs an MPI library. Install one with your package manager
(`sudo apt install openmpi-bin libopenmpi-dev`, `brew install open-mpi`) or with pip
(`pip install mpich`), then:

```bash
mpirun -np 4 python ch16-mpi/hello_mpi.py
```

### Internet access

Everything runs offline except the Chapter 6 files (they download the 20 Newsgroups texts
once, about 14 MB) and `ch03-distances/load_diabetes.py` (the book's listing; the same file
is already in `datasets/small/`). The large `datasets/big/diabetic_data.csv` is fetched with
`python datasets/download_big.py`.

---

## 📖 How to use with the book

1. **Read the lab in the book**, for example *Lab 5.6 — Choosing the best K*.
2. **Open the matching file**: the chapter folder, then the file whose name contains the
   lab number (`ch05-knn/lab5_1_to_5_6.py`). Each lab starts with a `# Lab 5.6` comment.
3. **Try it yourself first**, then run the file and compare with your answer:
   `python ch05-knn/lab5_1_to_5_6.py`
4. **Change one thing and run again**: a parameter (`K`, `eps`, `C`...), the dataset, or
   the amount of noise. Watch how the result changes.
5. **Look inside the algorithm**: open the from-scratch file (`knn.py`) to see how it
   works in a few lines, and compare its result with scikit-learn's.

Tips: always evaluate on data the model has not seen, and remember that no algorithm
is best for every dataset.

---

## ✅ Tests

```bash
pytest
```

The tests compare every from-scratch implementation with scikit-learn or SciPy.
`RUN_SCRIPTS=1 pytest` also runs every file (about 2 minutes); GitHub Actions does both
at every push.

---

## 📄 License

The code in this repository is released under the [MIT License](LICENSE): you may use,
copy, modify and share it, as long as you keep the copyright notice. The book itself is
not covered by this license. The datasets keep the licenses of their original sources
(see each `datasets/*/README.md`).
