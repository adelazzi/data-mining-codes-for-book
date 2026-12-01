# metrics.py - Confusion matrix and classification metrics (Chapter 4)
import numpy as np
from sklearn import metrics


def confusion(y_true, y_pred):
    """Return TP, TN, FP, FN for a binary problem (1 = positive)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    return tp, tn, fp, fn


def scores(y_true, y_pred):
    tp, tn, fp, fn = confusion(y_true, y_pred)
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if tp + fp else 0.0   # of the predicted positives, how many are right
    recall = tp / (tp + fn) if tp + fn else 0.0      # of the real positives, how many we found
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return accuracy, precision, recall, f1


if __name__ == "__main__":
    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    print("TP, TN, FP, FN =", confusion(y_true, y_pred))
    print("confusion matrix (sklearn):\n", metrics.confusion_matrix(y_true, y_pred))

    ours = scores(y_true, y_pred)
    sk = (metrics.accuracy_score(y_true, y_pred), metrics.precision_score(y_true, y_pred),
          metrics.recall_score(y_true, y_pred), metrics.f1_score(y_true, y_pred))
    for name, a, b in zip(["accuracy", "precision", "recall", "F1"], ours, sk):
        print(f"{name:<10} ours {a:.3f}   sklearn {b:.3f}")
    print(metrics.classification_report(y_true, y_pred))

    # Accuracy is misleading on imbalanced data: 95 negatives, 5 positives, model says "no"
    y_true, y_pred = [0] * 95 + [1] * 5, [0] * 100
    acc, _, rec, f1 = scores(y_true, y_pred)
    print(f"always 'negative': accuracy {acc:.2f}, recall {rec:.2f}, F1 {f1:.2f}")
