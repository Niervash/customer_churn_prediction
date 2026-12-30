"""Metrik klasifikasi untuk probabilitas kelas churn."""
from sklearn.metrics import (
    average_precision_score, roc_auc_score, accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix,
)

def evaluate(y, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    average_precision = average_precision_score(y, probabilities)
    roc_auc = roc_auc_score(y, probabilities)
    accuracy = accuracy_score(y, predictions)
    precision = precision_score(y, predictions, zero_division=0)
    recall = recall_score(y, predictions, zero_division=0)
    f1 = f1_score(y, predictions, zero_division=0)
    matrix = confusion_matrix(y, predictions, labels=[0, 1])

    return {
        "average_precision": float(average_precision),
        "roc_auc": float(roc_auc),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": matrix.tolist(),
    }
