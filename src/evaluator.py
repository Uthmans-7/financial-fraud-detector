import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve, auc

def evaluate_classifier_performance(y_true: pd.Series, y_pred_classes: np.ndarray, title: str) -> dict:
    """
    Computes standard categorical metrics and outputs a clean confusion matrix layout.
    """
    acc = accuracy_score(y_true, y_pred_classes)
    prec = precision_score(y_true, y_pred_classes, zero_division=0)
    rec = recall_score(y_true, y_pred_classes, zero_division=0)
    f1 = f1_score(y_true, y_pred_classes, zero_division=0)
    cm = confusion_matrix(y_true, y_pred_classes, labels=[0, 1])
    
    print(f"\n==================================================")
    print(f"PERFORMANCE SCORECARD: {title.upper()}")
    print(f"==================================================")
    print(f"Accuracy (Overall Correctness):   {acc * 100:.3f}%")
    print(f"Precision (False Alarm Defense):  {prec * 100:.3f}%")
    print(f"Recall (Fraud Detection Rate):    {rec * 100:.3f}%")
    print(f"F1-Score (Harmonic Equilibrium):  {f1:.4f}")
    
    print("\n--- Confusion Matrix Matrix Output ---")
    print(f"True Negatives  (Legit Correct): {cm[0][0]:<7} | False Positives (False Alarms): {cm[0][1]}")
    print(f"False Negatives (Missed Fraud):  {cm[1][0]:<7} | True Positives  (Fraud Caught):  {cm[1][1]}")
    
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def analyze_precision_recall_surface(y_true: pd.Series, y_probs: np.ndarray) -> float:
    """
    Computes the Precision-Recall Area Under the Curve (PR-AUC). 
    Highly superior to ROC-AUC for datasets with severe class imbalances.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    pr_auc_score = auc(recalls, precisions)
    print(f"Precision-Recall AUC (PR-AUC):     {pr_auc_score:.4f}")
    return pr_auc_score


def apply_custom_decision_threshold(y_probs: np.ndarray, threshold: float) -> np.ndarray:
    """
    Bypasses scikit-learn's hardcoded 0.5 threshold. Converts raw Sigmoid 
    probabilities into discrete binary classes using an explicit decision boundary.
    """
    return (y_probs >= threshold).astype(int)