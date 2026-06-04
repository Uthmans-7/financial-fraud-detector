import joblib
import os
from sklearn.linear_model import LogisticRegression
import numpy as np

class FraudClassifierModel:
    """
    An enterprise-structured interface wrapping a multi-dimensional Logistic 
    Regression solver. Supports both standard and cost-weighted loss surfaces.
    """
    def __init__(self, use_cost_sensitivity: bool = False, random_state: int = 42) -> None:
        self.use_cost_sensitivity = use_cost_sensitivity
        
        # If true, inject the inverse-frequency loss multipliers into the solver
        if use_cost_sensitivity:
            self.model = LogisticRegression(
                class_weight='balanced', 
                max_iter=1000, 
                random_state=random_state,
                solver='lbfgs'
            )
        else:
            self.model = LogisticRegression(
                class_weight=None, 
                max_iter=1000, 
                random_state=random_state,
                solver='lbfgs'
            )

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Fits the logistic coefficients by optimizing either standard 
        or cost-weighted Binary Cross-Entropy Loss.
        """
        print(f"Initializing optimization solver (Cost-Sensitive Mode: {self.use_cost_sensitivity})...")
        self.model.fit(X_train, y_train)
        print("Optimization convergence achieved successfully.")
        print(f"Learned Decision Hyperplane Intercept (Bias): {self.model.intercept_[0]:.4f}")

    def predict_classes(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts hard categorical labels (0 or 1) using the traditional 
        0.5 decision threshold boundary.
        """
        return self.model.predict(X)

    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        """
        Extracts raw continuous Sigmoid activation values [0.0, 1.0] 
        representing the Bernoulli probability of the positive class.
        """
        return self.model.predict_proba(X)[:, 1]

    def save(self, filepath: str) -> None:
        """Serializes the optimized weight matrices permanently to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        print(f"Model artifact successfully serialized to: {filepath}")