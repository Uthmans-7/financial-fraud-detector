import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from typing import Tuple

def load_and_stratify_fraud_data(
    filepath: str, test_size: float = 0.2, random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
    """
    Ingests the 284k transaction matrix, applies selective Robust Scaling 
    to non-PCA attributes, and executes a class-preserving stratified split.
    """
    df = pd.read_csv(filepath)
    
    # Target isolate
    X = df.drop(columns=["Class"])
    y = df["Class"]
    
    # 1. Stratified Split to lock in the 0.17% fraud ratio across both subsets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # 2. Advanced Isolation Scaling
    # V1-V28 are PCA outputs. Time and Amount are raw and contain extreme outliers.
    scaler_time = RobustScaler()
    scaler_amount = RobustScaler()
    
    # We fit_transform on training subsets to eliminate data leakage vectors
    X_train = X_train.copy()
    X_test = X_test.copy()
    
    X_train["Time"] = scaler_time.fit_transform(X_train[["Time"]])
    X_train["Amount"] = scaler_amount.fit_transform(X_train[["Amount"]])
    
    # Transform test targets using weights discovered cleanly from training data
    X_test["Time"] = scaler_time.transform(X_test[["Time"]])
    X_test["Amount"] = scaler_amount.transform(X_test[["Amount"]])
    
    return X_train.to_numpy(), X_test.to_numpy(), y_train, y_test