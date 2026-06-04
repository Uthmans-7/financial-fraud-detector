from src.data_pipeline import load_and_stratify_fraud_data
from src.model_engine import FraudClassifierModel
from src.evaluator import evaluate_classifier_performance, analyze_precision_recall_surface

def run_unconfigured_baseline():
    DATA_PATH = "data/creditcard.csv"
    
    print("Executing Standard Baseline Ingestion...")
    X_train, X_test, y_train, y_test = load_and_stratify_fraud_data(DATA_PATH)
    
    # Initialize the default model with standard, unweighted loss tracking
    baseline_model = FraudClassifierModel(use_cost_sensitivity=False)
    baseline_model.train(X_train, y_train)
    
    # Perform standard inference using scikit-learn's default 0.5 threshold boundary
    y_pred_classes = baseline_model.predict_classes(X_test)
    y_probs = baseline_model.predict_probabilities(X_test)
    
    # Output the standard metrics
    evaluate_classifier_performance(y_test, y_pred_classes, "Standard Baseline (Threshold = 0.5)")
    analyze_precision_recall_surface(y_test, y_probs)

if __name__ == "__main__":
    run_unconfigured_baseline()