from src.data_pipeline import load_and_stratify_fraud_data
from src.model_engine import FraudClassifierModel
from src.evaluator import evaluate_classifier_performance, analyze_precision_recall_surface, apply_custom_decision_threshold

def run_production_optimized_pipeline():
    DATA_PATH = "data/creditcard.csv"
    MODEL_SAVE_PATH = "models/production_fraud_classifier.pkl"
    OPTIMIZED_THRESHOLD = 0.20
    
    print("Executing Production Pipeline Ingestion...")
    X_train, X_test, y_train, y_test = load_and_stratify_fraud_data(DATA_PATH)
    
    # 1. Train the classifier using cost-sensitive inverse weight scale vectors
    optimized_model = FraudClassifierModel(use_cost_sensitivity=True)
    optimized_model.train(X_train, y_train)
    
    # 2. Extract raw post-activation continuous Sigmoid probabilities
    y_probs = optimized_model.predict_probabilities(X_test)
    
    # 3. Perform manual optimization by shifting the decision boundary to 0.20
    y_custom_classes = apply_custom_decision_threshold(y_probs, threshold=OPTIMIZED_THRESHOLD)
    
    # 4. Generate the performance scorecard
    evaluate_classifier_performance(
        y_test, y_custom_classes, f"Cost-Weighted Engine (Optimized Threshold = {OPTIMIZED_THRESHOLD})"
    )
    analyze_precision_recall_surface(y_test, y_probs)
    
    # 5. Serialize optimized weight artifacts to storage disk
    optimized_model.save(MODEL_SAVE_PATH)

if __name__ == "__main__":
    run_production_optimized_pipeline()