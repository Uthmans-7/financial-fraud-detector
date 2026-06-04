
# Credit Card Fraud Detection with Logistic Regression

This project uses Logistic Regression to detect fraudulent credit card transactions using the Kaggle dataset of 284,807 European card transactions. 

Because fraud makes up only 0.17% of the dataset, a standard model fails by classifying everything as legitimate. This project implements cost-sensitive learning and manual threshold adjustments to catch hidden fraud cases without relying on complex neural networks.

## Core Software Architecture

The codebase relies on a separation of concerns, isolating data ingestion pipelines, structural optimization solvers, and threshold calibration layers.

```text
financial_fraud_detector/
│
├── data/                       # Local raw matrix storage (creditcard.csv)
│
├── models/                     # Production binary artifacts (.pkl)
│
├── src/                        # Functional execution engine modules
│   ├── __init__.py
│   ├── data_pipeline.py        # Stratified validation splitting and 
│   ├── model_engine.py         # Cost-weighted log-loss optimization 
│   └── evaluator.py            # Precision-Recall AUC analysis and 
│
├── main_baseline.py            # Standard unweighted optimization (Accuracy Trap)
├── main_optimized.py           # Production cost-sensitive threshold-tuned entry point
└── requirements.txt            # Explicit third-party dependency manifest

```

## Architectural Solutions to Real-World Machine Learning Challenges

### 1. Solving the 99.9% Accuracy Trap via Cost-Sensitive Learning

With a positive class density of only 0.17% (492 fraud cases out of 284,807 rows), standard unweighted Binary Cross-Entropy loss collapses into a trivial local minimum, classifying all rows as legitimate to achieve high accuracy while missing 35.7% of actual attacks.

This production model maps an optimized cost-multiplier vector ($w$) directly into the Binary Cross-Entropy objective function:

$$J(W, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ w_1 \cdot y^{(i)} \log(\hat{y}^{(i)}) + w_0 \cdot (1 - y^{(i)}) \log(1 - \hat{y}^{(i)}) \right]$$

Using the inverse frequency distribution formula, the weight coefficient for a fraudulent transaction ($w_1$) scales to roughly 289.43, while a clean transaction ($w_0$) scales to 0.50. This mathematically tells the gradient descent algorithm that missing a single fraudulent transaction is **578 times more costly** than a false alarm, warping the loss surface into a balanced convex bowl that forces convergence based on minority class patterns.

### 2. Selective Outlier-Robust Scaling

While features `V1` through `V28` are pre-processed PCA components, the raw `Time` and `Amount` columns contain extreme macroeconomic outliers. Instead of using standard variance scaling, which compresses normal data points when massive outliers are present, we deploy a `RobustScaler` mapping the median and Interquartile Range (IQR):

$$\text{Scaled Value} = \frac{x - \text{median}}{\text{IQR}}$$

This insulates the linear decision hyperplane from being warped by extreme transactional anomalies.

### 3. Precision-Recall Strategic Threshold Calibration

Standard classifiers use a default 0.5 Sigmoid probability cutoff. In financial security, the cost of a False Negative (missed fraud) far outweighs the operational cost of a False Positive (sending an automated verification text). By extracting raw post-activation probabilities and down-shifting the decision threshold to `0.20`, we optimize the engine for maximum fraud containment.

---

## System Operational Scorecard

The performance differential across both validation architectures on identical stratified test cuts demonstrates the impact of cost-sensitive design:

| Engineering Vector | Standard Baseline (Threshold = 0.5) | Cost-Weighted Engine (Threshold = 0.2) | Production Significance |
| --- | --- | --- | --- |
| **Global Accuracy** | 99.916% | 90.267% | Baseline accuracy is high due to majority class dominance. The drop to 90.26% is expected when penalizing majority class errors. |
| **Recall (Detection Rate)** | 64.286% | **93.878%** | **The Production Win:** Missed fraud instances dropped from 35 cases down to just 6. |
| **Precision (True Signal Rate)** | 82.895% | 1.634% | Operational cost of flagging 5,538 clean transactions to guarantee massive fraud capture. |
| **PR-AUC Score** | 0.7377 | **0.7622** | Proves the cost-sensitive loss function structurally improved the model's overall separation capacity. |

---

## Execution Routine

To reproduce the scorecard comparisons or run validation inferences inside your terminal workspace:

```bash
# 1. Initialize and activate the isolated virtual environment
source venv/bin/activate

# 2. Execute the unconfigured unweighted baseline run
python3 main_baseline.py

# 3. Execute the cost-sensitive production pipeline
python3 main_optimized.py

```
