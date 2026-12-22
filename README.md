# Credit Card Fraud Detection Using Machine Learning and Deep Learning

## 1. Project Overview

This project implements machine learning and deep learning techniques to identify potentially fraudulent credit card transactions.

The project compares two anomaly detection approaches:

- Isolation Forest
- Autoencoder Neural Network

The models are evaluated using multiple classification metrics to understand their effectiveness in detecting fraudulent transactions.

## 2. Project Objectives

- Understand credit card transaction behavior.
- Analyze genuine and fraudulent transactions.
- Perform exploratory data analysis.
- Address the challenges of imbalanced financial datasets.
- Implement Isolation Forest.
- Develop a deep learning Autoencoder.
- Calculate reconstruction errors.
- Compare model performance.
- Identify potential fraudulent transactions.
- Generate managerial insights for financial institutions.

## 3. Dataset Information

- **Dataset:** Credit Card Fraud Detection
- **Primary Source:** Kaggle
- **Alternative Source:** OpenML
- **Kaggle Dataset:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **OpenML Dataset ID:** 1597
- **Dataset File:** creditcard.csv
- **Target Variable:** Class

The notebook automatically downloads the dataset. OpenML is used as a fallback if the Kaggle download fails.

## 4. Dataset Features

| Feature | Description |
|---|---|
| Time | Time elapsed from the first transaction |
| V1–V28 | PCA-transformed transaction features |
| Amount | Transaction amount |
| Class | Transaction classification |

### Target Variable

| Class | Meaning |
|---|---|
| 0 | Genuine Transaction |
| 1 | Fraudulent Transaction |

## 5. Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow
- Keras
- KaggleHub
- Jupyter Notebook

## 6. Project Workflow

1. Import required Python libraries.
2. Automatically download the credit card dataset.
3. Validate dataset features.
4. Analyze genuine and fraudulent transactions.
5. Examine class imbalance.
6. Split the dataset into training and testing sets.
7. Standardize transaction features.
8. Train the Isolation Forest model.
9. Build an Autoencoder neural network.
10. Train the Autoencoder using genuine transactions.
11. Calculate reconstruction errors.
12. Determine the anomaly detection threshold.
13. Evaluate both models.
14. Compare model performance.
15. Export predictions and evaluation results.

## 7. Machine Learning Models

### Isolation Forest

Isolation Forest is an unsupervised anomaly detection algorithm that identifies unusual observations by isolating them through randomly generated trees.

Model configuration:

- Number of Trees: 100
- Contamination: 0.002
- Random State: 42

### Autoencoder

An Autoencoder is a neural network that learns to reconstruct transaction features.

Transactions with unusually high reconstruction errors are flagged as potential anomalies.

### Autoencoder Architecture

| Layer | Neurons |
|---|---:|
| Input Layer | 30 |
| Encoder Layer 1 | 16 |
| Encoder Layer 2 | 8 |
| Decoder Layer | 16 |
| Output Layer | 30 |

### Model Configuration

- Optimizer: Adam
- Loss Function: Mean Squared Error
- Epochs: 10
- Batch Size: 256
- Hidden Layer Activation: ReLU
- Output Activation: Linear
- Threshold: 99.5th percentile of genuine validation reconstruction errors

## 8. Data Preparation

- Training and testing split: 70:30
- Stratified sampling
- StandardScaler feature standardization
- Training-only scaler fitting
- Separate genuine validation data for threshold selection

These steps help reduce data leakage during model evaluation.

## 9. Model Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification performance |
| Precision | Proportion of fraud alerts that are correct |
| Recall | Proportion of actual fraud cases detected |
| F1-Score | Balance between precision and recall |
| ROC-AUC | Ability to distinguish genuine and fraudulent transactions |
| Average Precision | Precision-recall performance |
| Confusion Matrix | Analysis of correct and incorrect predictions |

## 10. Visualizations

- Transaction Class Distribution
- Autoencoder Training and Validation Loss
- Confusion Matrix
- Model Performance Comparison
- Reconstruction Error Analysis

## 11. Project Outputs

- Isolation Forest predictions
- Autoencoder predictions
- Anomaly scores
- Reconstruction errors
- Classification reports
- Confusion matrices
- Model performance comparison

### Exported Files

- `fraud_model_comparison.csv`
- `fraud_test_predictions.csv`

## 12. Business Applications

- Credit card fraud monitoring
- Suspicious transaction identification
- Banking fraud analytics
- Financial risk management
- Transaction monitoring systems
- Fraud investigation prioritization
- Financial loss prevention

## 13. Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook and execute all cells in sequence.

Internet access is required for automatic dataset downloading.

## 14. Managerial Implications

- Identify potentially suspicious transactions.
- Prioritize transactions for fraud investigation.
- Compare fraud detection model effectiveness.
- Reduce unnecessary false-positive alerts.
- Support data-driven fraud risk management.
- Improve understanding of fraud detection performance.

## 15. Limitations

- Fraudulent transactions are significantly less common than genuine transactions.
- Accuracy alone is insufficient for evaluating fraud detection models.
- Anomaly detection results do not confirm fraud.
- Model performance may change as transaction behavior evolves.
- Real-world deployment requires continuous monitoring and validation.

## 16. Conclusion

This project demonstrates the application of machine learning and deep learning in financial fraud detection.

The comparison between Isolation Forest and Autoencoder models provides a practical framework for identifying unusual credit card transactions and evaluating fraud detection performance.

