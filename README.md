
# Credit Card Fraud Detection

## Project Overview

This project focuses on building a Machine Learning pipeline to detect fraudulent credit card transactions using an extremely imbalanced dataset.

The main objective is to explore different classification algorithms, compare their performance, and identify the most effective model for detecting fraudulent transactions.

The project follows a structured Machine Learning workflow, starting with Exploratory Data Analysis (EDA) and data preparation, followed by model training, hyperparameter tuning, evaluation, and model persistence.

## Dataset

The project uses the Credit Card Fraud Detection dataset.

- **Total Transactions:** 284,807
- **Legitimate Transactions:** 284,315
- **Fraudulent Transactions:** 492
- **Number of Features:** 30
- **Target Variable:** `Class`

The target variable is binary:
- `0`: Legitimate transaction
- `1`: Fraudulent transaction

### Dataset Features

The dataset contains:
- `Time`: Number of seconds elapsed between each transaction and the first transaction.
- `V1` to `V28`: Numerical features transformed using Principal Component Analysis (PCA).
- `Amount`: Transaction amount.
- `Class`: Target variable indicating whether a transaction is fraudulent.

**Note:** The PCA transformation was already applied to the original dataset. Therefore, no additional PCA transformation was performed.

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

- Dataset structure and statistical analysis.
- Checking missing values and duplicate records.
- Analyzing the target variable distribution.
- Visualizing class imbalance.
- Exploring numerical feature distributions.

### 2. Data Preparation

- Separating input features and target variable.
- Converting the target variable into the appropriate numerical format.
- Splitting the dataset into training and testing sets.
- Using Stratified Train-Test Split to preserve the original class distribution.
- Applying preprocessing through Scikit-learn Pipelines where required.

Duplicate records were investigated but retained in the dataset for this experiment.

### 3. Handling Class Imbalance

Since fraudulent transactions represent a very small percentage of the dataset, accuracy alone is not a reliable evaluation metric.

The project explores imbalance-aware learning approaches, including class weighting and Balanced Random Forest.

### 4. Model Training and Comparison

The following classification algorithms were evaluated:

- Logistic Regression
- Random Forest
- Extra Trees Classifier
- HistGradientBoosting Classifier
- Balanced Random Forest

Each model was evaluated using Stratified K-Fold Cross-Validation.

### 5. Hyperparameter Tuning

GridSearchCV was used to search for optimal hyperparameters for each model.

The primary optimization metric was **Average Precision (AP)**, which is particularly useful for evaluating models on highly imbalanced classification problems.

### 6. Model Evaluation

The selected model was evaluated on the held-out test set using:

- Average Precision (AP)
- ROC-AUC
- Precision
- Recall
- F1-Score
- Confusion Matrix

Average Precision was selected as the primary evaluation metric because detecting fraudulent transactions is more important than maximizing overall classification accuracy.

### 7. Model Selection and Persistence

The best-performing model was selected based on its cross-validation Average Precision score.

The selected pipeline was saved using Joblib, allowing it to be loaded and reused for future predictions without repeating the entire training process.

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Joblib

## Project Structure

```text
Fraud-Detection/
│
├── Fraud_and_Anomaly_Detection_Pipeline.ipynb
├── README.md
├── requirements.txt
└── best_fraud_detection_pipeline.joblib
```

## Installation & Usage

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Fraud-Detection
```

### 2. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib
```

### 3. Download the Dataset

Download the Credit Card Fraud Detection dataset and place `creditcard.csv` in the project directory.

### 4. Run the Notebook

Open and execute:

```text
Fraud_and_Anomaly_Detection_Pipeline.ipynb
```

## Key Challenges

- Severe class imbalance, with fraudulent transactions representing approximately 0.17% of the dataset.
- Selecting evaluation metrics that better reflect fraud detection performance.
- Comparing multiple classification algorithms using cross-validation.
- Optimizing model hyperparameters while maintaining a reliable evaluation process.

## Limitations & Future Improvements

Potential improvements include:

- Experimenting with different decision thresholds to balance precision and recall.
- Evaluating the model using time-based train-test splitting.
- Investigating the impact of duplicate records on model performance.
- Exploring additional imbalance-handling techniques such as SMOTE.
- Improving model interpretability using SHAP.
- Developing a prediction API using FastAPI.
- Monitoring model performance and data drift in a production-oriented environment.

## Disclaimer

This project is developed for educational and portfolio purposes. The dataset is historical and anonymized, and the resulting model should not be considered a production-ready fraud detection system.
