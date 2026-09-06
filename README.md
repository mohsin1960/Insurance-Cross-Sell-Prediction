# 🛡️ Insurance Sell Prediction — MLOps Pipeline

An end-to-end **Machine Learning + MLOps project** designed to predict whether a customer is likely to purchase an insurance policy.

The project implements a modular ML pipeline covering:

* Data ingestion
* Data cleaning and preprocessing
* Outlier handling
* Class imbalance handling with SMOTE
* Model training
* Model evaluation
* Experiment tracking with MLflow
* Dataset and model versioning with DVC
* Model serving with FastAPI
* Data and model monitoring with Evidently AI
* Development automation with Makefile

The goal is to demonstrate how a machine learning model can move from **raw data to production monitoring** using practical MLOps tools.

---

# 🚀 Project Overview

The objective is to predict whether a customer will purchase insurance based on demographic and behavioral information.

The project addresses common real-world machine learning problems such as:

* Missing values
* Categorical variables
* Different numerical feature scales
* Currency-formatted values
* Outliers
* Class imbalance
* Model versioning
* Experiment tracking
* Model deployment
* Data drift and data quality monitoring

The complete workflow is:

```text
                ┌──────────────────┐
                │   Raw Dataset    │
                └────────┬─────────┘
                         │
                         ▼
                ┌──────────────────┐
                │    Ingestion     │
                └────────┬─────────┘
                         │
                         ▼
                ┌──────────────────┐
                │     Cleaning     │
                │  & Preprocessing │
                └────────┬─────────┘
                         │
                         ▼
                ┌──────────────────┐
                │ Model Training   │
                │ + SMOTE          │
                └────────┬─────────┘
                         │
                         ▼
                ┌──────────────────┐
                │ Model Evaluation │
                └────────┬─────────┘
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
         ┌─────────┐           ┌─────────┐
         │ MLflow  │           │   DVC   │
         └────┬────┘           └────┬────┘
              │                     │
              ▼                     ▼
       Experiment & Model      Data & Model
          Tracking              Versioning
              │
              ▼
       ┌──────────────┐
       │   FastAPI    │
       │  Deployment  │
       └──────┬───────┘
              │
              ▼
       ┌──────────────┐
       │ Production   │
       │    Data      │
       └──────┬───────┘
              │
              ▼
       ┌──────────────┐
       │  Evidently   │
       │  Monitoring  │
       └──────┬───────┘
              │
              ▼
       Drift / Quality
          Detection
              │
              ▼
       Retraining if Needed
```

---

# ✨ Key Features

## 🧩 Modular Architecture

Each stage of the machine learning lifecycle is separated into its own class/module.

```text
main.py
   │
   ├── Ingestion
   ├── Cleaning
   ├── Training
   └── Prediction / Evaluation
```

This makes the project easier to maintain, test, and extend.

## ⚙️ Centralized Configuration

Model parameters and file paths are managed through `config.yml`.

This allows model configuration to be changed without modifying the training code.

## 🧹 Robust Data Preprocessing

The cleaning stage handles:

* Missing values
* Currency formatting
* Type conversion
* Unnecessary feature removal
* Median imputation
* Categorical imputation
* Outlier removal using IQR

## ⚖️ Class Imbalance Handling

The project uses **SMOTE (Synthetic Minority Over-sampling Technique)** to increase representation of the minority class during training.

## 🤖 Multiple Machine Learning Models

The pipeline supports:

* Decision Tree
* Random Forest
* Gradient Boosting

The model can be selected from the configuration file.

## 📦 Pipeline Serialization

The preprocessing steps and trained model are stored together as:

```text
models/model.pkl
```

This makes it easier to load the complete trained pipeline during deployment.

## 📊 Experiment Tracking

MLflow records:

* Model parameters
* Accuracy
* ROC AUC
* Precision
* Recall
* Model artifacts
* Experiment runs

## 🗂️ Data Versioning

DVC is used to version datasets and large ML artifacts without storing the actual large files directly in Git.

## 🌐 Model Serving

FastAPI exposes the trained model through a REST API.

## 🔍 Production Monitoring

Evidently AI is used to monitor:

* Data drift
* Data quality
* Target drift
* Prediction-related changes

---

# 🏗️ Project Structure

A typical project structure is:

```text
Insurance-Sell-Prediction/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── production.csv
│
├── models/
│   └── model.pkl
│
├── steps/
│   ├── __init__.py
│   ├── ingest.py
│   ├── clean.py
│   ├── train.py
│   └── predict.py
│
├── tests/
│   └── ...
│
├── dataset.py
├── main.py
├── app.py
├── monitor.ipynb
├── config.yml
├── requirements.txt
├── Makefile
├── dvc.yaml
├── dvc.lock
├── .gitignore
└── README.md
```

---

# ⚙️ Workflow Execution

The complete training pipeline is executed through:

```bash
python main.py
```

The execution flow is:

```text
main.py
   ↓
Ingestion
   ↓
Cleaning
   ↓
Training
   ↓
Save Model
   ↓
Prediction
   ↓
Evaluation
```

---

# 1️⃣ Data Ingestion

The ingestion module loads the training and test datasets based on paths defined in `config.yml`.

Example:

```yaml
data:
  train_path: data/train.csv
  test_path: data/test.csv
```

The ingestion process produces:

```text
train_data
test_data
```

These datasets are then passed to the cleaning stage.

---

# 2️⃣ Data Cleaning

The `Cleaner` class prepares the raw data for machine learning.

The cleaning process includes:

### Removing unnecessary columns

Columns that are not required for modeling are removed.

### Currency normalization

Values such as:

```text
£12,500
```

are converted into:

```text
12500.0
```

### Missing-value handling

Different strategies are used depending on the feature:

```text
Categorical → Most frequent value
Age         → Median
Other fields → Defined default values
```

### Outlier Detection

The project uses the **Interquartile Range (IQR)** method.

```text
IQR = Q3 - Q1

Upper Bound = Q3 + 1.5 × IQR
```

Values above the upper bound are removed.

---

# 3️⃣ Model Training

The training pipeline uses a `ColumnTransformer` to apply different preprocessing strategies to different columns.

```text
                    Input Data
                        │
                        ▼
                ColumnTransformer
                 /       |       \
                /        |        \
               ▼         ▼         ▼
          MinMaxScaler StandardScaler OneHotEncoder
               │         │         │
               └─────────┴─────────┘
                         │
                         ▼
                       SMOTE
                         │
                         ▼
                    ML Model
```

## Numerical Features

### MinMaxScaler

Used for:

```text
AnnualPremium
```

### StandardScaler

Used for:

```text
Age
RegionID
```

## Categorical Features

One-hot encoding is applied to:

```text
Gender
PastAccident
```

Unknown categories are handled using:

```python
OneHotEncoder(handle_unknown="ignore")
```

---

# ⚖️ SMOTE

The training pipeline uses:

**SMOTE — Synthetic Minority Over-sampling Technique**

SMOTE creates synthetic samples for the minority class instead of simply duplicating existing observations.

The objective is to reduce the effect of class imbalance during model training.

```text
Original Data

Class 0 ████████████████████
Class 1 █████

              ↓ SMOTE

Balanced Training Data

Class 0 ████████████████████
Class 1 ████████████████████
```

---

# 🤖 Supported Models

The project supports multiple classifiers:

```text
DecisionTreeClassifier
RandomForestClassifier
GradientBoostingClassifier
```

The selected model is controlled through `config.yml`.

Example:

```yaml
model:
  name: GradientBoostingClassifier

  params:
    max_depth: 5
    n_estimators: 100

  store_path: models/
```

The model can therefore be changed without modifying `train.py`.

---

# 💾 Model Serialization

After training, the entire preprocessing + SMOTE + model pipeline is saved as:

```text
models/model.pkl
```

The saved object contains the complete prediction pipeline.

```text
Raw Input
   ↓
Preprocessing
   ↓
SMOTE pipeline components
   ↓
Trained Model
   ↓
Prediction
```

This allows the same preprocessing logic to be used during deployment.

---

# 📊 Model Evaluation

The trained model is evaluated using:

* Accuracy
* ROC AUC
* Precision
* Recall
* F1-Score
* Classification Report

Example:

```text
Accuracy Score: 0.8333
ROC AUC Score: 0.7247
```

The classification report provides detailed performance for each class.

---

# 📈 Model Performance Comparison

| Metric                | 🌳 Decision Tree | 🚀 Gradient Boosting | 🌲 Random Forest | 🏆 Winner        |
| --------------------- | ---------------: | -------------------: | ---------------: | ---------------- |
| **Accuracy**          |       **0.8333** |               0.8306 |           0.6343 | 🌳 Decision Tree |
| **ROC AUC**           |           0.7148 |               0.7201 |       **0.7247** | 🌲 Random Forest |
| **Class 1 Recall**    |             0.56 |                 0.57 |         **0.84** | 🌲 Random Forest |
| **Class 1 Precision** |         **0.37** |             **0.37** |             0.23 | 🌳 DT / 🚀 GB    |
| **Class 1 F1-Score**  |         **0.45** |             **0.45** |             0.36 | 🌳 DT / 🚀 GB    |

---

# 📌 Business Decision Matrix

| Business Objective                 | Recommended Model                     | Reason                                       |
| ---------------------------------- | ------------------------------------- | -------------------------------------------- |
| 🎯 Maximum overall accuracy        | **Decision Tree**                     | Highest accuracy: 83.33%                     |
| ⚖️ Balanced performance            | **Gradient Boosting**                 | Strong accuracy and balanced Class 1 metrics |
| 📈 Find maximum number of buyers   | **Random Forest**                     | Highest buyer recall: 84%                    |
| 💰 Generate more potential leads   | **Random Forest**                     | Minimizes missed buyers                      |
| 🔎 More reliable buyer predictions | **Decision Tree / Gradient Boosting** | Higher precision: 37%                        |
| 📊 Best discrimination / ranking   | **Random Forest**                     | Highest ROC AUC: 0.7247                      |

---

# 💡 Key Business Insight

The model with the highest accuracy is **not necessarily the best model for the business**.

For example:

```text
Decision Tree

Accuracy → 83.33%
Recall   → 56%
```

While:

```text
Random Forest

Accuracy → 63.43%
Recall   → 84%
```

If the business goal is to **identify as many potential insurance buyers as possible**, recall may be more important than overall accuracy.

Therefore, model selection should depend on the actual business objective rather than a single metric.

---

# 🗂️ DVC — Data Version Control

The project uses **DVC (Data Version Control)** to version datasets and large ML artifacts.

Git is used for source code and configuration, while DVC manages large data files.

## Why DVC?

DVC helps with:

* Dataset versioning
* Model versioning
* Reproducibility
* Collaboration
* Tracking data changes
* Remote data storage

Supported remote storage can include:

```text
AWS S3
Google Cloud Storage
Azure Blob Storage
Local Storage
```

---

## 📦 Install DVC

```bash
pip install dvc
```

For AWS S3:

```bash
pip install "dvc[s3]"
```

---

## Initialize DVC

```bash
dvc init
```

---

## Track Dataset

```bash
dvc add data/
```

For a specific file:

```bash
dvc add data/train.csv
```

DVC creates metadata files that Git can track while the actual dataset remains outside normal Git version control.

---

## Configure Remote Storage

Example:

```bash
dvc remote add -d myremote s3://mybucket/mydata
```

Check configured remotes:

```bash
dvc remote list
```

---

## Push Data

```bash
dvc push
```

Then push the corresponding Git metadata:

```bash
git push origin main
```

---

## Pull Data

To retrieve the dataset associated with the current Git version:

```bash
dvc pull
```

---

## Version Data

```bash
dvc add data/
git add .
git commit -m "Update dataset"
git push origin main
dvc push
```

Restore an older version:

```bash
git checkout <commit>
dvc checkout
```

---

# 📊 MLflow

**MLflow** is used for experiment tracking and model management.

It records information about each training run, including:

* Parameters
* Metrics
* Tags
* Model artifacts
* Trained models

This makes it easier to compare experiments and identify better-performing models.

---

## 📦 Install MLflow

```bash
pip install mlflow
```

---

## MLflow Tracking

A typical MLflow run looks like:

```python
import mlflow

with mlflow.start_run():

    mlflow.log_param("learning_rate", learning_rate)

    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    mlflow.log_metric("accuracy", accuracy)

    mlflow.sklearn.log_model(model, "model")
```

---

## Start MLflow UI

```bash
mlflow ui
```

Then open the local URL displayed by MLflow in your browser.

The MLflow UI can be used to compare:

```text
Runs
 ↓
Parameters
 ↓
Metrics
 ↓
Artifacts
 ↓
Models
```

---

# 🔄 DVC + MLflow

DVC and MLflow solve different problems and work well together.

```text
             Git
              │
       Source Code
       Configuration
              │
              ▼
             DVC
              │
        Dataset Version
              │
              ▼
        Model Training
              │
              ▼
           MLflow
       ┌──────┼──────┐
       ▼      ▼      ▼
    Params  Metrics Model
              │
              ▼
          Deployment
```

## Responsibilities

| Tool               | Responsibility                    |
| ------------------ | --------------------------------- |
| **Git**            | Source code and configuration     |
| **DVC**            | Dataset and large-file versioning |
| **MLflow**         | Experiment and model tracking     |
| **Remote Storage** | Large datasets and artifacts      |
| **FastAPI**        | Model serving                     |
| **Evidently**      | Production monitoring             |

---

# 🌐 FastAPI Model Serving

The trained model is exposed through a REST API using **FastAPI**.

The API loads:

```text
models/model.pkl
```

and provides prediction functionality.

---

## 📦 Install FastAPI

```bash
pip install fastapi uvicorn
```

---

## API Endpoints

| Endpoint   | Method | Purpose             |
| ---------- | ------ | ------------------- |
| `/`        | GET    | Health check        |
| `/predict` | POST   | Generate prediction |

---

# 🏥 Health Check

Send a GET request to:

```text
/
```

Example response:

```json
{
  "health_check": "OK",
  "model_version": 1
}
```

---

# 🔮 Prediction Endpoint

The `/predict` endpoint accepts the following features:

```text
Gender
Age
HasDrivingLicense
RegionID
Switch
PastAccident
AnnualPremium
```

Example request:

```json
{
  "Gender": "Male",
  "Age": 35,
  "HasDrivingLicense": 1,
  "RegionID": 28,
  "Switch": 0,
  "PastAccident": "No",
  "AnnualPremium": 35000
}
```

Example response:

```json
{
  "predicted_class": 1
}
```

Where:

```text
0 → Customer is predicted not to purchase
1 → Customer is predicted to purchase
```

---

# ▶️ Run FastAPI

Start the development server:

```bash
uvicorn app:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

Swagger allows the `/predict` endpoint to be tested directly from the browser.

---

# 🔍 Evidently AI Monitoring

**Evidently AI** is used to monitor the deployed machine learning system.

It helps identify:

* Data drift
* Data quality problems
* Target drift
* Prediction distribution changes
* Potential model degradation

---

# 📦 Install Evidently

```bash
pip install evidently
```

Or install the latest development version:

```bash
pip install evidently @ git+https://github.com/evidentlyai/evidently.git
```

---

# 📊 Monitoring Workflow

The monitoring notebook is:

```text
monitor.ipynb
```

The process is:

```text
Training Data
      │
      │ Reference
      ▼
┌─────────────────┐
│    Evidently    │
│    Monitoring   │
└────────┬────────┘
         │
         │ Compare
         ▼
   Current Data
         │
         ▼
 Drift / Quality
     Analysis
```

The monitoring process:

1. Loads the trained model.
2. Loads training, test, and production data.
3. Cleans the datasets.
4. Generates predictions.
5. Defines numerical and categorical features.
6. Configures Evidently `ColumnMapping`.
7. Detects data drift.
8. Checks data quality.
9. Checks target/prediction drift.
10. Generates an HTML monitoring report.

---

# 📋 Monitoring Data

The notebook uses:

```text
data/train.csv
data/test.csv
data/production.csv
```

Typically:

```text
Training Data → Reference / Baseline
Test Data     → Current Comparison
Production    → Real-world Monitoring Data
```

For ongoing production monitoring, newly collected production data should be compared against an appropriate reference dataset.

---

# 📄 Monitoring Report

The report is saved as:

```text
test_drift.html
```

Open the HTML file in a browser to inspect:

```text
Data Drift
Data Quality
Target Drift
Feature Distributions
Prediction Distributions
```

---

# 🔁 Production Monitoring

A typical production monitoring cycle is:

```text
Production Data
       ↓
Evidently
       ↓
Data Quality Check
       ↓
Data Drift Check
       ↓
Target / Prediction Drift
       ↓
Is there a significant change?
       │
    ┌──┴──┐
   NO     YES
   │       │
   ▼       ▼
Continue  Investigate
          │
          ▼
       Retraining
          │
          ▼
      New Model
```

Monitoring should be executed regularly as new production data becomes available.

---

# 🛠️ Makefile

The project uses a `Makefile` to automate common development and MLOps tasks.

## Available Commands

| Command       | Description                                         |
| ------------- | --------------------------------------------------- |
| `make setup`  | Create virtual environment and install dependencies |
| `make run`    | Run the ML pipeline                                 |
| `make mlflow` | Start MLflow UI                                     |
| `make test`   | Run tests using pytest                              |
| `make clean`  | Remove cache files                                  |
| `make remove` | Remove virtual environment                          |

---

# 🪟 Windows Makefile

```makefile
python = venv/Scripts/python
pip = venv/Scripts/pip

setup:
	python -m venv venv
	$(python) -m pip install --upgrade pip
	$(pip) install -r requirements.txt

run:
	$(python) main.py

mlflow:
	venv/Scripts/mlflow ui

test:
	$(python) -m pytest

clean:
	@if exist steps\__pycache__ (rmdir /s /q steps\__pycache__)
	@if exist __pycache__ (rmdir /s /q __pycache__)
	@if exist .pytest_cache (rmdir /s /q .pytest_cache)
	@if exist tests\__pycache__ (rmdir /s /q tests\__pycache__)

remove:
	@if exist venv (rmdir /s /q venv)
```

---

# 🚀 Getting Started

## 1. Clone the Repository

```bash
git clone https://github.com/your-username/Insurance-Sell-Prediction.git
cd Insurance-Sell-Prediction
```

## 2. Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python -m venv venv
source venv/bin/activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Complete ML Pipeline

```bash
python main.py
```

Or, if using Make:

```bash
make run
```

The pipeline will:

```text
Load Data
   ↓
Clean Data
   ↓
Preprocess Data
   ↓
Balance Classes
   ↓
Train Model
   ↓
Save model.pkl
   ↓
Evaluate Model
```

---

# 📊 Start MLflow

```bash
mlflow ui
```

Or:

```bash
make mlflow
```

Use the MLflow UI to inspect experiments, parameters, metrics, and models.

---

# 🌐 Start the API

```bash
uvicorn app:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

---

# 🔍 Run Monitoring

Open:

```text
monitor.ipynb
```

Run the notebook cells to generate:

```text
test_drift.html
```

---

# 🧪 Run Tests

Using pytest:

```bash
pytest
```

Or:

```bash
make test
```

---

# 🧹 Clean Project Cache

```bash
make clean
```

---

# 🗑️ Remove Virtual Environment

```bash
make remove
```

> **Windows Note:** `make` is not included with Windows by default. GNU Make, Git Bash, or WSL can be used to execute Makefile commands.

---

# 🔧 Configuration

Model configuration is controlled through `config.yml`.

Example:

```yaml
data:
  train_path: data/train.csv
  test_path: data/test.csv

model:
  name: GradientBoostingClassifier

  params:
    max_depth: 5
    n_estimators: 100

  store_path: models/
```

The available models include:

```text
DecisionTreeClassifier
RandomForestClassifier
GradientBoostingClassifier
```

---

# 📦 Main Dependencies

The project uses several Python libraries:

```text
pandas
numpy
scikit-learn
imbalanced-learn
joblib
PyYAML
MLflow
DVC
FastAPI
Uvicorn
Evidently
pytest
```

Install all project dependencies with:

```bash
pip install -r requirements.txt
```

---

# 🧠 MLOps Architecture

The project combines several tools, with each tool having a specific responsibility.

```text
                         ┌──────────────┐
                         │     Git      │
                         │ Code / Config│
                         └──────┬───────┘
                                │
                                ▼
                         ┌──────────────┐
                         │     DVC      │
                         │ Data Version │
                         └──────┬───────┘
                                │
                                ▼
                         ┌──────────────┐
                         │   Training   │
                         │   Pipeline   │
                         └──────┬───────┘
                                │
                         ┌──────┴──────┐
                         ▼             ▼
                    ┌─────────┐   ┌─────────┐
                    │ MLflow  │   │ Model   │
                    │Tracking │   │ .pkl    │
                    └─────────┘   └────┬────┘
                                       │
                                       ▼
                                 ┌──────────┐
                                 │ FastAPI  │
                                 │ Serving  │
                                 └────┬─────┘
                                      │
                                      ▼
                                Production
                                   Data
                                      │
                                      ▼
                                ┌──────────┐
                                │Evidently │
                                │Monitoring│
                                └────┬─────┘
                                     │
                              Drift / Quality
                                     │
                                     ▼
                              Retraining Loop
```

---

# 🎯 MLOps Tool Responsibilities

| Tool                | Purpose                                       |
| ------------------- | --------------------------------------------- |
| 🐙 **Git**          | Source-code and configuration version control |
| 📦 **DVC**          | Dataset and large-file versioning             |
| 📊 **MLflow**       | Experiment and model tracking                 |
| 🤖 **Scikit-learn** | Machine learning models and preprocessing     |
| ⚖️ **SMOTE**        | Class imbalance handling                      |
| 🌐 **FastAPI**      | Model deployment and API serving              |
| 🔍 **Evidently**    | Data and model monitoring                     |
| 🛠️ **Make**        | Development task automation                   |
| 🧪 **Pytest**       | Automated testing                             |

---

# 🔄 Complete MLOps Lifecycle

```text
        ┌───────────────┐
        │     Data      │
        └───────┬───────┘
                │
                ▼
        ┌───────────────┐
        │   Ingestion   │
        └───────┬───────┘
                │
                ▼
        ┌───────────────┐
        │    Cleaning   │
        └───────┬───────┘
                │
                ▼
        ┌───────────────┐
        │    Training   │
        └───────┬───────┘
                │
                ▼
        ┌───────────────┐
        │   Evaluation  │
        └───────┬───────┘
                │
          ┌─────┴─────┐
          ▼           ▼
        MLflow       DVC
          │           │
          └─────┬─────┘
                │
                ▼
        ┌───────────────┐
        │   Deployment  │
        │    FastAPI    │
        └───────┬───────┘
                │
                ▼
        ┌───────────────┐
        │  Production   │
        └───────┬───────┘
                │
                ▼
        ┌───────────────┐
        │   Evidently   │
        │   Monitoring  │
        └───────┬───────┘
                │
                ▼
          Drift Detected?
             /       \
           No         Yes
           │           │
           ▼           ▼
        Continue    Retrain
                       │
                       └──────► New Model
```

---

# 📌 Important Project Concepts

### Data Versioning

DVC answers:

> **Which version of the data was used?**

### Experiment Tracking

MLflow answers:

> **Which parameters and metrics produced this model?**

### Model Serving

FastAPI answers:

> **How can an application request a prediction?**

### Monitoring

Evidently answers:

> **Has production data changed significantly since training?**

### Automation

Makefile answers:

> **How can common project commands be executed consistently?**

---

# 📈 Future Improvements

Possible improvements to this project include:

* Automated CI/CD using GitHub Actions
* Docker containerization
* Kubernetes deployment
* Cloud deployment
* Automated model retraining
* Model registry promotion workflow
* Scheduled Evidently monitoring
* Automated drift alerts
* Feature engineering
* Hyperparameter optimization
* Unit and integration test expansion
* Production database integration
* REST API authentication
* Model performance monitoring using actual production labels

---

# 📝 Conclusion

This project demonstrates a complete practical MLOps workflow for an insurance sales prediction problem.

It combines:

```text
Machine Learning
       +
Data Versioning
       +
Experiment Tracking
       +
Model Deployment
       +
Production Monitoring
       +
Automation
```

The final architecture provides a foundation for building a more reliable and reproducible machine learning system.

```text
Git     → Code & Configuration
DVC     → Data & Large Files
MLflow  → Experiments & Models
FastAPI → Model Serving
Evidently → Monitoring
Make    → Automation
```

Together, these tools create a complete MLOps lifecycle from **data preparation to production monitoring and potential retraining**.

---

# 📚 Reference

Machine Learning Operations (MLOps) for Beginners:

https://towardsdatascience.com/machine-learning-operations-mlops-for-beginners-a5686bfe02b2/
