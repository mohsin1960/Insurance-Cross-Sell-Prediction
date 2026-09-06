🛡️ Insurance Sell Prediction - MLOps Pipeline

An end-to-end Machine Learning pipeline designed to predict insurance sales behavior. This project implements a modular MLOps architecture, ensuring a clean separation between data ingestion, preprocessing, model training, and evaluation.

🚀 Project Overview

The goal of this project is to predict whether a customer will purchase insurance based on their demographic and behavioral data. The pipeline handles real-world data challenges such as class imbalance (using SMOTE) and data outliers (using IQR).

✨ Key Features


- Modular Architecture: Each stage of the ML lifecycle is encapsulated in its own class.
- Centralized Configuration: Model hyperparameters and file paths are managed via config.yaml.
- Robust Preprocessing:
  - Automated handling of missing values (Imputation).
  - Currency cleaning and type casting.
  - Outlier removal using the Interquartile Range (IQR) method.
- Imbalance Handling: Integrated SMOTE (Synthetic Minority Over-sampling Technique) to handle skewed target classes.
- Pipeline Serialization: Saves the entire preprocessing and model chain as a single .pkl file for easy deployment.


---

<img width="519" height="315" alt="image" src="https://github.com/user-attachments/assets/d908c695-37a7-4be4-bb8a-6ab39881f1e1" />


---

⚙️ Workflow Execution Flow

The pipeline is executed via main.py in the following sequence:

main.py $\rightarrow$ Ingest $\rightarrow$ Clean $\rightarrow$ Train $\rightarrow$ Predict

1. Ingestion: Loads raw CSV data based on paths defined in config.yaml.
2. Cleaning: Performs feature dropping, currency normalization, median filling for ages, and IQR-based outlier removal.
3. Training:
   - Builds a ColumnTransformer for Scaling and One-Hot Encoding.
   - Applies SMOTE to balance classes.
   - Fits the selected ML model.
   - Exports the finalized pipeline to models/model.pkl.
4. Prediction: Loads the saved model and evaluates it against the test set, outputting an Accuracy Score, ROC AUC, and a detailed Classification Report.

---

🛠️ Getting Started

Installation

1. Clone the repository:
git clone https://github.com/your-username/Insurance-Sell-Prediction.git
cd Insurance-Sell-Prediction
2. Create a virtual environment:
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
3. Install dependencies:
pip install -r requirements.txt

Usage

To run the complete pipeline:
python main.py

Configuration

You can change the model or hyperparameters without modifying the code by editing config.yaml:
model:
  name: GradientBoostingClassifier # Options: DecisionTreeClassifier, RandomForestClassifier, etc.
  params:
    max_depth: 5
    n_estimators: 100
  store_path: models/

---

📊 Model Evaluation

The pipeline supports multiple models. Based on testing, the GradientBoostingClassifier typically provides the best trade-off between Accuracy and ROC AUC for this imbalanced dataset.




These goals require balancing:

* Accuracy
* ROC AUC
* Precision
* Recall
* F1-Score

---

# 📈 Model Performance Comparison

| Metric                | 🌳 Decision Tree | 🚀 Gradient Boosting | 🌲 Random Forest | 🏆 Winner        |
| --------------------- | ---------------: | -------------------: | ---------------: | ---------------- |
| **Accuracy**          |       **0.8333** |               0.8306 |           0.6343 | 🌳 Decision Tree |
| **ROC AUC**           |           0.7148 |               0.7201 |       **0.7247** | 🌲 Random Forest |
| **Class 1 Recall**    |             0.56 |                 0.57 |         **0.84** | 🌲 Random Forest |
| **Class 1 Precision** |             0.37 |             **0.37** |             0.23 | 🌳 DT / 🚀 GB    |
| **Class 1 F1-Score**  |         **0.45** |             **0.45** |             0.36 | 🌳 DT / 🚀 GB    |

---

# 📌 Business Decision Matrix

| Business Objective                 | Recommended Model                     | Reason                                     |
| ---------------------------------- | ------------------------------------- | ------------------------------------------ |
| 🎯 Maximum overall accuracy        | **Decision Tree**                     | Highest accuracy: 83.33%                   |
| ⚖️ Balanced performance            | **Gradient Boosting**                 | Strong accuracy + balanced Class 1 metrics |
| 📈 Find maximum number of buyers   | **Random Forest**                     | Highest buyer recall: 84%                  |
| 💰 Generate more potential leads   | **Random Forest**                     | Minimizes missed buyers                    |
| 🔎 More reliable buyer predictions | **Decision Tree / Gradient Boosting** | Higher precision: 37%                      |
| 📊 Best discrimination / ranking   | **Random Forest**                     | Highest ROC AUC: 0.7247                    |

---

# 💡 Key Business Insight

The results demonstrate an important machine learning principle:

> **The model with the highest accuracy is not necessarily the best model for the business.**

For example:

```text
Decision Tree
Accuracy → 83.33%
Recall   → 56%
```

# DVC & MLflow

This project uses **DVC (Data Version Control)** for dataset/model versioning and **MLflow** for tracking machine-learning experiments, parameters, metrics, and models.

Together, they help make ML workflows **reproducible, collaborative, and easier to manage**.

## 📦 Data Version Control (DVC)

Git is excellent for source code, but it is not ideal for large datasets and binary files. **DVC** keeps large data outside the Git repository while storing lightweight metadata in Git.

### Why DVC?

* Version large datasets and ML models
* Keep Git repositories lightweight
* Track changes to data over time
* Store data in S3, GCS, Azure Blob Storage, or other remote storage
* Reproduce previous data versions
* Collaborate easily with a team

### Installation

```bash
pip install dvc
```

### Initialize DVC

```bash
dvc init
```

### Track Data

```bash
dvc add data
```

This creates DVC metadata files while keeping the actual data out of Git.

### Configure Remote Storage

```bash
dvc remote add -d <remote_name> <remote_storage_path>
```

Example:

```bash
dvc remote add -d myremote s3://mybucket/mydata
```

### Commit DVC Configuration

```bash
git add .dvc/config data.dvc .gitignore
git commit -m "Configure DVC"
```

### Push Data

```bash
dvc push
```

Push the corresponding Git changes as well:

```bash
git push origin main
```

### Pull Data

To download the version of the data referenced by the current Git commit:

```bash
dvc pull
```

> **Note:** DVC can also be used to version ML models in the same way as datasets.

---

## 📊 MLflow

**MLflow** tracks the ML model lifecycle by recording parameters, metrics, artifacts, and models for each training run.

This makes it easier to:

* Reproduce model training
* Compare model versions
* Track parameters and metrics
* Store trained models and artifacts
* Collaborate without losing experiment history
* Identify the best-performing model

### Installation

```bash
pip install mlflow
```

### Basic Tracking Example

Add MLflow tracking to your training script:

```python
import mlflow

with mlflow.start_run():

    # Log parameters
    mlflow.log_param("learning_rate", learning_rate)
    mlflow.log_param("epochs", epochs)

    # Train model
    model.fit(X_train, y_train)

    # Evaluate model
    accuracy = model.score(X_test, y_test)

    # Log metrics
    mlflow.log_metric("accuracy", accuracy)

    # Log model
    mlflow.sklearn.log_model(model, "model")
```

Start the MLflow UI with:

```bash
mlflow ui
```

Then open the displayed local URL in your browser to view and compare runs.

---

## 🔄 DVC + MLflow Workflow

A typical ML workflow can be organized as:

```text
              Git
               │
       ┌───────┴────────┐
       │                │
   Source Code      DVC Metadata
                        │
                        ▼
                 Remote Data
                  (S3/GCS/etc.)
                        │
                        ▼
                  Model Training
                        │
                        ▼
                     MLflow
                        │
              ┌─────────┼─────────┐
              ▼         ▼         ▼
           Params    Metrics    Models
```

### Responsibilities

| Tool               | Purpose                                            |
| ------------------ | -------------------------------------------------- |
| **Git**            | Version source code and configuration              |
| **DVC**            | Version datasets and large ML artifacts            |
| **MLflow**         | Track experiments, parameters, metrics, and models |
| **Remote Storage** | Store large datasets/models                        |

## 🚀 Key Benefits

Using DVC and MLflow together provides:

* **Reproducibility** — recreate training using the same code and data versions.
* **Traceability** — understand which data, parameters, and code produced a model.
* **Collaboration** — share datasets, experiments, and models across teams.
* **Versioning** — maintain history for both data and models.
* **Experiment Tracking** — compare training runs and identify the best model.

## 📝 Summary

**Git + DVC + MLflow** provides a practical foundation for managing ML projects:

```text
Git       → Code & Configuration
DVC       → Data & Large Files
MLflow    → Experiments & Models
Storage   → Large Data & Artifacts
```

Together, these tools help maintain a clean, reproducible, and collaborative machine-learning workflow.


# Makefile

This project uses a **Makefile** to automate common development and MLOps tasks such as environment setup, running the application, starting MLflow, testing, and cleanup.

## 📋 Available Commands

| Command       | Description                                             |
| ------------- | ------------------------------------------------------- |
| `make setup`  | Create the virtual environment and install dependencies |
| `make run`    | Run `main.py` using the project virtual environment     |
| `make mlflow` | Start the MLflow tracking UI                            |
| `make test`   | Run tests using `pytest`                                |
| `make clean`  | Remove Python and pytest cache files                    |
| `make remove` | Delete the virtual environment                          |

## 🛠️ Makefile

### Windows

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

## 🚀 Usage

Run the required command from the project root:

```bash
make setup
```

Run the application:

```bash
make run
```

Start MLflow:

```bash
make mlflow
```

Run tests:

```bash
make test
```

Clean cache files:

```bash
make clean
```

Remove the virtual environment:

```bash
make remove
```

> **Windows Note:** `make` is not included with Windows by default. Install GNU Make or use Git Bash/WSL to run these commands. Alternatively, the commands in the Makefile can be executed directly from PowerShell.

## 🎯 Benefits

Using a Makefile provides:

* **Automation** of repetitive commands
* **Consistency** across development environments
* **Simpler workflows** with short commands
* **Fewer manual errors**
* **Easy project maintenance**


# FastAPI Model Serving

**FastAPI** is a modern, high-performance Python framework for building APIs. In this project, it is used to expose the trained machine learning model through a REST API.

## 📦 Installation

Install FastAPI and Uvicorn:

```bash
pip install fastapi uvicorn
```

## 🚀 API Application

The API is defined in `app.py` and loads the trained model from:

```text
models/model.pkl
```

It provides two endpoints:

| Endpoint   | Method | Description                           |
| ---------- | ------ | ------------------------------------- |
| `/`        | GET    | Health check and model version        |
| `/predict` | POST   | Generate a prediction from input data |

### Input Features

The `/predict` endpoint accepts:

```text
Gender
Age
HasDrivingLicense
RegionID
Switch
PastAccident
AnnualPremium
```

### Example Response

```json
{
  "predicted_class": 1
}
```

## ▶️ Run the API

Start the FastAPI development server:

```bash
uvicorn app:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

You can use the Swagger UI to test the `/predict` endpoint directly from your browser.

## 📁 Project Structure

```text
.
├── app.py
├── models/
│   └── model.pkl
├── requirements.txt
└── ...
```

# Evidently AI Monitoring

[Evidently AI](https://www.evidentlyai.com/) is an open-source tool used in MLOps to **monitor data quality, data drift, target drift, and model performance** over time.

It helps identify changes in incoming data that may affect model accuracy and indicates when **model retraining** may be required.

## Installation

Install Evidently using pip:

```bash
pip install evidently
```

Or install the latest development version:

```bash
pip install evidently @ git+https://github.com/evidentlyai/evidently.git
```

## Run Monitoring

Run the `monitor.ipynb` notebook to compare reference/test data and generate monitoring reports.

The monitoring process:

```text
Training Data ──┐
                ├──> Evidently ──> Drift & Quality Report
Test Data ──────┤
                │
Production Data ┘
```

The notebook:

* Loads the trained model.
* Loads training, test, and production data.
* Cleans the data using the project `Cleaner`.
* Generates model predictions.
* Configures numerical and categorical features using `ColumnMapping`.
* Detects **data drift**.
* Checks **data quality**.
* Detects **target/prediction drift**.
* Saves the monitoring report as `test_drift.html`.

## Monitoring Report

The generated HTML report provides visual insights into changes in the data and helps identify potential problems in production.

For production monitoring, the script should be run regularly on newly collected production data.

## Why Evidently?

Evidently helps us answer:

* Has the incoming data changed?
* Are there data-quality problems?
* Has the target or prediction distribution changed?
* Is the model still performing reliably?
* Should the model be retrained?

## MLOps Workflow

```text
Data → Cleaning → Training → Model
                         ↓
                    MLflow / DVC
                         ↓
                    Deployment
                         ↓
                  Production Data
                         ↓
                    Evidently
                         ↓
               Drift / Quality Check
                         ↓
                 Retrain if Needed
```

With Evidently monitoring, the MLOps project can continuously check the health of the data and model after deployment.



Reference: https://towardsdatascience.com/machine-learning-operations-mlops-for-beginners-a5686bfe02b2/
