# FORGE — Industrial Predictive Maintenance

An end-to-end machine learning engineering project for predicting industrial machine failures using operational sensor measurements.

## Project Overview

FORGE is an applied machine learning project that combines predictive modeling, model evaluation, explainability, API development, and monitoring capabilities.

The system predicts machine failure probability from operational measurements and provides a local dashboard for interacting with the prediction API.

### Project Details

- **Dataset:** AI4I 2020 Predictive Maintenance Dataset
- **Task:** Binary Classification
- **Selected Model:** Random Forest
- **Model Version:** `forge-rf-v1`
- **Decision Threshold:** `0.23`
- **Test Dataset Size:** 1,500 records

## Model Performance

Final evaluation results on the held-out test dataset:

| Metric | Score |
|---|---:|
| Average Precision (PR-AUC) | 0.8283 |
| Precision | 65.71% |
| Recall | 90.20% |
| F1-score | 76.03% |
| ROC-AUC | 96.62% |

### Confusion Matrix

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 1425 | 24 |
| Actual Failure | 5 | 46 |

The decision threshold was selected using validation data. The held-out test set was not used for model training or threshold tuning.

## Input Features

The model uses six operational features:

1. Air temperature (K)
2. Process temperature (K)
3. Rotational speed (rpm)
4. Torque (Nm)
5. Tool wear (min)
6. Machine Type (L, M, H)

## Technology Stack

### Machine Learning & Backend
- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- FastAPI
- Uvicorn
- Joblib

### Explainability & Analysis
- SHAP
- Matplotlib
- Seaborn

### Frontend
- React
- TypeScript
- Vite
- Tailwind CSS

## Core Engineering Components

### 1. Predictive Modeling
- Logistic Regression baseline
- Random Forest modeling
- XGBoost modeling
- Class imbalance analysis
- Validation-based threshold optimization
- Final held-out test evaluation

### 2. Model Explainability
- Global SHAP analysis
- Local prediction explanations
- Feature importance analysis

### 3. Model Evaluation
- Precision, Recall, F1-score
- PR-AUC and ROC-AUC
- Confusion matrix analysis
- False positive and false negative investigation
- Failure-mode analysis
- Robustness and sensor sensitivity analysis

### 4. API Development
- FastAPI prediction service
- Input validation
- Failure probability estimation
- Threshold-based classification
- Prediction ID generation
- Prediction logging

### 5. Monitoring
- Prediction logging
- Reference-data-based drift analysis
- Batch-level monitoring reports
- Prediction outcome and performance monitoring components

## System Architecture

```text
React Frontend
      |
      v
FastAPI Backend
      |
      v
Input Validation
      |
      v
Feature Preprocessor
      |
      v
Random Forest Model
      |
      v
Failure Probability
      |
      v
Threshold-based Prediction
      |
      v
Prediction Logging
```

## Project Structure

```text
FORGE/
├── artifacts/
│   ├── models/
│   └── preprocessors/
├── configs/
├── docs/
├── frontend/
├── reports/
│   ├── calibration/
│   ├── error_analysis/
│   ├── experiments/
│   ├── explainability/
│   ├── figures/
│   ├── monitoring/
│   └── robustness/
├── scripts/
├── src/
│   ├── api/
│   ├── features/
│   ├── models/
│   └── monitoring/
├── case_study/
│   └── plots/
├── requirements.txt
└── README.md
```

## Installation & Setup

### Prerequisites
- Python 3.13
- Node.js
- npm

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd FORGE
```

### 2. Create Python Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Python Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Install Frontend Dependencies

```powershell
cd frontend
npm install
```

## Running the Application

Run the backend and frontend in separate terminals.

### Backend

From the project root:

```powershell
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Backend URL: `http://127.0.0.1:8000`

API Documentation: `http://127.0.0.1:8000/docs`

Health Check: `http://127.0.0.1:8000/health`

### Frontend

From the `frontend` directory:

```powershell
npm run dev
```

Frontend URL: `http://localhost:5173`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | API health check |
| POST | `/predict` | Machine failure prediction |

### Example Prediction Request

```json
{
  "Air temperature [K]": 300.0,
  "Process temperature [K]": 310.0,
  "Rotational speed [rpm]": 1500,
  "Torque [Nm]": 40.0,
  "Tool wear [min]": 100,
  "Type": "M"
}
```

## Frontend Commands

Run from the `frontend` directory.

| Command | Description |
|---|---|
| `npm run dev` | Start development server |
| `npm run build` | Type-check and build frontend |
| `npm run typecheck` | Run TypeScript checks |
| `npm run preview` | Preview production build |

## Engineering Documentation

Technical documentation and analysis are available in the `docs/` directory.

Topics include:

- Exploratory Data Analysis
- Modeling Protocol
- Model Selection
- Threshold Optimization
- Probability Calibration
- SHAP Explainability
- Error Analysis
- Robustness Analysis

Visual reports and case-study plots are available in the `reports/` and `case_study/plots/` directories.

## Limitations

- The AI4I 2020 dataset is synthetic and does not represent live industrial production data.
- Measurements are manually supplied; the system has no physical sensor or IoT connection.
- Monitoring is based on stored reference data and prediction batches, not continuous live telemetry.
- The application is a local engineering prototype, not a production-certified industrial system.

## Project Objective

FORGE demonstrates an applied machine learning engineering workflow covering data analysis, model development, evaluation, explainability, API integration, and monitoring.