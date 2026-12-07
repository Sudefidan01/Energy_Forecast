# ⚡ Smart Energy Consumption Forecasting (ML + FastAPI)

Course project for **Advanced Computer Programming**.
An end-to-end Python project that prepares an energy consumption dataset, trains and compares four regression models,
saves the best one, and serves it through a **FastAPI REST API** with a simple HTML management panel.

## What It Does
1. **Data preparation** (`model_train.py`)
   - Combines date and time columns into a single datetime
   - Extracts time features: `Hour`, `DayOfWeek`, `DayOfMonth`
   - Plots the raw consumption time series
   - Saves the processed data to `processed_consumption_data.csv`
2. **Model training and comparison** (`model_train.py`)
   - Models: Linear Regression, Decision Tree, K-Nearest Neighbors (k=5), Random Forest
   - 70/30 train/test split, evaluated with **MAE** and **R²**
   - The model with the lowest MAE is saved as `best_consumption_model.pkl` (joblib)
   - Plots: actual vs. predicted values and error (residual) distribution per model
3. **REST API** (`app.py`, FastAPI)
   - CRUD endpoints for consumption records + a prediction endpoint
   - Input validation with Pydantic (e.g. hour 0–23, day of week 0–6)
4. **Web panel** (`index.html`)
   - Predict consumption, list / add / update / delete records through the API

## Results
| Model | MAE | R² |
|---|---|---|
| Linear Regression | 2.43 | 0.18 |
| Decision Tree | 1.05 | 0.51 |
| K-Nearest Neighbors | 1.12 | 0.61 |
| **Random Forest** | **0.95** | **0.63** |

Random Forest performed best, because consumption depends on time in a non-linear way
(e.g. peaks at certain hours), which a single straight line (Linear Regression) cannot capture.
*(Values computed on the processed dataset in this repository; re-running the script may give slightly different numbers.)*

## API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| GET | `/records` | List all records |
| GET | `/records/{id}` | Get one record |
| POST | `/records` | Add a record |
| PUT | `/records/{id}` | Update a record |
| DELETE | `/records/{id}` | Delete a record |
| POST | `/predict_consumption` | Predict consumption from `Hour`, `DayOfWeek`, `DayOfMonth` |

Interactive API documentation is available at `http://127.0.0.1:8000/docs` while the server is running.

## Tech Stack
Python · Pandas · NumPy · scikit-learn · Matplotlib · joblib · FastAPI · Pydantic · Uvicorn · HTML/JavaScript

## Dataset
[Energy Consumption Time Series Dataset (Kaggle)](https://www.kaggle.com/datasets/vitthalmadane/energy-consumption-time-series-dataset)
Download it and save it as `dataset.csv` inside `EnergyForecastProject/EnergyForecastProject/` to re-train the models.

## How to Run
```bash
cd EnergyForecastProject/EnergyForecastProject
pip install -r ../../requirements.txt

# 1) (Optional) re-train the models – requires dataset.csv
python model_train.py

# 2) Start the API
uvicorn app:app --reload
```
Then open `index.html` in a browser, or go to `http://127.0.0.1:8000/docs`.

## Limitations & Future Work
- Uses a random train/test split; a time-based split (train on past, test on future) would be more realistic for forecasting
- Only calendar features are used; adding lag features (previous hours' consumption), month/season or weather data should improve accuracy
- Add RMSE and hyperparameter tuning (e.g. GridSearchCV)
- Try gradient boosting (XGBoost) or LSTM models
- Store records in a database instead of a CSV file

## What I Learned
- Turning raw timestamps into features a model can use
- Comparing models with proper metrics and choosing the best one
- Saving a trained model and serving it through a REST API
- Building CRUD endpoints with validation in FastAPI
