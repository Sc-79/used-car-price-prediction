
# Used Car Price Prediction

## Project Overview

A Machine Learning project that predicts the
selling price of used cars using Random Forest
Regression.

## Algorithm

- Random Forest Regressor
- Decision Tree Regressor
- RandomizedSearchCV

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- FastAPI
- Joblib

## Dataset

Vehicle Dataset from CarDekho (Kaggle)

https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

## Project Workflow

1. Dataset Collection
2. Exploratory Data Analysis
3. Data Cleaning
4. Feature Engineering
5. Data Preprocessing
6. Model Training
7. Model Evaluation
8. Hyperparameter Tuning
9. FastAPI Prediction API

## Model Evaluation

Evaluation metrics:

- MAE
- RMSE
- R2 Score

Add your actual evaluation results here
after running the model.

## Run Locally

Install dependencies:

pip install -r requirements.txt

Run the API:

uvicorn app.main:app --reload

Open API documentation:

http://127.0.0.1:8000/docs

## API Endpoint

POST /predict

Predicts the estimated selling price
based on car specifications.

## Author

Your Name
