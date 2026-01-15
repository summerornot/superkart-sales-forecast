# SuperKart Sales Forecasting (End-to-End ML)

End-to-end machine learning system to forecast product-level sales for a multi-store retail chain, including model training, evaluation, and deployment via API and UI.

## Live Demos
- Streamlit App: https://huggingface.co/spaces/Shreyabi/Sales-Prediction
- Prediction API (Docker Space): https://huggingface.co/spaces/Shreyabi/superkart-salesforecast-api

## Problem
Retail teams need accurate sales forecasts to make decisions on inventory planning, shelf allocation, and regional strategy. This project predicts expected sales revenue for a product-store combination using historical data and engineered features.

## Solution Overview
- Feature engineering on product and store attributes
- Trained and tuned Random Forest and XGBoost regression models
- Selected tuned Random Forest for deployment due to strong performance and interpretability
- Deployed backend API and frontend UI on Hugging Face Spaces

## Tech Stack
- Python, Pandas, NumPy
- scikit-learn, XGBoost
- Flask (API)
- Streamlit (UI)
- Hugging Face Spaces (Docker + Streamlit)

## Repository Structure
src/ → model training & evaluation
backend/ → Flask inference API
frontend/ → Streamlit UI
docs/ → screenshots & notes

## Model
- Target: `Product_Store_Sales_Total`
- Final model: Tuned Random Forest Regressor
- Evaluation metrics: R2

## Data
The training dataset is expected at:

data/SuperKart.csv

The file is not committed to the repository. Provide the path via:
```bash
python src/train.py --data_path data/SuperKart.csv

## How to Run (Training)
```bash
pip install -r requirements.txt
python src/train.py --data_path data/SuperKart.csv

Notes

Model artifacts are not committed to GitHub

Deployed models are hosted on Hugging Face


