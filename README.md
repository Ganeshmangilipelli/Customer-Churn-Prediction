# ANN Customer Churn Prediction

An end-to-end Artificial Neural Network (ANN) workflow on `Churn_Modelling.csv` for predicting customer churn, paired with hyperparameter tuning, offline inference checks, a serving script (`app.py`), and a companion salary regression notebook.

## Project Structure

- `app.py` — Application entry point for inference
- `Churn_Modelling.csv` — Customer churn dataset
- `experiments.ipynb` — EDA, preprocessing, and baseline ANN training
- `hyperparametertuningann.ipynb` — Grid search over layers, neurons, and epochs
- `prediction.ipynb` — Notebook-level prediction sanity checks
- `salaryregression.ipynb` — Secondary regression workflow on the same domain data
- `model.h5` — Saved Keras/TensorFlow model
- `scaler.pkl` — Fitted `StandardScaler` artifact
- `onehot_encoder_geo.pkl` — Fitted one-hot encoder for geography
- `label_encoder_gender.pkl` — Fitted label encoder for gender
- `requirements.txt` — Python dependencies

## Pipeline Overview

1. **Preprocessing:** Drop non-feature ID columns, encode `Gender` and `Geography`, and split data into train/test sets before scaling.
2. **Leakage Prevention:** Fit `StandardScaler` strictly on training data (`scaler.pkl`) and only call `transform()` during evaluation and inference.
3. **Training & Tuning:** Build a `Sequential` Keras model (`relu` hidden layers, `sigmoid` output, `adam`, `binary_crossentropy`) and explore architecture/epoch candidates.
4. **Inference:** Load `model.h5`, `scaler.pkl`, `onehot_encoder_geo.pkl`, and `label_encoder_gender.pkl` in the exact training feature order inside `app.py`.

## Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
