# Sales Forecasting & Demand Analytics Dashboard

A complete end-to-end sales forecasting and analytics project built using **Python, Machine Learning, and Streamlit**. The project analyzes historical retail sales data, forecasts future sales, detects anomalies, segments products based on demand, and presents the results through an interactive web dashboard.

---

## Features

### Sales Overview
- Total sales by year
- Monthly sales trend
- Region and category filtering

### Forecast Explorer
- Sales forecasting using **XGBoost**
- Forecast by Category or Region
- Forecast horizon selection (1–3 months)
- Model evaluation using:
  - MAE
  - RMSE

### Anomaly Detection
- Weekly sales anomaly detection using **Isolation Forest**
- Highlights high and low anomalies
- Displays anomaly dates and sales values

### Product Demand Segmentation
- K-Means clustering
- PCA visualization
- Demand group classification
- Product sub-category summary

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Streamlit

---

## Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/sales-forecasting.git
```

Move into the project folder:

```bash
cd SalesForecastingDashboard
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

---

## Machine Learning Models

The project evaluates three forecasting models:

- SARIMA
- Prophet
- XGBoost

Based on MAE, RMSE, and MAPE, **XGBoost** achieved the best forecasting performance and was selected for deployment in the dashboard.

---

## Tasks Completed

- Time Series Analysis & Decomposition
- Sales Forecasting using Multiple Models
- Category & Region Level Forecasting
- Sales Anomaly Detection
- Product Demand Segmentation using K-Means
- Interactive Streamlit Dashboard
- Executive Business Report

---

## Dashboard

The dashboard consists of four pages:

1. Sales Overview
2. Forecast Explorer
3. Anomaly Report
4. Product Demand Segments

---