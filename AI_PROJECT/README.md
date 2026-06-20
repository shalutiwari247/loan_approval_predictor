# Loan Approval Prediction System

A complete machine learning project built to predict loan approvals. The system includes raw data loading, preprocessing pipelines, model training and selection, an interactive Streamlit dashboard, a Python Flask API, and a premium static frontend.

## Project Structure

```text
AI_PROJECT/
│
├── data/
│   ├── train.csv
│   └── test.csv
│
├── notebooks/
│   └── exploration.ipynb
│
├── src/
│   ├── app.py
│   ├── data_loader.py
│   ├── train.py
│   ├── transformers.py
│   ├── predict.py
│   └── test_api.py
│
├── static/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── models/
│   ├── loan_model.pkl
│   └── scaler.pkl
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup and Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Download Datasets**:
   ```bash
   python src/data_loader.py
   ```

3. **Train Models**:
   ```bash
   python src/train.py
   ```

4. **Launch Streamlit Dashboard**:
   ```bash
   streamlit run src/app.py
   ```

5. **Start the API Server**:
   ```bash
   python src/predict.py
   ```

6. **Test the API**:
   ```bash
   python src/test_api.py
   ```
