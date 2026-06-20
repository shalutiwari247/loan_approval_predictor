import os
import sys
import json
import time
import types
import urllib.request
import pandas as pd
import numpy as np
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import requests
from flask import Flask, request as flask_request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, roc_curve, roc_auc_score
)
from imblearn.over_sampling import SMOTE

# =====================================================================
# 1. DATA LOADER COMPONENT (originally data_loader.py)
# =====================================================================

def download_data():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    urls = {
        'train.csv': 'https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/train.csv',
        'test.csv': 'https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/test.csv'
    }
    
    for filename, url in urls.items():
        filepath = os.path.join(data_dir, filename)
        print(f"Downloading {filename} from {url}...")
        try:
            urllib.request.urlretrieve(url, filepath)
            print(f"Successfully downloaded and saved to {filepath}")
        except Exception as e:
            print(f"Error downloading {filename}: {e}")

# =====================================================================
# 2. DATA TRANSFORMER COMPONENT (originally transformers.py)
# =====================================================================

class LoanDataTransformer:
    def __init__(self, drop_cols=None):
        if drop_cols is None:
            self.drop_cols = ['monthly_income']
        else:
            self.drop_cols = list(drop_cols)
            
        self.scaler = StandardScaler()
        self.ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        
        # Storage for imputation values
        self.impute_values = {}
        
        # Alphanumeric grade_subgrade map (A1=1, A2=2, ..., G5=35)
        grades = []
        for letter in ['A', 'B', 'C', 'D', 'E', 'F', 'G']:
            for num in ['1', '2', '3', '4', '5']:
                grades.append(f"{letter}{num}")
        self.grade_map = {g: idx + 1 for idx, g in enumerate(grades)}
        
        # Column classifications
        self.numeric_cols_all = [
            'age', 'annual_income', 'debt_to_income_ratio', 'credit_score', 
            'loan_amount', 'interest_rate', 'loan_term', 'installment', 
            'num_of_open_accounts', 'total_credit_limit', 'current_balance', 
            'delinquency_history', 'public_records', 'num_of_delinquencies'
        ]
        self.ohe_cols_all = [
            'gender', 'marital_status', 'education_level', 'employment_status', 'loan_purpose'
        ]
        self.ordinal_cols_all = ['grade_subgrade']
        
        # Active columns, set during fit
        self.numeric_cols = []
        self.ohe_cols = []
        self.ordinal_cols = []
        self.feature_cols = None

    def _initialize_columns(self, columns):
        self.numeric_cols = [c for c in self.numeric_cols_all if c in columns and c not in self.drop_cols]
        self.ohe_cols = [c for c in self.ohe_cols_all if c in columns and c not in self.drop_cols]
        self.ordinal_cols = [c for c in self.ordinal_cols_all if c in columns and c not in self.drop_cols]

    def fit(self, X, y=None):
        # 1. Initialize active columns
        self._initialize_columns(X.columns)
        
        # 2. Learn Imputation values
        for col in self.numeric_cols:
            self.impute_values[col] = X[col].median()
            
        for col in self.ohe_cols + self.ordinal_cols:
            if not X[col].mode().empty:
                self.impute_values[col] = X[col].mode()[0]
            else:
                self.impute_values[col] = "Other"

        # 3. Impute and transform columns
        X_imputed = self._impute(X)
        
        # Fit OHE
        if self.ohe_cols:
            self.ohe.fit(X_imputed[self.ohe_cols])
            
        # Fit Scaler on numerical and ordinal columns
        X_encoded = self._encode_and_align(X_imputed)
        
        scale_cols = self.numeric_cols + self.ordinal_cols
        if scale_cols:
            self.scaler.fit(X_encoded[scale_cols])
            
        return self

    def _impute(self, X):
        X_copy = X.copy()
        for col, val in self.impute_values.items():
            if col in X_copy.columns:
                X_copy[col] = X_copy[col].fillna(val)
        return X_copy

    def _encode_and_align(self, X):
        X_copy = X.copy()
        
        # Ordinal Encoding for grade_subgrade
        if 'grade_subgrade' in self.ordinal_cols and 'grade_subgrade' in X_copy.columns:
            X_copy['grade_subgrade'] = X_copy['grade_subgrade'].map(self.grade_map).fillna(13).astype(int)
            
        # One-Hot Encoding
        if self.ohe_cols:
            ohe_features = self.ohe.transform(X_copy[self.ohe_cols])
            ohe_feature_names = self.ohe.get_feature_names_out(self.ohe_cols)
            ohe_df = pd.DataFrame(ohe_features, columns=ohe_feature_names, index=X_copy.index)
            
            # Drop original OHE columns and join OHE features
            X_copy = X_copy.drop(columns=self.ohe_cols)
            X_copy = pd.concat([X_copy, ohe_df], axis=1)
            
        # Drop columns in drop_cols if they are present
        cols_to_drop = [c for c in self.drop_cols if c in X_copy.columns]
        if cols_to_drop:
            X_copy = X_copy.drop(columns=cols_to_drop)
            
        return X_copy

    def transform(self, X):
        # 1. Imputation
        X_imputed = self._impute(X)
        
        # 2. Encoding
        X_encoded = self._encode_and_align(X_imputed)
        
        # 3. Scaling
        scale_cols = self.numeric_cols + self.ordinal_cols
        if scale_cols:
            # For columns missing in scaler fit but present in scale_cols, fill with 0
            for col in scale_cols:
                if col not in X_encoded.columns:
                    X_encoded[col] = 0
            X_encoded[scale_cols] = self.scaler.transform(X_encoded[scale_cols])
            
        # 4. Column ordering alignment
        if self.feature_cols is None:
            self.feature_cols = list(X_encoded.columns)
        else:
            for col in self.feature_cols:
                if col not in X_encoded.columns:
                    X_encoded[col] = 0.0
            X_encoded = X_encoded[self.feature_cols]
            
        return X_encoded

    def fit_transform_balance(self, X, y, balance_method='SMOTE'):
        """
        Fits on the training data, transforms it, and performs balancing.
        Only used for training set.
        """
        # Fit and Transform Features
        self.fit(X)
        X_trans = self.transform(X)
        
        y_encoded = y.astype(int).values
        
        if balance_method == 'SMOTE':
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X_trans, y_encoded)
            X_resampled_df = pd.DataFrame(X_resampled, columns=X_trans.columns)
            return X_resampled_df, y_resampled
        else:
            return X_trans, y_encoded

    def save(self, filepath_dir):
        os.makedirs(filepath_dir, exist_ok=True)
        joblib.dump(self, os.path.join(filepath_dir, 'scaler.pkl'))
        print(f"Transformer successfully saved to {filepath_dir}")

    @staticmethod
    def load(filepath_dir):
        path = os.path.join(filepath_dir, 'scaler.pkl')
        if not os.path.exists(path):
            raise FileNotFoundError(f"Transformer not found at {path}")
        return joblib.load(path)

# =====================================================================
# BACKWARD COMPATIBILITY SYSLINK FOR LOADINGS
# =====================================================================

# Alias transformers module for joblib unpickling backwards compatibility
transformers_mock = types.ModuleType('transformers')
sys.modules['transformers'] = transformers_mock
transformers_mock.LoanDataTransformer = LoanDataTransformer

# =====================================================================
# 3. TRAINING ENGINE COMPONENT (originally train.py)
# =====================================================================

def train_and_evaluate(balance_method='SMOTE', drop_cols=None):
    if drop_cols is None:
        drop_cols = ['monthly_income']
        
    # 1. Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'loan_dataset_20000.csv')
    models_dir = os.path.join(base_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Loan dataset not found at {data_path}.")
        
    # 2. Load dataset
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Split features and target
    X = df.drop(columns=['loan_paid_back'])
    y = df['loan_paid_back']
    
    # 3. Train-test split
    print("Splitting into train and validation sets (80-20)...")
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 4. Preprocessing and balancing
    print(f"Preprocessing data (drop_cols={drop_cols}, balancing={balance_method})...")
    transformer = LoanDataTransformer(drop_cols=drop_cols)
    
    # Apply balancing to train set if using SMOTE
    use_smote = (balance_method == 'SMOTE')
    X_train_res, y_train_res = transformer.fit_transform_balance(
        X_train, y_train, balance_method='SMOTE' if use_smote else 'None'
    )
    
    # Transform validation set
    X_val_trans = transformer.transform(X_val)
    y_val_numeric = y_val.values
    
    # 5. Define models
    cw = 'balanced' if balance_method == 'Class Weight' else None
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=2000, random_state=42, class_weight=cw),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=8, class_weight=cw),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, max_depth=10, class_weight=cw)
    }
    
    best_model_name = None
    best_model = None
    best_f1 = -1
    metrics_summary = {}
    
    print("\nTraining and evaluating models:")
    print("=" * 60)
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_res, y_train_res)
        
        # Predictions
        preds = model.predict(X_val_trans)
        probs = model.predict_proba(X_val_trans)[:, 1]
        
        # Calculate metrics
        acc = accuracy_score(y_val_numeric, preds)
        prec = precision_score(y_val_numeric, preds)
        rec = recall_score(y_val_numeric, preds)
        f1 = f1_score(y_val_numeric, preds)
        auc = roc_auc_score(y_val_numeric, probs)
        cm = confusion_matrix(y_val_numeric, preds)
        
        # Calculate ROC Curve
        fpr, tpr, _ = roc_curve(y_val_numeric, probs)
        
        # Calculate Feature Importances / Coefficients
        feature_names = list(X_train_res.columns)
        if hasattr(model, 'coef_'):
            importances = model.coef_[0].tolist()
        elif hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_.tolist()
        else:
            importances = []
            
        metrics_summary[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1,
            'AUC-ROC': auc,
            'Confusion Matrix': cm.tolist(),
            'ROC_Curve': {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist()
            },
            'Feature_Importance': {
                'features': feature_names,
                'importance': importances
            }
        }
        
        print(f"Results for {name}:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print(f"  AUC-ROC:   {auc:.4f}")
        print(f"  Confusion Matrix:\n{cm}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model
            
    print("=" * 60)
    print(f"\nBest Model: {best_model_name} with F1 Score: {best_f1:.4f}")
    
    # Save best model, its metrics, and transformer
    model_save_path = os.path.join(models_dir, 'loan_model.pkl')
    print(f"Saving model artifacts to {model_save_path}...")
    joblib.dump({
        'model_name': best_model_name,
        'model': best_model,
        'all_metrics': metrics_summary,
        'best_metrics': metrics_summary[best_model_name],
        'drop_cols': drop_cols,
        'balance_method': balance_method
    }, model_save_path)
    
    transformer.save(models_dir)
    print("Training phase completed successfully!")
    return best_model_name, metrics_summary

# =====================================================================
# 4. FLASK API SERVICE COMPONENT (originally predict.py)
# =====================================================================

flask_app = Flask(__name__, 
                  static_folder=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'static'),
                  static_url_path='')

# Global variables for model and transformer in API
api_model_info = None
api_transformer = None

def load_api_artifacts():
    global api_model_info, api_transformer
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'models', 'loan_model.pkl')
    models_dir = os.path.join(base_dir, 'models')
    
    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}. Run training first (--train).")
        return False
        
    try:
        api_model_info = joblib.load(model_path)
        api_transformer = LoanDataTransformer.load(models_dir)
        print("Model and transformer loaded successfully for API.")
        print(f"Using trained model: {api_model_info['model_name']}")
        return True
    except Exception as e:
        print(f"Error loading artifacts: {e}")
        return False

@flask_app.after_request
def add_cors_headers(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

@flask_app.route('/')
def api_index():
    return flask_app.send_static_file('index.html')

def map_legacy_to_modern(data):
    # Check if this is the legacy format (contains capitalized keys like 'ApplicantIncome')
    if 'ApplicantIncome' in data or 'Credit_History' in data:
        # Map legacy to modern 21 features
        app_inc = float(data.get('ApplicantIncome', 50000))
        coapp_inc = float(data.get('CoapplicantIncome', 0))
        annual_income = app_inc + coapp_inc
        
        gender = data.get('Gender', 'Male')
        married = data.get('Married', 'No')
        marital_status = 'Married' if married == 'Yes' else 'Single'
        
        edu = data.get('Education', 'Graduate')
        education_level = "Bachelor's" if edu == 'Graduate' else "High School"
        
        self_emp = data.get('Self_Employed', 'No')
        employment_status = "Self-employed" if self_emp == 'Yes' else "Employed"
        
        loan_amt = float(data.get('LoanAmount', 100))
        # If loan amount is in thousands (typical for the 11-field dataset), scale it to dollars
        if loan_amt < 1000:
            loan_amt = loan_amt * 1000
            
        term = float(data.get('Loan_Amount_Term', 360))
        loan_term = 36 if term <= 36 else 60
        
        credit_hist = float(data.get('Credit_History', 1.0))
        credit_score = 720 if credit_hist == 1.0 else 580
        
        modern_data = {
            'age': 35,
            'gender': gender,
            'marital_status': marital_status,
            'education_level': education_level,
            'annual_income': annual_income,
            'monthly_income': annual_income / 12.0,
            'employment_status': employment_status,
            'debt_to_income_ratio': 0.25,
            'credit_score': credit_score,
            'loan_amount': loan_amt,
            'loan_purpose': 'Debt consolidation',
            'interest_rate': 12.0,
            'loan_term': loan_term,
            'installment': loan_amt / loan_term if loan_term else 350.0,
            'grade_subgrade': 'B1',
            'num_of_open_accounts': 6,
            'total_credit_limit': annual_income * 1.5,
            'current_balance': annual_income * 0.3,
            'delinquency_history': 0,
            'public_records': 0,
            'num_of_delinquencies': 0
        }
        return modern_data
    return data

@flask_app.route('/predict', methods=['POST'])
def api_predict():
    global api_model_info, api_transformer
    
    if api_model_info is None or api_transformer is None:
        if not load_api_artifacts():
            return jsonify({'error': 'Model not trained or artifacts missing. Run training first.'}), 503
            
    try:
        raw_data = flask_request.get_json(force=True)
        data = map_legacy_to_modern(raw_data)
        
        required_fields = [
            'age', 'gender', 'marital_status', 'education_level', 'annual_income', 
            'monthly_income', 'employment_status', 'debt_to_income_ratio', 'credit_score', 
            'loan_amount', 'loan_purpose', 'interest_rate', 'loan_term', 'installment', 
            'grade_subgrade', 'num_of_open_accounts', 'total_credit_limit', 'current_balance', 
            'delinquency_history', 'public_records', 'num_of_delinquencies'
        ]
        
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({'error': f'Missing fields: {", ".join(missing_fields)}'}), 400
            
        input_data = {field: [data[field]] for field in required_fields}
        df_input = pd.DataFrame(input_data)
        
        # Transform features using our scaler/encoder pipeline
        transformed_features = api_transformer.transform(df_input)
        
        # Predict using our saved model
        model = api_model_info['model']
        prediction = model.predict(transformed_features)[0]
        
        # Get probability
        probabilities = model.predict_proba(transformed_features)[0]
        confidence = float(probabilities[prediction]) * 100
        
        approved = int(prediction) == 1
        verdict = "Approved" if approved else "Rejected"
        
        return jsonify({
            'status': 'success',
            'approved': approved,
            'verdict': verdict,
            'confidence': round(confidence, 2),
            'model_name': api_model_info['model_name']
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@flask_app.route('/health', methods=['GET'])
def api_health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': api_model_info is not None,
        'model_name': api_model_info['model_name'] if api_model_info else None
    })

@flask_app.route('/retrain', methods=['POST'])
def api_retrain():
    global api_model_info, api_transformer
    try:
        print("Retraining models requested via API...")
        train_and_evaluate()
        
        # Reload updated model and scalers in memory
        success = load_api_artifacts()
        
        if success:
            return jsonify({
                'status': 'success',
                'model_name': api_model_info['model_name'],
                'best_metrics': api_model_info['best_metrics']
            })
            
        return jsonify({'error': 'Failed to reload artifacts after retraining'}), 500
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

def run_flask_server(port=5000):
    load_api_artifacts()
    print(f"Starting Flask API Server on port {port}...")
    flask_app.run(host='0.0.0.0', port=port, debug=True)

# =====================================================================
# 5. API TEST SUITE COMPONENT (originally test_api.py)
# =====================================================================

def test_prediction_api(port=5000):
    url = f"http://127.0.0.1:{port}/predict"
    
    test_cases = [
        {
            "name": "Applicant A (Good Credit, High Income - Expected Approval)",
            "payload": {
                "Gender": "Male",
                "Married": "Yes",
                "Dependents": "1",
                "Education": "Graduate",
                "Self_Employed": "No",
                "ApplicantIncome": 8000,
                "CoapplicantIncome": 2000,
                "LoanAmount": 150,
                "Loan_Amount_Term": 360,
                "Credit_History": 1.0,
                "Property_Area": "Semiurban"
            }
        },
        {
            "name": "Applicant B (Bad Credit, Low Income - Expected Rejection)",
            "payload": {
                "Gender": "Female",
                "Married": "No",
                "Dependents": "0",
                "Education": "Not Graduate",
                "Self_Employed": "Yes",
                "ApplicantIncome": 2000,
                "CoapplicantIncome": 0,
                "LoanAmount": 300,
                "Loan_Amount_Term": 360,
                "Credit_History": 0.0,
                "Property_Area": "Rural"
            }
        }
    ]
    
    print(f"Sending requests to Flask API at {url}...")
    print("=" * 60)
    
    for case in test_cases:
        print(f"\nTest Case: {case['name']}")
        print("Payload:")
        print(json.dumps(case['payload'], indent=2))
        
        try:
            response = requests.post(url, json=case['payload'])
            print(f"Status Code: {response.status_code}")
            if response.status_code == 200:
                print("Response JSON:")
                print(json.dumps(response.json(), indent=2))
            else:
                print(f"Failed. Error: {response.text}")
        except requests.exceptions.ConnectionError:
            print(f"Error: Could not connect to the API. Make sure the Flask server is running at http://127.0.0.1:{port}")
            break
        except Exception as e:
            print(f"An error occurred: {e}")
            
    print("=" * 60)

# =====================================================================
# 6. STREAMLIT APPLICATION COMPONENT (originally app.py)
# =====================================================================

# Global path definitions used in Streamlit
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(base_dir, 'models', 'loan_model.pkl')
models_dir = os.path.join(base_dir, 'models')
data_path = os.path.join(base_dir, 'data', 'loan_dataset_20000.csv')

# Load Model and Scaler for Streamlit
@st.cache_resource
def load_model_artifacts():
    if not os.path.exists(model_path):
        return None, None
    try:
        model_info = joblib.load(model_path)
        transformer = LoanDataTransformer.load(models_dir)
        return model_info, transformer
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return None, None

# Load dataset for EDA and stats in Streamlit
@st.cache_data
def load_dataset():
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return None

def run_streamlit_app():
    # Page setup
    st.set_page_config(
        page_title="TrustFlow | Loan Approval Prediction System",
        page_icon="🏦",
        layout="wide"
    )
    
    # Custom dark-theme styling and layout fixes
    st.markdown("""
    <style>
        /* Hide Streamlit header/footer and deploy button */
        header {
            visibility: hidden;
            height: 0px !important;
        }
        footer {
            visibility: hidden;
        }
        [data-testid="stHeader"] {
            background: transparent;
            height: 0px;
        }
        
        /* Glow background setup */
        .glow-bg {
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            z-index: -10;
            overflow: hidden;
            background: radial-gradient(circle at 50% 50%, #10141b 0%, #0d1117 100%);
        }
        .circle {
            position: absolute;
            border-radius: 50%;
            filter: blur(120px);
            opacity: 0.12;
        }
        .c1 {
            top: -10%;
            left: -10%;
            width: 500px;
            height: 500px;
            background: #1f6feb;
        }
        .c2 {
            bottom: -10%;
            right: -10%;
            width: 600px;
            height: 600px;
            background: #238636;
        }
        .c3 {
            top: 30%;
            left: 40%;
            width: 400px;
            height: 400px;
            background: #8957e5;
        }
        
        /* Global styles */
        .stApp {
            background: transparent !important;
            color: #c9d1d9 !important;
            font-family: 'Outfit', sans-serif;
        }
        
        /* Titles and text styling */
        h1, h2, h3, h4, h5, h6 {
            color: #58a6ff !important;
            font-weight: 700 !important;
            margin-top: 10px !important;
            margin-bottom: 10px !important;
        }
        
        p, label, span, div {
            color: #c9d1d9;
        }
        
        /* Metric Card styling */
        .kpi-card {
            background: rgba(22, 27, 34, 0.5);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
            backdrop-filter: blur(10px);
            margin-bottom: 10px;
        }
        .kpi-num {
            font-size: 32px;
            font-weight: 700;
            color: #58a6ff;
            margin-bottom: 5px;
        }
        .kpi-lbl {
            font-size: 13px;
            color: #8b949e;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        /* Result Verdict Container styling */
        .verdict-container {
            padding: 30px;
            border-radius: 12px;
            text-align: center;
            margin: 20px 0;
            box-shadow: 0 8px 30px rgba(0,0,0,0.3);
            backdrop-filter: blur(15px);
        }
        .verdict-approved {
            background: rgba(46, 160, 67, 0.15);
            border: 1px solid #2ea043;
            color: #56d364;
        }
        .verdict-rejected {
            background: rgba(248, 81, 73, 0.15);
            border: 1px solid #f85149;
            color: #ff7b72;
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: rgba(13, 17, 23, 0.8) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(10px);
        }
        
        /* Horizontal ruler */
        hr {
            border-color: rgba(255, 255, 255, 0.08) !important;
        }
        
        /* Custom button styling */
        div.stButton > button {
            background: linear-gradient(135deg, #1f6feb 0%, #094cb4 100%) !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 10px 24px !important;
            font-weight: 600 !important;
            box-shadow: 0 4px 15px rgba(31, 111, 235, 0.3) !important;
            transition: all 0.3s ease !important;
            width: 100% !important;
        }
        div.stButton > button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 6px 20px rgba(31, 111, 235, 0.5) !important;
            background: linear-gradient(135deg, #388bfd 0%, #1f6feb 100%) !important;
        }
        
        /* Style select box & number input fields */
        div[data-baseweb="select"] > div {
            background-color: rgba(22, 27, 34, 0.7) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            border-radius: 8px !important;
            color: #c9d1d9 !important;
        }
        
        /* Multiselect pills custom styling */
        div[data-testid="stMultiSelect"] span {
            background-color: rgba(31, 111, 235, 0.25) !important;
            color: #58a6ff !important;
            border: 1px solid rgba(31, 111, 235, 0.35) !important;
        }
        
        /* Style input focus */
        div[data-baseweb="select"] > div:focus-within {
            border-color: #58a6ff !important;
        }
        
        /* Darken numeric inputs */
        input[type="number"] {
            background-color: rgba(22, 27, 34, 0.7) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            border-radius: 8px !important;
            color: #c9d1d9 !important;
        }
        input[type="number"]:focus {
            border-color: #58a6ff !important;
        }
    </style>
    
    <div class="glow-bg">
        <div class="circle c1"></div>
        <div class="circle c2"></div>
        <div class="circle c3"></div>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data & model
    df_data = load_dataset()
    model_info, transformer = load_model_artifacts()
    
    # Initialize session prediction history
    if 'prediction_history' not in st.session_state:
        st.session_state.prediction_history = []
        
    # If no model is trained, auto-train on first load
    if (model_info is None or transformer is None) and df_data is not None:
        st.info("🔄 Running initial model training on the 20,000 dataset. Please wait...")
        train_and_evaluate(balance_method='SMOTE', drop_cols=['monthly_income'])
        # Clear cache and reload
        st.cache_resource.clear()
        model_info, transformer = load_model_artifacts()
        
    # Sidebar: trustflow branding and system metrics
    st.sidebar.markdown("""
    <div style='text-align: center; margin-bottom: 20px;'>
        <h2 style='margin-bottom: 0px; font-weight: 700; color: #58a6ff;'>🏦 TrustFlow</h2>
        <span style='color: #8b949e; font-size: 13px;'>Decision Engine V2.0</span>
    </div>
    """, unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("🟢 System Status")
    st.sidebar.success("Engine Online")
    
    # Display current model stats in sidebar
    if model_info:
        st.sidebar.subheader("🤖 Current Model")
        st.sidebar.info(f"**Best Model**: {model_info['model_name']}")
        metrics = model_info['best_metrics']
        st.sidebar.write(f"- **Accuracy**: {metrics['Accuracy']*100:.2f}%")
        st.sidebar.write(f"- **Precision**: {metrics['Precision']*100:.2f}%")
        st.sidebar.write(f"- **Recall**: {metrics['Recall']*100:.2f}%")
        st.sidebar.write(f"- **F1-Score**: {metrics['F1 Score']*100:.2f}%")
        st.sidebar.write(f"- **Data Balancing**: {model_info.get('balance_method', 'SMOTE')}")
        st.sidebar.write(f"- **Dropped Columns**: {', '.join(model_info.get('drop_cols', []))}")
    else:
        st.sidebar.warning("⚠️ Model not trained.")
        
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style='font-size: 11px; color: #8b949e; text-align: center;'>
        © 2026 TrustFlow Inc. All rights reserved.
    </div>
    """, unsafe_allow_html=True)
    
    # Main Title Area
    st.title("🏦 Loan Approval Prediction System")
    st.markdown("Automated risk analysis and decision platform for applicant underwriting.")
    
    # Tabs Layout
    tab_predictor, tab_dashboard, tab_retrain, tab_history = st.tabs([
        "🎯 Loan Predictor", 
        "📊 Analytics Dashboard", 
        "⚙️ Model Retraining Hub",
        "📜 Prediction History"
    ])
    
    # -----------------
    # TAB 1: PREDICTOR
    # -----------------
    with tab_predictor:
        if model_info is None or transformer is None:
            st.warning("⚠️ Application binaries not loaded. Please train the model in the Retraining tab.")
        else:
            st.subheader("📋 Enter Applicant Profile Details")
            st.write("Complete the details below to generate a real-time risk profile and loan eligibility decision.")
            
            # Determine dropped columns
            dropped = model_info.get('drop_cols', [])
            
            # Build 3 columns for input organization
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("##### 👤 Demographics & Employment")
                gender = st.selectbox("Gender", options=["Male", "Female", "Other"])
                marital_status = st.selectbox("Marital Status", options=["Single", "Married", "Divorced", "Widowed"])
                education_level = st.selectbox("Education Level", options=["High School", "Bachelor's", "Master's", "PhD", "Other"])
                employment_status = st.selectbox("Employment Status", options=["Employed", "Self-employed", "Unemployed", "Retired", "Student"])
                age = st.slider("Applicant Age", min_value=21, max_value=75, value=48)
                
            with col2:
                st.markdown("##### 💰 Financial Profile")
                annual_income = st.number_input("Annual Income ($)", min_value=5000, max_value=1000000, value=45000, step=5000)
                
                # Show monthly income input only if not dropped
                if 'monthly_income' not in dropped:
                    monthly_income = st.number_input("Monthly Income ($)", min_value=400, max_value=100000, value=3750, step=500)
                else:
                    # auto-fill if dropped
                    monthly_income = annual_income / 12.0
                    
                debt_to_income_ratio = st.slider("Debt-to-Income Ratio (DTI)", min_value=0.01, max_value=1.00, value=0.18, step=0.01)
                credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=680)
                total_credit_limit = st.number_input("Total Credit Limit ($)", min_value=5000, max_value=1000000, value=50000, step=5000)
                current_balance = st.number_input("Current Credit Balance ($)", min_value=0, max_value=1000000, value=24000, step=5000)
                num_of_open_accounts = st.slider("Number of Open Accounts", min_value=0, max_value=20, value=5)
                
            with col3:
                st.markdown("##### 📝 Loan Terms & Risk History")
                loan_amount = st.number_input("Requested Loan Amount ($)", min_value=500, max_value=100000, value=15000, step=1000)
                loan_purpose = st.selectbox("Loan Purpose", options=["Debt consolidation", "Car", "Home", "Education", "Business", "Medical", "Vacation", "Other"])
                interest_rate = st.slider("Interest Rate (%)", min_value=3.0, max_value=25.0, value=12.0, step=0.1)
                loan_term = st.selectbox("Loan Term (Months)", options=[36, 60])
                installment = st.number_input("Monthly Installment ($)", min_value=10, max_value=5000, value=450, step=50)
                
                # Generate grade list
                grades = []
                for letter in ['A', 'B', 'C', 'D', 'E', 'F', 'G']:
                    for num in ['1', '2', '3', '4', '5']:
                        grades.append(f"{letter}{num}")
                grade_subgrade = st.selectbox("Grade / Subgrade Rating", options=grades, index=12) # C3 default
                
                delinquency_history = st.slider("Delinquency History (Counts)", min_value=0, max_value=12, value=2)
                public_records = st.selectbox("Public Records Count", options=[0, 1, 2], index=0)
                num_of_delinquencies = st.slider("Number of Delinquencies (Last 2 Years)", min_value=0, max_value=12, value=2)
                
            # Form Submit Predict
            predict_click = st.button("🔮 Run Underwriting Assessment", use_container_width=True)
            
            if predict_click:
                # Prepare payload matching transformers fit order
                input_df = pd.DataFrame({
                    'age': [age],
                    'gender': [gender],
                    'marital_status': [marital_status],
                    'education_level': [education_level],
                    'annual_income': [float(annual_income)],
                    'monthly_income': [float(monthly_income)],
                    'employment_status': [employment_status],
                    'debt_to_income_ratio': [float(debt_to_income_ratio)],
                    'credit_score': [credit_score],
                    'loan_amount': [float(loan_amount)],
                    'loan_purpose': [loan_purpose],
                    'interest_rate': [float(interest_rate)],
                    'loan_term': [loan_term],
                    'installment': [float(installment)],
                    'grade_subgrade': [grade_subgrade],
                    'num_of_open_accounts': [num_of_open_accounts],
                    'total_credit_limit': [float(total_credit_limit)],
                    'current_balance': [float(current_balance)],
                    'delinquency_history': [delinquency_history],
                    'public_records': [public_records],
                    'num_of_delinquencies': [num_of_delinquencies]
                })
                
                # Preprocess features
                try:
                    transformed_data = transformer.transform(input_df)
                    
                    # Predict
                    model = model_info['model']
                    prediction = model.predict(transformed_data)[0]
                    probabilities = model.predict_proba(transformed_data)[0]
                    confidence = float(probabilities[prediction]) * 100
                    
                    # Risk score reasoning
                    risk_factors = []
                    positive_factors = []
                    
                    if credit_score < 600:
                        risk_factors.append("Critical low Credit Score below 600.")
                    elif credit_score > 700:
                        positive_factors.append("Strong Credit Score (>700).")
                        
                    if debt_to_income_ratio > 0.4:
                        risk_factors.append("High Debt-to-Income ratio above 40%.")
                    elif debt_to_income_ratio < 0.2:
                        positive_factors.append("Healthy Debt-to-Income ratio below 20%.")
                        
                    if num_of_delinquencies > 2:
                        risk_factors.append("Recent Delinquencies count (>2) indicates risk.")
                    elif num_of_delinquencies == 0:
                        positive_factors.append("Zero delinquencies in the last 2 years.")
                        
                    if public_records > 0:
                        risk_factors.append("Presence of public records on applicant file.")
                    
                    # Output decision
                    if int(prediction) == 1:
                        st.markdown(f"""
                        <div class="verdict-container verdict-approved">
                            <div class="verdict-title">🎉 LOAN APPLICATION APPROVED</div>
                            <div class="verdict-subtitle">
                                Underwriting engine approves applicant profile. 
                                <strong>Confidence: {confidence:.2f}%</strong> | model: {model_info['model_name']}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        st.balloons()
                    else:
                        st.markdown(f"""
                        <div class="verdict-container verdict-rejected">
                            <div class="verdict-title">❌ LOAN APPLICATION REJECTED</div>
                            <div class="verdict-subtitle">
                                Applicant profile poses high default risk. 
                                <strong>Confidence: {confidence:.2f}%</strong> | model: {model_info['model_name']}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Risk Analysis Columns
                    st.markdown("#### 🔬 Risk Factor Analysis")
                    fact_col1, fact_col2 = st.columns(2)
                    
                    with fact_col1:
                        st.markdown("**🟢 Positive Risk Factors**")
                        if positive_factors:
                            for f in positive_factors:
                                st.write(f"- {f}")
                        else:
                            st.write("- Baseline risk factors are standard.")
                            
                    with fact_col2:
                        st.markdown("**🔴 Negative Risk Factors / Warning Signals**")
                        if risk_factors:
                            for f in risk_factors:
                                st.write(f"- {f}")
                        else:
                            st.write("- No critical warning signals detected.")
                            
                    # Append to prediction history in session state
                    history_entry = {
                        'Timestamp': pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'Age': age,
                        'Annual Income': f"${annual_income:,}",
                        'Credit Score': credit_score,
                        'Loan Amount': f"${loan_amount:,}",
                        'Purpose': loan_purpose,
                        'Decision': "APPROVED" if int(prediction) == 1 else "REJECTED",
                        'Confidence': f"{confidence:.1f}%",
                        'Model': model_info['model_name']
                    }
                    st.session_state.prediction_history.append(history_entry)
                except Exception as e:
                    st.error(f"Error during prediction: {e}")
                    
    # -----------------
    # TAB 2: DASHBOARD
    # -----------------
    with tab_dashboard:
        if df_data is None:
            st.warning("⚠️ Dataset file not found. Place loan_dataset_20000.csv in the data directory.")
        else:
            st.subheader("📊 Dataset Exploratory Analysis")
            st.write("Visualizations and KPI summaries of the 20,000 Kaggle Loan Application dataset.")
            
            # 1. KPIs
            kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
            
            # Calculate stats
            total_records = len(df_data)
            approval_rate = (df_data['loan_paid_back'].sum() / total_records) * 100
            avg_income = df_data['annual_income'].mean()
            avg_loan = df_data['loan_amount'].mean()
            
            with kpi_col1:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-num">{total_records:,}</div>
                    <div class="kpi-lbl">Total Applications</div>
                </div>
                """, unsafe_allow_html=True)
            with kpi_col2:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-num">{approval_rate:.1f}%</div>
                    <div class="kpi-lbl">Approval Rate (Paid Back)</div>
                </div>
                """, unsafe_allow_html=True)
            with kpi_col3:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-num">${avg_income:,.0f}</div>
                    <div class="kpi-lbl">Average Annual Income</div>
                </div>
                """, unsafe_allow_html=True)
            with kpi_col4:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-num">${avg_loan:,.0f}</div>
                    <div class="kpi-lbl">Average Loan Size</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("---")
            
            # 2. Charts Grid
            chart_col1, chart_col2 = st.columns(2)
            
            # Configure plotting styles
            plt.style.use('dark_background')
            sns.set_theme(style='dark')
            
            with chart_col1:
                st.markdown("##### Target Split: Loan Paid Back vs Default")
                fig, ax = plt.subplots(figsize=(6, 4))
                counts = df_data['loan_paid_back'].value_counts()
                ax.pie(counts, labels=["Paid Back (1)", "Default (0)"], autopct='%1.1f%%', colors=['#2ea043', '#f85149'], startangle=90, textprops={'color': 'white'})
                ax.axis('equal')
                fig.patch.set_facecolor('#161b22')
                ax.set_facecolor('#161b22')
                st.pyplot(fig)
                
                st.markdown("##### Approval Rate by Credit Score Range")
                # Bucket credit scores
                df_data['credit_range'] = pd.cut(df_data['credit_score'], bins=[350, 580, 670, 740, 800, 850], labels=['350-580 (Poor)', '581-670 (Fair)', '671-740 (Good)', '741-800 (Very Good)', '801-850 (Excellent)'])
                fig2, ax2 = plt.subplots(figsize=(6, 4))
                sns.barplot(data=df_data, x='credit_range', y='loan_paid_back', errorbar=None, color='#58a6ff', ax=ax2)
                ax2.set_title("Approval Rate (%) by Credit Tier", color='white')
                ax2.set_xlabel("Credit Score Range", color='white')
                ax2.set_ylabel("Approval Rate", color='white')
                plt.xticks(rotation=30, ha='right')
                fig2.patch.set_facecolor('#161b22')
                ax2.set_facecolor('#161b22')
                plt.tight_layout()
                st.pyplot(fig2)
                
            with chart_col2:
                st.markdown("##### Feature Correlation Heatmap")
                numeric_cols = df_data.select_dtypes(include=['int64', 'float64']).columns.tolist()
                if 'monthly_income' in numeric_cols:
                    numeric_cols.remove('monthly_income')
                corr = df_data[numeric_cols].corr()
                
                fig3, ax3 = plt.subplots(figsize=(7, 5))
                sns.heatmap(corr, annot=False, cmap='coolwarm', ax=ax3, cbar=True)
                plt.title("Correlation Matrix (Numerical Features)", color='white')
                fig3.patch.set_facecolor('#161b22')
                ax3.set_facecolor('#161b22')
                plt.tight_layout()
                st.pyplot(fig3)
                
                st.markdown("##### Loan Amount vs Annual Income by Loan Status")
                df_sample = df_data.sample(1000, random_state=42)
                fig4, ax4 = plt.subplots(figsize=(6, 4))
                sns.scatterplot(data=df_sample, x='annual_income', y='loan_amount', hue='loan_paid_back', palette=['#f85149', '#2ea043'], alpha=0.6, ax=ax4)
                ax4.set_xlabel("Annual Income ($)", color='white')
                ax4.set_ylabel("Loan Amount ($)", color='white')
                fig4.patch.set_facecolor('#161b22')
                ax4.set_facecolor('#161b22')
                plt.tight_layout()
                st.pyplot(fig4)
                
    # -----------------
    # TAB 3: RETRAINING
    # -----------------
    with tab_retrain:
        st.subheader("⚙️ Model Architecture & Retraining Hub")
        st.write("Tune hyperparameters, adjust feature selection, configure balancing techniques, and retrain classification models.")
        
        col_ret1, col_ret2 = st.columns(2)
        
        with col_ret1:
            st.markdown("##### 1. Feature Selection (Drop Features)")
            all_features = [
                'age', 'gender', 'marital_status', 'education_level', 'annual_income', 
                'monthly_income', 'employment_status', 'debt_to_income_ratio', 'credit_score', 
                'loan_amount', 'loan_purpose', 'interest_rate', 'loan_term', 'installment', 
                'grade_subgrade', 'num_of_open_accounts', 'total_credit_limit', 'current_balance', 
                'delinquency_history', 'public_records', 'num_of_delinquencies'
            ]
            
            default_drop = ['monthly_income']
            selected_drop = st.multiselect(
                "Select features to drop (Feature Selection):",
                options=all_features,
                default=default_drop,
                help="Dropping monthly_income is highly recommended because it has perfect 1.0 correlation with annual_income."
            )
            
        with col_ret2:
            st.markdown("##### 2. Data Balancing & Algorithm")
            selected_balancing = st.selectbox(
                "Select Data Balancing Technique:",
                options=["SMOTE (Oversampling)", "Class Weight (Balanced Models)", "None (Unbalanced Dataset)"],
                index=0,
                help="SMOTE creates synthetic instances of the minority class. Class Weight penalizes minority class errors in loss function."
            )
            
            balancing_map = {
                "SMOTE (Oversampling)": "SMOTE",
                "Class Weight (Balanced Models)": "Class Weight",
                "None (Unbalanced Dataset)": "None"
            }
            balance_method_code = balancing_map[selected_balancing]
            
        retrain_click = st.button("🚀 Retrain Classifier Pipeline", use_container_width=True)
        
        if retrain_click:
            with st.spinner("Retraining classification models (Logistic Regression, Decision Tree, Random Forest) on 20,000 dataset... Please wait..."):
                try:
                    best_name, metrics_dict = train_and_evaluate(
                        balance_method=balance_method_code,
                        drop_cols=selected_drop
                    )
                    
                    st.cache_resource.clear()
                    model_info, transformer = load_model_artifacts()
                    
                    st.success(f"🎉 Pipeline retrained successfully! Selected best model: {best_name} with F1-Score: {metrics_dict[best_name]['F1 Score']*100:.2f}%")
                    st.balloons()
                except Exception as e:
                    st.error(f"Error during retraining: {e}")
                    
        if model_info:
            st.markdown("---")
            st.markdown("### 📊 Retrained Pipeline Model Comparison")
            
            all_metrics = model_info.get('all_metrics', {})
            
            if all_metrics:
                metrics_list = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC']
                comparison_df = pd.DataFrame(index=metrics_list)
                
                for m_name, m_val in all_metrics.items():
                    comparison_df[m_name] = [
                        m_val.get('Accuracy', 0),
                        m_val.get('Precision', 0),
                        m_val.get('Recall', 0),
                        m_val.get('F1 Score', 0),
                        m_val.get('AUC-ROC', 0)
                    ]
                    
                col_eval1, col_eval2 = st.columns([2, 3])
                
                with col_eval1:
                    st.markdown("##### 📈 Metric Matrix")
                    st.dataframe(comparison_df.style.highlight_max(axis=1, color='#1f6feb'))
                    st.write("F1-score is used to determine the Best Model to balance precision and recall on defaults.")
                    
                with col_eval2:
                    st.markdown("##### 📊 Performance Metric Visualizer")
                    fig_comp, ax_comp = plt.subplots(figsize=(7, 4.5))
                    comparison_df.T.plot(kind='bar', ax=ax_comp, cmap='viridis')
                    ax_comp.set_title("Model Comparison on Test Metrics", color='white')
                    ax_comp.set_ylabel("Score", color='white')
                    plt.xticks(rotation=0)
                    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                    fig_comp.patch.set_facecolor('#161b22')
                    ax_comp.set_facecolor('#161b22')
                    plt.tight_layout()
                    st.pyplot(fig_comp)
                    
                st.markdown("---")
                
                plot_col1, plot_col2 = st.columns(2)
                
                with plot_col1:
                    st.markdown("##### 📈 Confusion Matrix (Best Model)")
                    best_model_name = model_info['model_name']
                    cm = all_metrics[best_model_name]['Confusion Matrix']
                    
                    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
                                xticklabels=['Default (0)', 'Paid (1)'],
                                yticklabels=['Default (0)', 'Paid (1)'])
                    ax_cm.set_title(f"Confusion Matrix: {best_model_name}", color='white')
                    ax_cm.set_xlabel("Predicted Label", color='white')
                    ax_cm.set_ylabel("True Label", color='white')
                    fig_cm.patch.set_facecolor('#161b22')
                    ax_cm.set_facecolor('#161b22')
                    plt.tight_layout()
                    st.pyplot(fig_cm)
                    
                with plot_col2:
                    st.markdown("##### 📈 ROC Curves (All Models)")
                    fig_roc, ax_roc = plt.subplots(figsize=(6, 4.5))
                    
                    for m_name, m_val in all_metrics.items():
                        roc_data = m_val.get('ROC_Curve', {})
                        if roc_data:
                            fpr = roc_data['fpr']
                            tpr = roc_data['tpr']
                            auc = m_val['AUC-ROC']
                            ax_roc.plot(fpr, tpr, label=f"{m_name} (AUC={auc:.3f})")
                            
                    ax_roc.plot([0, 1], [0, 1], linestyle='--', color='#8b949e')
                    ax_roc.set_title("ROC Curves Comparison", color='white')
                    ax_roc.set_xlabel("False Positive Rate", color='white')
                    ax_roc.set_ylabel("True Positive Rate", color='white')
                    plt.legend(loc='lower right')
                    fig_roc.patch.set_facecolor('#161b22')
                    ax_roc.set_facecolor('#161b22')
                    plt.tight_layout()
                    st.pyplot(fig_roc)
                    
                st.markdown("---")
                
                st.markdown("##### 📊 Feature Importance / Coefficient Analysis (Best Model)")
                best_model_name = model_info['model_name']
                feat_data = all_metrics[best_model_name].get('Feature_Importance', {})
                
                if feat_data:
                    feats = feat_data['features']
                    imps = feat_data['importance']
                    
                    feat_df = pd.DataFrame({'Feature': feats, 'Importance': imps})
                    feat_df['Abs_Importance'] = feat_df['Importance'].abs()
                    feat_df = feat_df.sort_values(by='Abs_Importance', ascending=False).head(15)
                    
                    fig_feat, ax_feat = plt.subplots(figsize=(10, 5))
                    if best_model_name == 'Logistic Regression':
                        colors = ['#2ea043' if x > 0 else '#f85149' for x in feat_df['Importance']]
                        sns.barplot(data=feat_df, x='Importance', y='Feature', palette=colors, ax=ax_feat)
                        ax_feat.set_title(f"Feature Coefficients (Positive values approve, Negative reject): {best_model_name}", color='white')
                    else:
                        sns.barplot(data=feat_df, x='Importance', y='Feature', color='#58a6ff', ax=ax_feat)
                        ax_feat.set_title(f"Feature Importance (Top 15): {best_model_name}", color='white')
                        
                    ax_feat.set_xlabel("Importance/Coefficient Value", color='white')
                    ax_feat.set_ylabel("Feature Name", color='white')
                    fig_feat.patch.set_facecolor('#161b22')
                    ax_feat.set_facecolor('#161b22')
                    plt.tight_layout()
                    st.pyplot(fig_feat)
                    
    # -----------------
    # TAB 4: HISTORY
    # -----------------
    with tab_history:
        st.subheader("📜 Session Prediction History")
        st.write("Chronological log of all underwriting assessments performed during the current session.")
        
        if not st.session_state.prediction_history:
            st.info("No predictions run in this session yet. Go to the **🎯 Loan Predictor** tab to run assessments!")
        else:
            html_table = """
            <div style="overflow-x: auto;">
            <table style="width:100%; border-collapse: collapse; margin-top: 10px; background-color: rgba(22, 27, 34, 0.4); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px;">
              <thead>
                <tr style="border-bottom: 2px solid rgba(255, 255, 255, 0.1); text-align: left; background-color: rgba(22, 27, 34, 0.6);">
                  <th style="padding: 12px; color: #8b949e; font-size: 13px;">Timestamp</th>
                  <th style="padding: 12px; color: #8b949e; font-size: 13px;">Age</th>
                  <th style="padding: 12px; color: #8b949e; font-size: 13px;">Income</th>
                  <th style="padding: 12px; color: #8b949e; font-size: 13px;">Credit Score</th>
                  <th style="padding: 12px; color: #8b949e; font-size: 13px;">Loan Amount</th>
                  <th style="padding: 12px; color: #8b949e; font-size: 13px;">Purpose</th>
                  <th style="padding: 12px; color: #8b949e; font-size: 13px;">Decision</th>
                  <th style="padding: 12px; color: #8b949e; font-size: 13px;">Confidence</th>
                  <th style="padding: 12px; color: #8b949e; font-size: 13px;">Model</th>
                </tr>
              </thead>
              <tbody>
            """
            
            for entry in reversed(st.session_state.prediction_history):
                badge_style = "color: #56d364; background: rgba(46, 160, 67, 0.15); border: 1px solid #2ea043; padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 11px;" if entry['Decision'] == "APPROVED" else "color: #ff7b72; background: rgba(248, 81, 73, 0.15); border: 1px solid #f85149; padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 11px;"
                
                html_table += f"""
                <tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.05);">
                  <td style="padding: 12px; font-size: 13px;">{entry['Timestamp']}</td>
                  <td style="padding: 12px; font-size: 13px;">{entry['Age']}</td>
                  <td style="padding: 12px; font-size: 13px;">{entry['Annual Income']}</td>
                  <td style="padding: 12px; font-size: 13px;">{entry['Credit Score']}</td>
                  <td style="padding: 12px; font-size: 13px;">{entry['Loan Amount']}</td>
                  <td style="padding: 12px; font-size: 13px;">{entry['Purpose']}</td>
                  <td style="padding: 12px; font-size: 13px;"><span style="{badge_style}">{entry['Decision']}</span></td>
                  <td style="padding: 12px; font-size: 13px;">{entry['Confidence']}</td>
                  <td style="padding: 12px; font-size: 13px; color: #8b949e;">{entry['Model']}</td>
                </tr>
                """
            html_table += "</tbody></table></div>"
            st.markdown(html_table, unsafe_allow_html=True)

# =====================================================================
# 7. UNIFIED CLI ENTRYPOINT
# =====================================================================

if __name__ == '__main__':
    # Determine if running under Streamlit script executor context
    is_streamlit = False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is not None:
            is_streamlit = True
    except ImportError:
        pass
        
    # Check sys.argv command line parameters
    if not is_streamlit:
        is_streamlit = any('streamlit' in arg.lower() for arg in sys.argv[:2]) or (len(sys.argv) > 1 and sys.argv[1] == 'run')

    if is_streamlit:
        run_streamlit_app()
    else:
        import argparse
        parser = argparse.ArgumentParser(description="TrustFlow Loan Prediction unified engine.")
        parser.add_argument('--server', action='store_true', help="Start Flask API Server")
        parser.add_argument('--train', action='store_true', help="Retrain ML models")
        parser.add_argument('--download', action='store_true', help="Download training datasets")
        parser.add_argument('--test', action='store_true', help="Test Prediction API endpoints")
        parser.add_argument('--port', type=int, default=5000, help="API server port (default: 5000)")
        
        args = parser.parse_args()
        
        if args.download:
            download_data()
        elif args.train:
            train_and_evaluate()
        elif args.test:
            test_prediction_api(port=args.port)
        elif args.server:
            run_flask_server(port=args.port)
        else:
            print("No mode specified. Defaulting to Flask API server mode...")
            run_flask_server(port=args.port)
