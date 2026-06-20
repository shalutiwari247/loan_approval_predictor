import os
import sys
import pandas as pd
import numpy as np
import joblib
from flask import Flask, request, jsonify, send_from_directory

# Add current directory to path for robust imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from transformers import LoanDataTransformer

app = Flask(__name__, 
            static_folder=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'static'),
            static_url_path='')

# Global variables for model and transformer
model_info = None
transformer = None

def load_artifacts():
    global model_info, transformer
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'models', 'loan_model.pkl')
    models_dir = os.path.join(base_dir, 'models')
    
    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}. Run train.py first.")
        return False
        
    try:
        model_info = joblib.load(model_path)
        transformer = LoanDataTransformer.load(models_dir)
        print("Model and transformer loaded successfully.")
        print(f"Using trained model: {model_info['model_name']}")
        return True
    except Exception as e:
        print(f"Error loading artifacts: {e}")
        return False

@app.after_request
def add_cors_headers(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global model_info, transformer
    
    if model_info is None or transformer is None:
        # Try loading again (in case training finished after startup)
        if not load_artifacts():
            return jsonify({'error': 'Model not trained or artifacts missing. Run training first.'}), 503
            
    try:
        data = request.get_json(force=True)
        
        # Verify all required inputs are present
        required_fields = [
            'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
            'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term',
            'Credit_History', 'Property_Area'
        ]
        
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({'error': f'Missing fields: {", ".join(missing_fields)}'}), 400
            
        # Create a DataFrame for single row prediction
        input_data = {
            'Gender': [data['Gender']],
            'Married': [data['Married']],
            'Dependents': [str(data['Dependents'])],
            'Education': [data['Education']],
            'Self_Employed': [data['Self_Employed']],
            'ApplicantIncome': [float(data['ApplicantIncome'])],
            'CoapplicantIncome': [float(data['CoapplicantIncome'])],
            'LoanAmount': [float(data['LoanAmount'])],
            'Loan_Amount_Term': [float(data['Loan_Amount_Term'])],
            'Credit_History': [float(data['Credit_History'])],
            'Property_Area': [data['Property_Area']]
        }
        
        df_input = pd.DataFrame(input_data)
        
        # Transform features using our scaler/encoder pipeline
        transformed_features = transformer.transform(df_input)
        
        # Predict using our saved model
        model = model_info['model']
        prediction = model.predict(transformed_features)[0]
        
        # Get probability
        probabilities = model.predict_proba(transformed_features)[0]
        confidence = float(probabilities[prediction]) * 100
        
        # Verdict mapping
        approved = int(prediction) == 1
        verdict = "Approved" if approved else "Rejected"
        
        return jsonify({
            'status': 'success',
            'approved': approved,
            'verdict': verdict,
            'confidence': round(confidence, 2),
            'model_name': model_info['model_name']
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_info is not None,
        'model_name': model_info['model_name'] if model_info else None
    })

@app.route('/retrain', methods=['POST'])
def retrain():
    global model_info, transformer
    try:
        # Import train script functions
        from train import train_and_evaluate
        
        print("Retraining models requested via API...")
        train_and_evaluate()
        
        # Reload updated model and scalers in memory
        success = load_artifacts()
        
        if success:
            return jsonify({
                'status': 'success',
                'model_name': model_info['model_name'],
                'metrics': model_info['metrics']
            })
            
        return jsonify({'error': 'Failed to reload artifacts after retraining'}), 500
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Try loading on startup
    load_artifacts()
    # Run server
    app.run(host='0.0.0.0', port=5000, debug=True)
