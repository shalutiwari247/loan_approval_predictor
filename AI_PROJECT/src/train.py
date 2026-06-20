import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, roc_curve, roc_auc_score
)

# Add current directory to path for robust imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from transformers import LoanDataTransformer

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

if __name__ == "__main__":
    train_and_evaluate()
