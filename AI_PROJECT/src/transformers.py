import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from imblearn.over_sampling import SMOTE
import joblib
import os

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
