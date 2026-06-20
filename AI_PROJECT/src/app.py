import os
import sys
import pandas as pd
import numpy as np
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Add current directory to path for robust imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from transformers import LoanDataTransformer
from train import train_and_evaluate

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

# Path definitions
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(base_dir, 'models', 'loan_model.pkl')
models_dir = os.path.join(base_dir, 'models')
data_path = os.path.join(base_dir, 'data', 'loan_dataset_20000.csv')

# Load Model and Scaler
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

# Load dataset for EDA and stats
@st.cache_data
def load_dataset():
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return None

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
            # set chart colors to match trustflow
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
            # Calculate correlation on numeric columns
            numeric_cols = df_data.select_dtypes(include=['int64', 'float64']).columns.tolist()
            # Drop monthly_income to show correlation without redundant features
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
            # Take a small sample of 1000 rows for rendering speed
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
    
    # Selection forms
    col_ret1, col_ret2 = st.columns(2)
    
    with col_ret1:
        st.markdown("##### 1. Feature Selection (Drop Features)")
        # Allow user to select which columns to drop from the default 21 columns
        all_features = [
            'age', 'gender', 'marital_status', 'education_level', 'annual_income', 
            'monthly_income', 'employment_status', 'debt_to_income_ratio', 'credit_score', 
            'loan_amount', 'loan_purpose', 'interest_rate', 'loan_term', 'installment', 
            'grade_subgrade', 'num_of_open_accounts', 'total_credit_limit', 'current_balance', 
            'delinquency_history', 'public_records', 'num_of_delinquencies'
        ]
        
        # default selected columns to drop: monthly_income (due to perfect correlation)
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
        
        # Map balancing name to train.py parameter
        balancing_map = {
            "SMOTE (Oversampling)": "SMOTE",
            "Class Weight (Balanced Models)": "Class Weight",
            "None (Unbalanced Dataset)": "None"
        }
        balance_method_code = balancing_map[selected_balancing]
        
    # Trigger Retraining Button
    retrain_click = st.button("🚀 Retrain Classifier Pipeline", use_container_width=True)
    
    if retrain_click:
        with st.spinner("Retraining classification models (Logistic Regression, Decision Tree, Random Forest) on 20,000 dataset... Please wait..."):
            try:
                best_name, metrics_dict = train_and_evaluate(
                    balance_method=balance_method_code,
                    drop_cols=selected_drop
                )
                
                # Clear st.cache_resource to load newly trained binaries
                st.cache_resource.clear()
                model_info, transformer = load_model_artifacts()
                
                st.success(f"🎉 Pipeline retrained successfully! Selected best model: {best_name} with F1-Score: {metrics_dict[best_name]['F1 Score']*100:.2f}%")
                st.balloons()
            except Exception as e:
                st.error(f"Error during retraining: {e}")
                
    # Display comparison metrics and evaluation plots if model loaded
    if model_info:
        st.markdown("---")
        st.markdown("### 📊 Retrained Pipeline Model Comparison")
        
        all_metrics = model_info.get('all_metrics', {})
        
        if all_metrics:
            # 1. Compare metrics side-by-side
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
            
            # 2. Confusion Matrices & ROC Curves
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
            
            # 3. Feature Importance
            st.markdown("##### 📊 Feature Importance / Coefficient Analysis (Best Model)")
            best_model_name = model_info['model_name']
            feat_data = all_metrics[best_model_name].get('Feature_Importance', {})
            
            if feat_data:
                feats = feat_data['features']
                imps = feat_data['importance']
                
                # Create df
                feat_df = pd.DataFrame({'Feature': feats, 'Importance': imps})
                # Sort absolute values for easier interpretation of Logistic Regression coefs
                feat_df['Abs_Importance'] = feat_df['Importance'].abs()
                feat_df = feat_df.sort_values(by='Abs_Importance', ascending=False).head(15)
                
                fig_feat, ax_feat = plt.subplots(figsize=(10, 5))
                # Set color based on positive/negative coefficient for Logistic Regression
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
