"""
Interactive Streamlit App for XGBoost Tabular Data Analysis
Provides UI for data loading, preprocessing, model training, and evaluation
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'data'))

from xgboost_model import AdvancedXGBoostClassifier
from data_preprocessing import AdvancedPreprocessor, prepare_data_for_xgboost
from mock_database import MockDataGenerator, load_dataset, create_sqlite_database

# Page configuration
st.set_page_config(
    page_title="XGBoost Tabular Data Analysis",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2e8b57;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    if 'preprocessor' not in st.session_state:
        st.session_state.preprocessor = None
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'X_train' not in st.session_state:
        st.session_state.X_train = None
    if 'X_test' not in st.session_state:
        st.session_state.X_test = None
    if 'y_train' not in st.session_state:
        st.session_state.y_train = None
    if 'y_test' not in st.session_state:
        st.session_state.y_test = None
    if 'raw_data' not in st.session_state:
        st.session_state.raw_data = None

def load_data_section():
    """Data loading section"""
    st.markdown('<div class="section-header">📊 Data Loading</div>', unsafe_allow_html=True)
    
    data_source = st.selectbox(
        "Choose data source:",
        ["Mock Database", "Upload CSV", "Sample Synthetic Data"]
    )
    
    if data_source == "Mock Database":
        # Create database if it doesn't exist
        db_path = "data/mock_data.db"
        if not os.path.exists(db_path):
            with st.spinner("Creating mock database..."):
                create_sqlite_database(db_path)
        
        dataset_name = st.selectbox(
            "Select dataset:",
            ["financial_data", "marketing_data", "healthcare_data"]
        )
        
        if st.button("Load Dataset"):
            with st.spinner("Loading data..."):
                try:
                    data = load_dataset(dataset_name, db_path)
                    st.session_state.raw_data = data
                    st.session_state.data_loaded = True
                    st.success(f"Loaded {len(data)} records from {dataset_name}")
                except Exception as e:
                    st.error(f"Error loading data: {str(e)}")
    
    elif data_source == "Upload CSV":
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        if uploaded_file is not None:
            try:
                data = pd.read_csv(uploaded_file)
                st.session_state.raw_data = data
                st.session_state.data_loaded = True
                st.success(f"Loaded {len(data)} records from uploaded file")
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
    
    elif data_source == "Sample Synthetic Data":
        if st.button("Generate Sample Data"):
            with st.spinner("Generating synthetic data..."):
                generator = MockDataGenerator()
                data = generator.generate_financial_data(n_samples=1000)
                st.session_state.raw_data = data
                st.session_state.data_loaded = True
                st.success("Generated 1000 synthetic records")

def data_exploration_section():
    """Data exploration and visualization"""
    if not st.session_state.data_loaded:
        st.warning("Please load data first")
        return
    
    st.markdown('<div class="section-header">🔍 Data Exploration</div>', unsafe_allow_html=True)
    
    data = st.session_state.raw_data
    
    # Basic info
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Rows", len(data))
    with col2:
        st.metric("Columns", len(data.columns))
    with col3:
        st.metric("Numerical Cols", len(data.select_dtypes(include=[np.number]).columns))
    with col4:
        st.metric("Categorical Cols", len(data.select_dtypes(exclude=[np.number]).columns))
    
    # Data preview
    st.subheader("Data Preview")
    st.dataframe(data.head(10), use_container_width=True)
    
    # Data info
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Data Types")
        st.dataframe(data.dtypes.to_frame('Type'), use_container_width=True)
    
    with col2:
        st.subheader("Missing Values")
        missing_data = data.isnull().sum().to_frame('Missing Count')
        missing_data['Percentage'] = (missing_data['Missing Count'] / len(data) * 100).round(2)
        st.dataframe(missing_data, use_container_width=True)
    
    # Visualizations
    st.subheader("Data Visualizations")
    
    # Select columns for visualization
    numerical_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = data.select_dtypes(exclude=[np.number]).columns.tolist()
    
    if numerical_cols:
        col1, col2 = st.columns(2)
        
        with col1:
            selected_num_col = st.selectbox("Select numerical column:", numerical_cols)
            if selected_num_col:
                fig = px.histogram(data, x=selected_num_col, title=f"Distribution of {selected_num_col}")
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if len(numerical_cols) >= 2:
                col_x = st.selectbox("X-axis:", numerical_cols, key="scatter_x")
                col_y = st.selectbox("Y-axis:", numerical_cols, index=1, key="scatter_y")
                
                color_col = None
                if categorical_cols:
                    color_col = st.selectbox("Color by:", [None] + categorical_cols)
                
                fig = px.scatter(data, x=col_x, y=col_y, color=color_col, 
                               title=f"{col_x} vs {col_y}")
                st.plotly_chart(fig, use_container_width=True)
    
    # Correlation heatmap
    if len(numerical_cols) > 1:
        st.subheader("Correlation Matrix")
        corr_matrix = data[numerical_cols].corr()
        fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                       title="Feature Correlation Matrix")
        st.plotly_chart(fig, use_container_width=True)

def preprocessing_section():
    """Data preprocessing configuration"""
    if not st.session_state.data_loaded:
        st.warning("Please load data first")
        return
    
    st.markdown('<div class="section-header">⚙️ Data Preprocessing</div>', unsafe_allow_html=True)
    
    data = st.session_state.raw_data
    
    # Target column selection
    target_column = st.selectbox("Select target column:", data.columns.tolist())
    
    if target_column:
        # Show target distribution
        target_counts = data[target_column].value_counts()
        fig = px.bar(x=target_counts.index, y=target_counts.values, 
                    title=f"Target Distribution: {target_column}")
        st.plotly_chart(fig, use_container_width=True)
        
        # Preprocessing options
        col1, col2 = st.columns(2)
        
        with col1:
            categorical_encoding = st.selectbox(
                "Categorical Encoding:",
                ["label", "onehot"]
            )
            
            numerical_scaling = st.selectbox(
                "Numerical Scaling:",
                ["robust", "standard", "none"]
            )
        
        with col2:
            feature_selection = st.checkbox("Enable Feature Selection", value=True)
            
            test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
        
        if st.button("Preprocess Data"):
            with st.spinner("Preprocessing data..."):
                try:
                    # Prepare preprocessing parameters
                    preprocessing_params = {
                        'categorical_encoding': categorical_encoding,
                        'numerical_scaling': numerical_scaling if numerical_scaling != 'none' else None,
                        'feature_selection': feature_selection
                    }
                    
                    # Preprocess data
                    X_train, X_test, y_train, y_test, preprocessor = prepare_data_for_xgboost(
                        data, target_column, test_size=test_size, **preprocessing_params
                    )
                    
                    # Store in session state
                    st.session_state.X_train = X_train
                    st.session_state.X_test = X_test
                    st.session_state.y_train = y_train
                    st.session_state.y_test = y_test
                    st.session_state.preprocessor = preprocessor
                    
                    st.success("Data preprocessing completed!")
                    
                    # Show preprocessing results
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Training Samples", len(X_train))
                    with col2:
                        st.metric("Test Samples", len(X_test))
                    with col3:
                        st.metric("Features", X_train.shape[1])
                    
                except Exception as e:
                    st.error(f"Error during preprocessing: {str(e)}")

def model_training_section():
    """Model training configuration and execution"""
    if st.session_state.X_train is None:
        st.warning("Please preprocess data first")
        return
    
    st.markdown('<div class="section-header">🤖 Model Training</div>', unsafe_allow_html=True)
    
    # Training options
    col1, col2 = st.columns(2)
    
    with col1:
        optimize_hyperparams = st.checkbox("Optimize Hyperparameters", value=True)
        
        if optimize_hyperparams:
            n_trials = st.slider("Optimization Trials", 10, 200, 50)
            timeout = st.slider("Timeout (minutes)", 1, 30, 10)
        else:
            n_trials = 10
            timeout = 5
    
    with col2:
        objective = st.selectbox(
            "Objective Function:",
            ["binary:logistic", "multi:softprob"]
        )
        
        random_state = st.number_input("Random State", value=42, min_value=0)
    
    if st.button("Train Model"):
        with st.spinner("Training XGBoost model..."):
            try:
                # Initialize model
                model = AdvancedXGBoostClassifier(
                    objective=objective,
                    random_state=random_state
                )
                
                # Training parameters
                training_params = {}
                if optimize_hyperparams:
                    training_params = {
                        'n_trials': n_trials,
                        'timeout': timeout * 60  # Convert to seconds
                    }
                
                # Train model
                model.train(
                    st.session_state.X_train,
                    st.session_state.y_train,
                    optimize_params=optimize_hyperparams,
                    **training_params
                )
                
                st.session_state.model = model
                st.session_state.model_trained = True
                
                st.success("Model training completed!")
                
                # Show training results
                if model.cv_scores is not None:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("CV ROC-AUC Mean", f"{model.cv_scores.mean():.4f}")
                    with col2:
                        st.metric("CV ROC-AUC Std", f"{model.cv_scores.std():.4f}")
                
            except Exception as e:
                st.error(f"Error during training: {str(e)}")

def model_evaluation_section():
    """Model evaluation and visualization"""
    if not st.session_state.model_trained:
        st.warning("Please train a model first")
        return
    
    st.markdown('<div class="section-header">📈 Model Evaluation</div>', unsafe_allow_html=True)
    
    model = st.session_state.model
    
    # Evaluate model
    metrics = model.evaluate(st.session_state.X_test, st.session_state.y_test)
    
    # Display metrics
    st.subheader("Performance Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
    with col2:
        st.metric("Precision", f"{metrics['precision']:.4f}")
    with col3:
        st.metric("Recall", f"{metrics['recall']:.4f}")
    with col4:
        st.metric("F1-Score", f"{metrics['f1_score']:.4f}")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    with col2:
        st.metric("Log Loss", f"{metrics['log_loss']:.4f}")
    
    # Evaluation plots
    st.subheader("Evaluation Plots")
    
    try:
        eval_fig = model.plot_evaluation_metrics(st.session_state.X_test, st.session_state.y_test)
        st.plotly_chart(eval_fig, use_container_width=True)
    except Exception as e:
        st.error(f"Error creating evaluation plots: {str(e)}")
    
    # Feature importance
    st.subheader("Feature Importance")
    
    try:
        importance_fig = model.plot_feature_importance(top_n=15)
        st.plotly_chart(importance_fig, use_container_width=True)
    except Exception as e:
        st.error(f"Error creating feature importance plot: {str(e)}")

def model_explainability_section():
    """Model explainability with SHAP"""
    if not st.session_state.model_trained:
        st.warning("Please train a model first")
        return
    
    st.markdown('<div class="section-header">🔍 Model Explainability</div>', unsafe_allow_html=True)
    
    model = st.session_state.model
    
    # Sample selection
    n_samples = st.slider("Number of samples to explain", 1, 100, 10)
    
    if st.button("Generate SHAP Explanations"):
        with st.spinner("Generating SHAP explanations..."):
            try:
                # Get sample data
                X_sample = st.session_state.X_test.head(n_samples)
                
                # Generate explanations
                explanations = model.explain_predictions(X_sample, max_display=10)
                
                st.success("SHAP explanations generated!")
                
                # Display plots
                if explanations['summary_plot']:
                    st.subheader("SHAP Summary Plot")
                    st.pyplot(explanations['summary_plot'])
                
                if explanations['waterfall_plot']:
                    st.subheader("SHAP Waterfall Plot (First Prediction)")
                    st.pyplot(explanations['waterfall_plot'])
                
            except Exception as e:
                st.error(f"Error generating SHAP explanations: {str(e)}")

def main():
    """Main application"""
    initialize_session_state()
    
    # Header
    st.markdown('<div class="main-header">🌲 XGBoost Tabular Data Analysis</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    sections = [
        "Data Loading",
        "Data Exploration", 
        "Preprocessing",
        "Model Training",
        "Model Evaluation",
        "Model Explainability"
    ]
    
    selected_section = st.sidebar.selectbox("Go to section:", sections)
    
    # Progress indicators
    st.sidebar.markdown("### Progress")
    st.sidebar.checkbox("Data Loaded", value=st.session_state.data_loaded, disabled=True)
    st.sidebar.checkbox("Data Preprocessed", value=st.session_state.X_train is not None, disabled=True)
    st.sidebar.checkbox("Model Trained", value=st.session_state.model_trained, disabled=True)
    
    # Main content
    if selected_section == "Data Loading":
        load_data_section()
    elif selected_section == "Data Exploration":
        data_exploration_section()
    elif selected_section == "Preprocessing":
        preprocessing_section()
    elif selected_section == "Model Training":
        model_training_section()
    elif selected_section == "Model Evaluation":
        model_evaluation_section()
    elif selected_section == "Model Explainability":
        model_explainability_section()
    
    # Footer
    st.markdown("---")
    st.markdown("Built with Streamlit and XGBoost | Advanced ML Pipeline")

if __name__ == "__main__":
    main()
