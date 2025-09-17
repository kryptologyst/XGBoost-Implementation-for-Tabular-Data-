"""
Advanced XGBoost Implementation with Latest Features
Includes Optuna hyperparameter tuning, cross-validation, and model explainability
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                           precision_recall_curve, roc_curve, log_loss, accuracy_score,
                           f1_score, precision_score, recall_score)
import optuna
from optuna.integration import XGBoostPruningCallback
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import shap
import joblib
from typing import Dict, Any, Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')

class AdvancedXGBoostClassifier:
    """Advanced XGBoost classifier with hyperparameter tuning and explainability"""
    
    def __init__(self, 
                 objective: str = 'binary:logistic',
                 random_state: int = 42,
                 n_jobs: int = -1):
        """
        Initialize XGBoost classifier
        
        Args:
            objective: XGBoost objective function
            random_state: Random seed for reproducibility
            n_jobs: Number of parallel jobs
        """
        self.objective = objective
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model = None
        self.best_params = None
        self.feature_names = None
        self.explainer = None
        self.cv_scores = None
        
    def optimize_hyperparameters(self, 
                                X_train: pd.DataFrame, 
                                y_train: pd.Series,
                                n_trials: int = 100,
                                cv_folds: int = 5,
                                timeout: Optional[int] = None) -> Dict[str, Any]:
        """
        Optimize hyperparameters using Optuna
        
        Args:
            X_train: Training features
            y_train: Training target
            n_trials: Number of optimization trials
            cv_folds: Number of cross-validation folds
            timeout: Timeout in seconds
            
        Returns:
            Best hyperparameters
        """
        
        def objective(trial):
            # Define hyperparameter search space
            params = {
                'objective': self.objective,
                'eval_metric': 'logloss' if 'binary' in self.objective else 'mlogloss',
                'booster': 'gbtree',
                'random_state': self.random_state,
                'n_jobs': self.n_jobs,
                
                # Tree parameters
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.6, 1.0),
                
                # Regularization
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
                
                # Learning parameters
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                
                # Advanced parameters
                'gamma': trial.suggest_float('gamma', 0, 5),
                'scale_pos_weight': trial.suggest_float('scale_pos_weight', 0.5, 2.0),
            }
            
            # Cross-validation
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
            
            # Use XGBoost's built-in CV for efficiency
            dtrain = xgb.DMatrix(X_train, label=y_train)
            
            cv_results = xgb.cv(
                params=params,
                dtrain=dtrain,
                num_boost_round=params['n_estimators'],
                nfold=cv_folds,
                stratified=True,
                shuffle=True,
                seed=self.random_state,
                callbacks=[XGBoostPruningCallback(trial, 'test-logloss-mean')],
                return_train_stats=False,
                verbose_eval=False
            )
            
            return cv_results['test-logloss-mean'].iloc[-1]
        
        # Create Optuna study
        study = optuna.create_study(
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5)
        )
        
        # Optimize
        study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
        
        self.best_params = study.best_params
        self.best_params['objective'] = self.objective
        self.best_params['random_state'] = self.random_state
        self.best_params['n_jobs'] = self.n_jobs
        
        print(f"Hyperparameter optimization completed!")
        print(f"Best CV score: {study.best_value:.4f}")
        print(f"Best parameters: {self.best_params}")
        
        return self.best_params
    
    def train(self, 
              X_train: pd.DataFrame, 
              y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None,
              y_val: Optional[pd.Series] = None,
              optimize_params: bool = True,
              **optimization_kwargs) -> 'AdvancedXGBoostClassifier':
        """
        Train XGBoost model
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            optimize_params: Whether to optimize hyperparameters
            **optimization_kwargs: Arguments for hyperparameter optimization
            
        Returns:
            Self for method chaining
        """
        
        self.feature_names = X_train.columns.tolist()
        
        # Optimize hyperparameters if requested
        if optimize_params and self.best_params is None:
            self.optimize_hyperparameters(X_train, y_train, **optimization_kwargs)
        
        # Use default parameters if no optimization
        if self.best_params is None:
            self.best_params = {
                'objective': self.objective,
                'eval_metric': 'logloss' if 'binary' in self.objective else 'mlogloss',
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': self.random_state,
                'n_jobs': self.n_jobs
            }
        
        # Prepare data
        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=self.feature_names)
        
        eval_set = [(dtrain, 'train')]
        if X_val is not None and y_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val, feature_names=self.feature_names)
            eval_set.append((dval, 'val'))
        
        # Train model
        self.model = xgb.train(
            params=self.best_params,
            dtrain=dtrain,
            num_boost_round=self.best_params.get('n_estimators', 100),
            evals=eval_set,
            early_stopping_rounds=50,
            verbose_eval=False
        )
        
        # Cross-validation scores
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        self.cv_scores = cross_val_score(
            xgb.XGBClassifier(**self.best_params), 
            X_train, y_train, 
            cv=cv, 
            scoring='roc_auc'
        )
        
        print(f"Model training completed!")
        print(f"CV ROC-AUC: {self.cv_scores.mean():.4f} (+/- {self.cv_scores.std() * 2:.4f})")
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        dtest = xgb.DMatrix(X, feature_names=self.feature_names)
        probabilities = self.model.predict(dtest)
        return (probabilities > 0.5).astype(int)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        dtest = xgb.DMatrix(X, feature_names=self.feature_names)
        probabilities = self.model.predict(dtest)
        
        if 'binary' in self.objective:
            return np.column_stack([1 - probabilities, probabilities])
        return probabilities
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """
        Comprehensive model evaluation
        
        Returns:
            Dictionary of evaluation metrics
        """
        
        y_pred = self.predict(X_test)
        y_pred_proba = self.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'log_loss': log_loss(y_test, y_pred_proba),
            'cv_roc_auc_mean': self.cv_scores.mean() if self.cv_scores is not None else None,
            'cv_roc_auc_std': self.cv_scores.std() if self.cv_scores is not None else None
        }
        
        return metrics
    
    def plot_feature_importance(self, top_n: int = 20, figsize: Tuple[int, int] = (10, 8)):
        """Plot feature importance"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Get feature importance
        importance = self.model.get_score(importance_type='weight')
        
        # Convert to DataFrame and sort
        importance_df = pd.DataFrame(
            list(importance.items()), 
            columns=['feature', 'importance']
        ).sort_values('importance', ascending=True).tail(top_n)
        
        # Create plot
        fig = go.Figure(go.Bar(
            x=importance_df['importance'],
            y=importance_df['feature'],
            orientation='h',
            marker_color='lightblue'
        ))
        
        fig.update_layout(
            title=f'Top {top_n} Feature Importance (XGBoost)',
            xaxis_title='Importance Score',
            yaxis_title='Features',
            height=max(400, top_n * 20),
            showlegend=False
        )
        
        return fig
    
    def plot_evaluation_metrics(self, X_test: pd.DataFrame, y_test: pd.Series):
        """Plot comprehensive evaluation metrics"""
        
        y_pred_proba = self.predict_proba(X_test)[:, 1]
        y_pred = self.predict(X_test)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('ROC Curve', 'Precision-Recall Curve', 
                          'Confusion Matrix', 'Prediction Distribution'),
            specs=[[{"type": "scatter"}, {"type": "scatter"}],
                   [{"type": "heatmap"}, {"type": "histogram"}]]
        )
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        fig.add_trace(
            go.Scatter(x=fpr, y=tpr, name=f'ROC (AUC = {auc_score:.3f})',
                      line=dict(color='blue', width=2)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], name='Random',
                      line=dict(color='red', dash='dash')),
            row=1, col=1
        )
        
        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        
        fig.add_trace(
            go.Scatter(x=recall, y=precision, name='PR Curve',
                      line=dict(color='green', width=2)),
            row=1, col=2
        )
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        
        fig.add_trace(
            go.Heatmap(z=cm, colorscale='Blues', showscale=False,
                      text=cm, texttemplate="%{text}", textfont={"size": 16}),
            row=2, col=1
        )
        
        # Prediction Distribution
        fig.add_trace(
            go.Histogram(x=y_pred_proba[y_test == 0], name='Class 0', 
                        opacity=0.7, nbinsx=30),
            row=2, col=2
        )
        fig.add_trace(
            go.Histogram(x=y_pred_proba[y_test == 1], name='Class 1', 
                        opacity=0.7, nbinsx=30),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=800,
            title_text="Model Evaluation Metrics",
            showlegend=True
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
        fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
        fig.update_xaxes(title_text="Recall", row=1, col=2)
        fig.update_yaxes(title_text="Precision", row=1, col=2)
        fig.update_xaxes(title_text="Predicted", row=2, col=1)
        fig.update_yaxes(title_text="Actual", row=2, col=1)
        fig.update_xaxes(title_text="Prediction Probability", row=2, col=2)
        fig.update_yaxes(title_text="Count", row=2, col=2)
        
        return fig
    
    def explain_predictions(self, X_sample: pd.DataFrame, max_display: int = 10):
        """
        Generate SHAP explanations for predictions
        
        Args:
            X_sample: Sample data to explain
            max_display: Maximum number of features to display
            
        Returns:
            SHAP values and plots
        """
        
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Create SHAP explainer
        if self.explainer is None:
            self.explainer = shap.TreeExplainer(self.model)
        
        # Calculate SHAP values
        shap_values = self.explainer.shap_values(X_sample)
        
        # Summary plot
        shap.summary_plot(shap_values, X_sample, max_display=max_display, show=False)
        plt.title('SHAP Feature Importance Summary')
        summary_fig = plt.gcf()
        plt.close()
        
        # Waterfall plot for first prediction
        if len(X_sample) > 0:
            shap.waterfall_plot(
                shap.Explanation(values=shap_values[0], 
                               base_values=self.explainer.expected_value, 
                               data=X_sample.iloc[0]),
                max_display=max_display,
                show=False
            )
            plt.title('SHAP Waterfall Plot (First Prediction)')
            waterfall_fig = plt.gcf()
            plt.close()
        else:
            waterfall_fig = None
        
        return {
            'shap_values': shap_values,
            'summary_plot': summary_fig,
            'waterfall_plot': waterfall_fig,
            'expected_value': self.explainer.expected_value
        }
    
    def save_model(self, filepath: str):
        """Save trained model"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        model_data = {
            'model': self.model,
            'best_params': self.best_params,
            'feature_names': self.feature_names,
            'cv_scores': self.cv_scores,
            'objective': self.objective,
            'random_state': self.random_state
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model"""
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.best_params = model_data['best_params']
        self.feature_names = model_data['feature_names']
        self.cv_scores = model_data.get('cv_scores')
        self.objective = model_data.get('objective', self.objective)
        self.random_state = model_data.get('random_state', self.random_state)
        
        print(f"Model loaded from {filepath}")
        return self
