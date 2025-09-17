"""
Advanced Data Preprocessing and Feature Engineering for XGBoost
Includes encoding, scaling, feature selection, and engineering techniques
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

class AdvancedPreprocessor:
    """Advanced preprocessing pipeline for tabular data"""
    
    def __init__(self, 
                 target_column: str,
                 categorical_encoding: str = 'label',
                 numerical_scaling: str = 'robust',
                 feature_selection: bool = True,
                 n_features: Optional[int] = None):
        """
        Initialize preprocessor
        
        Args:
            target_column: Name of target column
            categorical_encoding: 'label', 'onehot', or 'target'
            numerical_scaling: 'standard', 'robust', or None
            feature_selection: Whether to perform feature selection
            n_features: Number of features to select (if None, selects top 80%)
        """
        self.target_column = target_column
        self.categorical_encoding = categorical_encoding
        self.numerical_scaling = numerical_scaling
        self.feature_selection = feature_selection
        self.n_features = n_features
        
        # Store fitted transformers
        self.label_encoders = {}
        self.scaler = None
        self.feature_selector = None
        self.selected_features = None
        self.feature_names = None
        
    def identify_column_types(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """Identify numerical and categorical columns"""
        
        numerical_cols = []
        categorical_cols = []
        
        for col in df.columns:
            if col == self.target_column:
                continue
                
            if df[col].dtype in ['int64', 'float64']:
                # Check if it's actually categorical (few unique values)
                if df[col].nunique() <= 10 and df[col].nunique() < len(df) * 0.05:
                    categorical_cols.append(col)
                else:
                    numerical_cols.append(col)
            else:
                categorical_cols.append(col)
        
        return {
            'numerical': numerical_cols,
            'categorical': categorical_cols
        }
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create engineered features"""
        
        df_engineered = df.copy()
        column_types = self.identify_column_types(df)
        
        # Numerical feature engineering
        for col in column_types['numerical']:
            if col in df_engineered.columns:
                # Log transformation for skewed features
                if df_engineered[col].skew() > 1:
                    df_engineered[f'{col}_log'] = np.log1p(df_engineered[col].clip(lower=0))
                
                # Square root transformation
                if df_engineered[col].min() >= 0:
                    df_engineered[f'{col}_sqrt'] = np.sqrt(df_engineered[col])
                
                # Binning for continuous variables
                df_engineered[f'{col}_binned'] = pd.qcut(df_engineered[col], 
                                                       q=5, labels=False, duplicates='drop')
        
        # Interaction features (top numerical features only to avoid explosion)
        numerical_cols = column_types['numerical'][:5]  # Limit to top 5
        for i, col1 in enumerate(numerical_cols):
            for col2 in numerical_cols[i+1:]:
                if col1 in df_engineered.columns and col2 in df_engineered.columns:
                    # Multiplication
                    df_engineered[f'{col1}_x_{col2}'] = df_engineered[col1] * df_engineered[col2]
                    # Ratio (avoid division by zero)
                    df_engineered[f'{col1}_div_{col2}'] = df_engineered[col1] / (df_engineered[col2] + 1e-8)
        
        # Aggregate features by categorical variables
        for cat_col in column_types['categorical'][:3]:  # Limit to avoid too many features
            if cat_col in df_engineered.columns:
                for num_col in numerical_cols[:3]:
                    if num_col in df_engineered.columns:
                        # Mean encoding
                        mean_encoded = df_engineered.groupby(cat_col)[num_col].transform('mean')
                        df_engineered[f'{num_col}_mean_by_{cat_col}'] = mean_encoded
                        
                        # Standard deviation encoding
                        std_encoded = df_engineered.groupby(cat_col)[num_col].transform('std').fillna(0)
                        df_engineered[f'{num_col}_std_by_{cat_col}'] = std_encoded
        
        return df_engineered
    
    def encode_categorical_features(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """Encode categorical features"""
        
        df_encoded = df.copy()
        column_types = self.identify_column_types(df)
        
        for col in column_types['categorical']:
            if col not in df_encoded.columns:
                continue
                
            if self.categorical_encoding == 'label':
                if is_training:
                    self.label_encoders[col] = LabelEncoder()
                    df_encoded[col] = self.label_encoders[col].fit_transform(df_encoded[col].astype(str))
                else:
                    if col in self.label_encoders:
                        # Handle unseen categories
                        unique_values = set(self.label_encoders[col].classes_)
                        df_encoded[col] = df_encoded[col].astype(str).apply(
                            lambda x: x if x in unique_values else 'unknown'
                        )
                        # Add 'unknown' to encoder if not present
                        if 'unknown' not in unique_values:
                            self.label_encoders[col].classes_ = np.append(
                                self.label_encoders[col].classes_, 'unknown'
                            )
                        df_encoded[col] = self.label_encoders[col].transform(df_encoded[col])
            
            elif self.categorical_encoding == 'onehot':
                if is_training:
                    dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
                    self.label_encoders[col] = list(dummies.columns)
                    df_encoded = pd.concat([df_encoded.drop(col, axis=1), dummies], axis=1)
                else:
                    dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
                    # Ensure same columns as training
                    for dummy_col in self.label_encoders[col]:
                        if dummy_col not in dummies.columns:
                            dummies[dummy_col] = 0
                    dummies = dummies[self.label_encoders[col]]
                    df_encoded = pd.concat([df_encoded.drop(col, axis=1), dummies], axis=1)
        
        return df_encoded
    
    def scale_numerical_features(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """Scale numerical features"""
        
        if self.numerical_scaling is None:
            return df
        
        df_scaled = df.copy()
        column_types = self.identify_column_types(df)
        numerical_cols = [col for col in column_types['numerical'] if col in df_scaled.columns]
        
        if len(numerical_cols) == 0:
            return df_scaled
        
        if is_training:
            if self.numerical_scaling == 'standard':
                self.scaler = StandardScaler()
            elif self.numerical_scaling == 'robust':
                self.scaler = RobustScaler()
            
            df_scaled[numerical_cols] = self.scaler.fit_transform(df_scaled[numerical_cols])
        else:
            if self.scaler is not None:
                df_scaled[numerical_cols] = self.scaler.transform(df_scaled[numerical_cols])
        
        return df_scaled
    
    def select_features(self, X: pd.DataFrame, y: pd.Series, is_training: bool = True) -> pd.DataFrame:
        """Perform feature selection"""
        
        if not self.feature_selection:
            return X
        
        if is_training:
            # Determine number of features to select
            if self.n_features is None:
                self.n_features = max(10, int(X.shape[1] * 0.8))
            else:
                self.n_features = min(self.n_features, X.shape[1])
            
            # Use mutual information for feature selection
            self.feature_selector = SelectKBest(score_func=mutual_info_classif, k=self.n_features)
            X_selected = self.feature_selector.fit_transform(X, y)
            
            # Store selected feature names
            self.selected_features = X.columns[self.feature_selector.get_support()].tolist()
            
            return pd.DataFrame(X_selected, columns=self.selected_features, index=X.index)
        else:
            if self.selected_features is not None:
                # Ensure all selected features are present
                missing_features = set(self.selected_features) - set(X.columns)
                if missing_features:
                    for feature in missing_features:
                        X[feature] = 0
                return X[self.selected_features]
            return X
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Fit preprocessor and transform training data"""
        
        # Separate features and target
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]
        
        # Store original feature names
        self.feature_names = X.columns.tolist()
        
        # Feature engineering
        X = self.create_features(X)
        
        # Encode categorical features
        X = self.encode_categorical_features(X, is_training=True)
        
        # Scale numerical features
        X = self.scale_numerical_features(X, is_training=True)
        
        # Feature selection
        X = self.select_features(X, y, is_training=True)
        
        return X, y
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted preprocessor"""
        
        # Separate features (target might not be present)
        if self.target_column in df.columns:
            X = df.drop(columns=[self.target_column])
        else:
            X = df.copy()
        
        # Feature engineering
        X = self.create_features(X)
        
        # Encode categorical features
        X = self.encode_categorical_features(X, is_training=False)
        
        # Scale numerical features
        X = self.scale_numerical_features(X, is_training=False)
        
        # Feature selection
        if self.target_column in df.columns:
            y = df[self.target_column]
            X = self.select_features(X, y, is_training=False)
        else:
            # For prediction data without target
            if self.selected_features is not None:
                missing_features = set(self.selected_features) - set(X.columns)
                if missing_features:
                    for feature in missing_features:
                        X[feature] = 0
                X = X[self.selected_features]
        
        return X
    
    def get_feature_importance_names(self) -> List[str]:
        """Get names of selected features for importance plotting"""
        return self.selected_features if self.selected_features else []

def prepare_data_for_xgboost(df: pd.DataFrame, 
                           target_column: str,
                           test_size: float = 0.2,
                           random_state: int = 42,
                           **preprocessor_kwargs) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, AdvancedPreprocessor]:
    """
    Complete data preparation pipeline for XGBoost
    
    Returns:
        X_train, X_test, y_train, y_test, preprocessor
    """
    
    # Initialize preprocessor
    preprocessor = AdvancedPreprocessor(target_column=target_column, **preprocessor_kwargs)
    
    # Split data first to avoid data leakage
    train_df, test_df = train_test_split(df, test_size=test_size, 
                                       random_state=random_state, 
                                       stratify=df[target_column])
    
    # Fit preprocessor on training data
    X_train, y_train = preprocessor.fit_transform(train_df)
    
    # Transform test data
    X_test = preprocessor.transform(test_df)
    y_test = test_df[target_column]
    
    print(f"Data preparation complete:")
    print(f"  Training set: {X_train.shape}")
    print(f"  Test set: {X_test.shape}")
    print(f"  Features selected: {len(preprocessor.get_feature_importance_names())}")
    
    return X_train, X_test, y_train, y_test, preprocessor
