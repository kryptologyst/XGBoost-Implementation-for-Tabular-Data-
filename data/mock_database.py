"""
Mock Database Generator for XGBoost Tabular Data Project
Creates realistic datasets for different domains (finance, healthcare, marketing, etc.)
"""

import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime, timedelta
from typing import Tuple, Dict, Any
import os

class MockDataGenerator:
    """Generate realistic mock datasets for different domains"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        np.random.seed(random_state)
    
    def generate_financial_data(self, n_samples: int = 10000) -> pd.DataFrame:
        """Generate financial/credit risk dataset"""
        
        # Customer demographics
        age = np.random.normal(45, 15, n_samples).clip(18, 80)
        income = np.random.lognormal(10.5, 0.8, n_samples).clip(20000, 500000)
        employment_years = np.random.exponential(5, n_samples).clip(0, 40)
        
        # Financial metrics
        credit_score = np.random.normal(650, 100, n_samples).clip(300, 850)
        debt_to_income = np.random.beta(2, 5, n_samples) * 0.8
        num_credit_cards = np.random.poisson(3, n_samples).clip(0, 15)
        
        # Loan details
        loan_amount = np.random.lognormal(9.5, 0.7, n_samples).clip(1000, 100000)
        loan_term = np.random.choice([12, 24, 36, 48, 60], n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1])
        
        # Geographic and categorical
        states = ['CA', 'NY', 'TX', 'FL', 'IL', 'PA', 'OH', 'GA', 'NC', 'MI']
        state = np.random.choice(states, n_samples)
        home_ownership = np.random.choice(['RENT', 'OWN', 'MORTGAGE'], n_samples, p=[0.3, 0.2, 0.5])
        
        # Create target variable (loan default) with realistic correlations
        default_prob = (
            0.1 + 
            0.3 * (credit_score < 600) +
            0.2 * (debt_to_income > 0.4) +
            0.15 * (income < 30000) +
            0.1 * (age < 25) +
            np.random.normal(0, 0.05, n_samples)
        ).clip(0, 1)
        
        default = np.random.binomial(1, default_prob, n_samples)
        
        return pd.DataFrame({
            'age': age.astype(int),
            'income': income.round(2),
            'employment_years': employment_years.round(1),
            'credit_score': credit_score.astype(int),
            'debt_to_income_ratio': debt_to_income.round(3),
            'num_credit_cards': num_credit_cards,
            'loan_amount': loan_amount.round(2),
            'loan_term_months': loan_term,
            'state': state,
            'home_ownership': home_ownership,
            'default': default
        })
    
    def generate_marketing_data(self, n_samples: int = 8000) -> pd.DataFrame:
        """Generate customer conversion/churn dataset"""
        
        # Customer behavior
        website_visits = np.random.poisson(15, n_samples)
        pages_per_visit = np.random.gamma(2, 2, n_samples).clip(1, 50)
        avg_session_duration = np.random.exponential(300, n_samples).clip(10, 3600)  # seconds
        
        # Engagement metrics
        email_opens = np.random.poisson(8, n_samples)
        email_clicks = np.random.binomial(email_opens, 0.3)
        social_media_follows = np.random.poisson(2, n_samples)
        
        # Demographics
        age = np.random.normal(35, 12, n_samples).clip(18, 70)
        gender = np.random.choice(['M', 'F', 'Other'], n_samples, p=[0.48, 0.48, 0.04])
        device_type = np.random.choice(['Mobile', 'Desktop', 'Tablet'], n_samples, p=[0.6, 0.35, 0.05])
        
        # Purchase history
        previous_purchases = np.random.poisson(3, n_samples)
        total_spent = np.random.gamma(2, 50, n_samples) * (previous_purchases + 1)
        
        # Create conversion target
        conversion_prob = (
            0.05 +
            0.3 * (email_clicks > 5) +
            0.2 * (website_visits > 20) +
            0.15 * (previous_purchases > 2) +
            0.1 * (avg_session_duration > 180) +
            np.random.normal(0, 0.03, n_samples)
        ).clip(0, 1)
        
        conversion = np.random.binomial(1, conversion_prob, n_samples)
        
        return pd.DataFrame({
            'age': age.astype(int),
            'gender': gender,
            'device_type': device_type,
            'website_visits': website_visits,
            'pages_per_visit': pages_per_visit.round(1),
            'avg_session_duration': avg_session_duration.round(0),
            'email_opens': email_opens,
            'email_clicks': email_clicks,
            'social_media_follows': social_media_follows,
            'previous_purchases': previous_purchases,
            'total_spent': total_spent.round(2),
            'conversion': conversion
        })
    
    def generate_healthcare_data(self, n_samples: int = 5000) -> pd.DataFrame:
        """Generate healthcare/medical outcome dataset"""
        
        # Patient demographics
        age = np.random.normal(55, 20, n_samples).clip(18, 95)
        gender = np.random.choice(['M', 'F'], n_samples, p=[0.45, 0.55])
        bmi = np.random.normal(26, 5, n_samples).clip(15, 50)
        
        # Vital signs
        systolic_bp = np.random.normal(130, 20, n_samples).clip(90, 200)
        diastolic_bp = np.random.normal(80, 15, n_samples).clip(60, 120)
        heart_rate = np.random.normal(72, 12, n_samples).clip(50, 120)
        
        # Lab values
        cholesterol = np.random.normal(200, 40, n_samples).clip(120, 400)
        glucose = np.random.normal(100, 25, n_samples).clip(70, 300)
        
        # Lifestyle factors
        smoking = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
        exercise_hours_week = np.random.gamma(2, 2, n_samples).clip(0, 20)
        
        # Medical history
        family_history = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
        medications = np.random.poisson(2, n_samples)
        
        # Create health outcome target (e.g., cardiovascular event)
        risk_prob = (
            0.02 +
            0.4 * (age > 65) +
            0.3 * (systolic_bp > 140) +
            0.2 * (cholesterol > 240) +
            0.25 * smoking +
            0.15 * (bmi > 30) +
            0.1 * family_history +
            np.random.normal(0, 0.02, n_samples)
        ).clip(0, 1)
        
        health_event = np.random.binomial(1, risk_prob, n_samples)
        
        return pd.DataFrame({
            'age': age.astype(int),
            'gender': gender,
            'bmi': bmi.round(1),
            'systolic_bp': systolic_bp.round(0),
            'diastolic_bp': diastolic_bp.round(0),
            'heart_rate': heart_rate.round(0),
            'cholesterol': cholesterol.round(0),
            'glucose': glucose.round(0),
            'smoking': smoking,
            'exercise_hours_week': exercise_hours_week.round(1),
            'family_history': family_history,
            'medications': medications,
            'health_event': health_event
        })

def create_sqlite_database(db_path: str = "data/mock_data.db"):
    """Create SQLite database with all mock datasets"""
    
    # Create data directory if it doesn't exist
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    
    generator = MockDataGenerator()
    
    # Generate datasets
    financial_data = generator.generate_financial_data()
    marketing_data = generator.generate_marketing_data()
    healthcare_data = generator.generate_healthcare_data()
    
    # Create SQLite database
    conn = sqlite3.connect(db_path)
    
    # Save datasets to database
    financial_data.to_sql('financial_data', conn, if_exists='replace', index=False)
    marketing_data.to_sql('marketing_data', conn, if_exists='replace', index=False)
    healthcare_data.to_sql('healthcare_data', conn, if_exists='replace', index=False)
    
    conn.close()
    
    print(f"Mock database created at: {db_path}")
    print(f"Tables created:")
    print(f"  - financial_data: {len(financial_data)} records")
    print(f"  - marketing_data: {len(marketing_data)} records") 
    print(f"  - healthcare_data: {len(healthcare_data)} records")
    
    return db_path

def load_dataset(dataset_name: str, db_path: str = "data/mock_data.db") -> pd.DataFrame:
    """Load a specific dataset from the SQLite database"""
    
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(f"SELECT * FROM {dataset_name}", conn)
    conn.close()
    
    return df

if __name__ == "__main__":
    # Create the mock database
    create_sqlite_database()
