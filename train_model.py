import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

def train_demand_model():
    print("Loading sales data...")
    if not os.path.exists('sales_history.csv'):
        print("Error: sales_history.csv not found.")
        return
        
    sales = pd.read_csv('sales_history.csv')
    sales['Date'] = pd.to_datetime(sales['Date'])
    
    print("Performing Feature Engineering...")
    # Add time-based features
    sales['Month'] = sales['Date'].dt.month
    sales['DayOfWeek'] = sales['Date'].dt.dayofweek
    sales['DayOfMonth'] = sales['Date'].dt.day
    
    # Convert ProductID to categorical numerical value
    sales['ProductID_Num'] = sales['ProductID'].astype('category').cat.codes
    product_mapping = dict(enumerate(sales['ProductID'].astype('category').cat.categories))
    
    X = sales[['ProductID_Num', 'Month', 'DayOfWeek', 'DayOfMonth']]
    y = sales['QuantitySold']
    
    print("Training Random Forest Regressor...")
    model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
    model.fit(X, y)
    
    print("Saving model and mappings...")
    joblib.dump({
        'model': model,
        'mapping': product_mapping
    }, 'demand_model.pkl')
    
    print("Training complete! Model saved as demand_model.pkl")

if __name__ == "__main__":
    train_demand_model()
