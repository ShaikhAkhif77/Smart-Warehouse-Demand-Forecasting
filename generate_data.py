import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Set random seed for reproducibility
np.random.seed(42)

def generate_warehouse_data(output_dir="."):
    print("Generating synthetic warehouse data...")
    
    # 1. Generate Products Data
    num_products = 50
    categories = ['Electronics', 'Clothing', 'Home Appliances', 'Office Supplies']
    
    products = []
    for i in range(1, num_products + 1):
        product_id = f"PRD{i:03d}"
        category = np.random.choice(categories)
        
        # Assign price and cost based on category
        if category == 'Electronics':
            price = np.random.uniform(500, 2000)
        elif category == 'Home Appliances':
            price = np.random.uniform(100, 800)
        elif category == 'Clothing':
            price = np.random.uniform(15, 100)
        else:
            price = np.random.uniform(5, 50)
            
        cost = price * np.random.uniform(0.4, 0.7) # Profit margin 30-60%
        weight_kg = np.random.uniform(0.1, 20.0)
        
        products.append({
            'ProductID': product_id,
            'ProductName': f"{category} Item {i}",
            'Category': category,
            'UnitCost': round(cost, 2),
            'UnitPrice': round(price, 2),
            'Weight_kg': round(weight_kg, 2)
        })
    
    df_products = pd.DataFrame(products)
    
    # 2. Generate Inventory Data
    inventory = []
    for idx, row in df_products.iterrows():
        # High value items have lower stock, low value have higher stock
        if row['UnitPrice'] > 500:
            current_stock = np.random.randint(10, 50)
            reorder_point = np.random.randint(5, 15)
        else:
            current_stock = np.random.randint(100, 500)
            reorder_point = np.random.randint(30, 100)
            
        inventory.append({
            'ProductID': row['ProductID'],
            'CurrentStock': current_stock,
            'ReorderPoint': reorder_point,
            'SupplierLeadTime_Days': np.random.randint(2, 14)
        })
        
    df_inventory = pd.DataFrame(inventory)
    
    # 3. Generate Historical Sales Data (2 years of daily data)
    start_date = datetime.now() - timedelta(days=730)
    sales = []
    
    # Simulate seasonal trends for some categories
    for day in range(730):
        current_date = start_date + timedelta(days=day)
        month = current_date.month
        day_of_week = current_date.weekday()
        
        for idx, row in df_products.iterrows():
            # Base daily probability of a sale
            prob_sale = 0.8 if row['UnitPrice'] < 100 else 0.4
            
            if np.random.rand() < prob_sale:
                # Base demand
                if row['UnitPrice'] > 500:
                    qty = np.random.randint(1, 4)
                else:
                    qty = np.random.randint(1, 20)
                
                # Seasonality effects
                if row['Category'] == 'Electronics' and month in [11, 12]: # Holiday season
                    qty = int(qty * 1.5)
                if row['Category'] == 'Clothing' and month in [6, 7, 8]: # Summer clothes
                    qty = int(qty * 1.2)
                    
                # Weekend effect
                if day_of_week in [5, 6]:
                    qty = int(qty * 1.1)
                
                sales.append({
                    'Date': current_date.strftime('%Y-%m-%d'),
                    'ProductID': row['ProductID'],
                    'QuantitySold': qty,
                    'TotalRevenue': round(qty * row['UnitPrice'], 2)
                })
                
    df_sales = pd.DataFrame(sales)
    
    # Save to CSV
    os.makedirs(output_dir, exist_ok=True)
    df_products.to_csv(os.path.join(output_dir, 'products.csv'), index=False)
    df_inventory.to_csv(os.path.join(output_dir, 'inventory.csv'), index=False)
    df_sales.to_csv(os.path.join(output_dir, 'sales_history.csv'), index=False)
    
    print(f"Data generation complete!")
    print(f"- {len(df_products)} Products created")
    print(f"- {len(df_inventory)} Inventory records created")
    print(f"- {len(df_sales)} Sales records created")

if __name__ == "__main__":
    generate_warehouse_data()
