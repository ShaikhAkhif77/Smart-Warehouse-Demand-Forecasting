import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from datetime import datetime, timedelta
import os

# Page config
st.set_page_config(page_title="Smart Warehouse Analytics", page_icon="📦", layout="wide")

st.title("📦 Smart Warehouse & Demand Forecasting")

# Load data
@st.cache_data
def load_data():
    try:
        products = pd.read_csv("products.csv")
        inventory = pd.read_csv("inventory.csv")
        sales = pd.read_csv("sales_history.csv")
        sales['Date'] = pd.to_datetime(sales['Date'])
        return products, inventory, sales
    except FileNotFoundError:
        return None, None, None

products, inventory, sales = load_data()

if products is None:
    st.error("Data not found. Please run `generate_data.py` first.")
    st.stop()

# Merge data for easier analysis
merged_df = inventory.merge(products, on='ProductID')

# Load Model
@st.cache_resource
def load_model():
    try:
        return joblib.load('demand_model.pkl')
    except:
        return None

model_data = load_model()

# Create Tabs
tab1, tab2, tab3 = st.tabs(["📊 Analytics (Data Analyst)", "🧠 Demand Forecast (ML)", "🤖 AI Assistant (Local)"])

with tab1:
    st.header("Warehouse Analytics Dashboard")
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    total_inventory_value = (merged_df['CurrentStock'] * merged_df['UnitCost']).sum()
    low_stock_items = merged_df[merged_df['CurrentStock'] <= merged_df['ReorderPoint']]
    
    col1.metric("Total Products", len(products))
    col2.metric("Inventory Value", f"${total_inventory_value:,.2f}")
    col3.metric("Low Stock Items", len(low_stock_items), delta_color="inverse")
    col4.metric("Total Revenue (Historical)", f"${sales['TotalRevenue'].sum():,.2f}")
    
    st.markdown("---")
    
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.subheader("Inventory by Category")
        cat_inventory = merged_df.groupby('Category')['CurrentStock'].sum().reset_index()
        fig1 = px.pie(cat_inventory, values='CurrentStock', names='Category', hole=0.4)
        st.plotly_chart(fig1, use_container_width=True)
        
    with col_chart2:
        st.subheader("Low Stock Alerts")
        if not low_stock_items.empty:
            alert_df = low_stock_items[['ProductID', 'ProductName', 'CurrentStock', 'ReorderPoint']]
            st.dataframe(alert_df, use_container_width=True, hide_index=True)
        else:
            st.success("All products have sufficient stock!")

    st.subheader("ABC Analysis (Revenue Based)")
    # Calculate revenue per product
    product_revenue = sales.groupby('ProductID')['TotalRevenue'].sum().reset_index()
    product_revenue = product_revenue.sort_values(by='TotalRevenue', ascending=False)
    product_revenue['Cumulative%'] = product_revenue['TotalRevenue'].cumsum() / product_revenue['TotalRevenue'].sum() * 100
    
    def assign_abc(pct):
        if pct <= 70: return 'A (High Value)'
        elif pct <= 90: return 'B (Medium Value)'
        else: return 'C (Low Value)'
        
    product_revenue['ABC_Class'] = product_revenue['Cumulative%'].apply(assign_abc)
    abc_merged = product_revenue.merge(products[['ProductID', 'ProductName', 'Category']], on='ProductID')
    
    fig_abc = px.bar(abc_merged, x='ProductName', y='TotalRevenue', color='ABC_Class', 
                     title="Product Revenue Distribution (ABC Analysis)",
                     color_discrete_map={'A (High Value)': '#2ca02c', 'B (Medium Value)': '#ff7f0e', 'C (Low Value)': '#1f77b4'})
    st.plotly_chart(fig_abc, use_container_width=True)

with tab2:
    st.header("Future Demand Forecasting")
    if model_data:
        st.write("Using Random Forest ML model to predict product demand for the next 7 days.")
        
        selected_product = st.selectbox("Select Product to Forecast", products['ProductName'].tolist())
        prod_id = products[products['ProductName'] == selected_product]['ProductID'].values[0]
        
        # Prepare future dates
        today = datetime.now()
        future_dates = [today + timedelta(days=i) for i in range(1, 8)]
        
        # We need the categorical code for ProductID
        prod_mapping = model_data['mapping']
        # Reverse mapping: value to key
        reverse_mapping = {v: k for k, v in prod_mapping.items()}
        
        if prod_id in reverse_mapping:
            prod_num = reverse_mapping[prod_id]
            
            future_X = pd.DataFrame({
                'ProductID_Num': [prod_num]*7,
                'Month': [d.month for d in future_dates],
                'DayOfWeek': [d.weekday() for d in future_dates],
                'DayOfMonth': [d.day for d in future_dates]
            })
            
            predictions = model_data['model'].predict(future_X)
            
            forecast_df = pd.DataFrame({
                'Date': [d.strftime('%Y-%m-%d') for d in future_dates],
                'Predicted_Demand': np.round(predictions).astype(int)
            })
            
            col_f1, col_f2 = st.columns([1, 2])
            with col_f1:
                st.dataframe(forecast_df, hide_index=True)
                
            with col_f2:
                fig_forecast = px.line(forecast_df, x='Date', y='Predicted_Demand', markers=True, title=f"Demand Forecast for {selected_product}")
                st.plotly_chart(fig_forecast, use_container_width=True)
        else:
            st.error("Model mapping error for this product.")
            
    else:
        st.warning("Model not found. Please run `train_model.py` first.")

with tab3:
    st.header("🤖 AI Expert (Local Rule-Based)")
    st.write("Ask questions about the warehouse data without needing an API key!")
    st.caption("Hint: Try asking about 'low stock', 'top products', 'categories', or 'revenue'.")
    
    query = st.text_input("Type your question here:")
    
    if query:
        query_lower = query.lower()
        
        with st.chat_message("user"):
            st.write(query)
            
        with st.chat_message("assistant"):
            if "out of stock" in query_lower or "low stock" in query_lower or "empty" in query_lower:
                out_of_stock = merged_df[merged_df['CurrentStock'] <= merged_df['ReorderPoint']]
                if not out_of_stock.empty:
                    st.write(f"I found **{len(out_of_stock)}** items running dangerously low on stock:")
                    st.dataframe(out_of_stock[['ProductName', 'Category', 'CurrentStock', 'ReorderPoint']], hide_index=True)
                else:
                    st.write("Great news! No items are currently low on stock.")
                    
            elif "top" in query_lower and ("product" in query_lower or "item" in query_lower):
                st.write("Here are the **Top 5 Products** by historical revenue:")
                top_products = sales.groupby('ProductID')['TotalRevenue'].sum().reset_index()
                top_products = top_products.merge(products, on='ProductID').sort_values('TotalRevenue', ascending=False).head(5)
                st.dataframe(top_products[['ProductName', 'Category', 'TotalRevenue']], hide_index=True)
                
            elif "revenue" in query_lower or "sales" in query_lower or "earn" in query_lower:
                total_rev = sales['TotalRevenue'].sum()
                st.write(f"The total historical revenue generated is **${total_rev:,.2f}**.")
                
            elif "category" in query_lower or "categories" in query_lower:
                cat_count = products['Category'].value_counts().reset_index()
                cat_count.columns = ['Category', 'Number of Products']
                st.write("Here is the breakdown of products by category:")
                st.dataframe(cat_count, hide_index=True)
                
            elif "hello" in query_lower or "hi" in query_lower:
                st.write("Hello! I am your Smart Warehouse Assistant. You can ask me about stock levels, revenues, or top products.")
                
            else:
                st.write("I am a simple rule-based AI right now. Try asking me one of these:")
                st.write("- *Which items are low in stock?*")
                st.write("- *Show me the top products.*")
                st.write("- *What is the total revenue?*")
                st.write("- *How many categories do we have?*")
