import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Customer Segmentation App", layout="wide")

st.title("📊 Customer Segmentation using Clustering")

# File upload
uploaded_file = st.file_uploader("Upload your E-commerce CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, encoding='ISO-8859-1')
else:
    st.warning("⚠️ No file uploaded. Using sample dataset instead.")
    df = pd.read_csv("data.csv", encoding='ISO-8859-1')  # <-- Make sure this file exists in the same folder as app.py

# Show raw data
st.subheader("Raw Data")
st.write(df.head())

# Drop missing CustomerIDs
df = df.dropna(subset=['CustomerID'])

# Feature Engineering
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
customer_df = df.groupby('CustomerID').agg({
    'InvoiceNo': 'nunique',
    'Quantity': 'sum',
    'TotalPrice': 'sum'
}).reset_index()

customer_df.columns = ['CustomerID', 'NumOrders', 'TotalQuantity', 'TotalSpend']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(customer_df[['NumOrders', 'TotalQuantity', 'TotalSpend']])

# Choose number of clusters
k = st.slider("Select number of clusters", min_value=2, max_value=10, value=4)

# Apply KMeans
kmeans = KMeans(n_clusters=k, random_state=42)
customer_df['Cluster'] = kmeans.fit_predict(X_scaled)

# Clustered data
st.subheader("📋 Clustered Data")
st.write(customer_df.head())

# Cluster Summary
st.subheader("📈 Cluster Summary")
st.write(customer_df.groupby('Cluster').agg({
    'NumOrders': 'mean',
    'TotalQuantity': 'mean',
    'TotalSpend': 'mean',
    'CustomerID': 'count'
}).rename(columns={'CustomerID': 'NumCustomers'}))

# Plot
st.subheader("🖼️ Cluster Visualization")
fig, ax = plt.subplots()
sns.scatterplot(data=customer_df, x='TotalSpend', y='TotalQuantity', hue='Cluster', palette='Set2', ax=ax)
st.pyplot(fig)
