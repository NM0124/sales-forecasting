# importing the required libraries
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# importing the machine learning model
from xgboost import XGBRegressor

# importing evaluation metrics
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

# importing clustering and anomaly detection models
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest

# importing preprocessing and dimensionality reduction techniques
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# loading the dataset
data = pd.read_csv("train.csv")

# converting the order date to datetime format
data["Order Date"] = pd.to_datetime(data["Order Date"], format="%d/%m/%Y")

# extracting the year and month from the order date
data["Year"] = data["Order Date"].dt.year
data["Month"] = data["Order Date"].dt.month

# creating the dashboard title in the sidebar
st.sidebar.title("Sales Forecasting Dashboard")

# creating navigation for different dashboard pages
page = st.sidebar.radio("Select Page", ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"])

if page == "Sales Overview":

    # displaying the page title
    st.title("Sales Overview Dashboard")

    # calculating the total sales for each year
    yearly_sales = data.groupby(data["Year"])["Sales"].sum()
    
    # plotting yearly sales
    fig, ax = plt.subplots(figsize=(8,4))
    yearly_sales.plot(kind="bar",ax=ax)
    ax.set_title("Total Sales by Year")
    st.pyplot(fig)

    # calculating monthly sales
    monthly_sales = data.groupby(pd.Grouper(key="Order Date",freq="ME"))["Sales"].sum()
    
    # plotting monthly sales trend
    fig, ax = plt.subplots(figsize=(10,4))
    monthly_sales.plot(ax=ax)
    ax.set_title("Monthly Sales Trend")
    st.pyplot(fig)

    # creating filters for region and category
    selected_region = st.selectbox("Select Region",data["Region"].unique())
    selected_category = st.selectbox("Select Category",data["Category"].unique())
    
    # filtering the dataset based on user selections
    filtered = data[(data["Region"]==selected_region) & (data["Category"]==selected_category)]
    
    st.write(filtered)

elif page == "Forecast Explorer":

    # displaying the page title
    st.title("Forecast Explorer")

    # allowing the user to forecast by category or region
    forecast_type = st.selectbox("Forecast By",["Category", "Region"])

    # filtering the dataset based on the selected category or region
    if forecast_type == "Category":
        selected = st.selectbox("Select Category",sorted(data["Category"].unique()))
        filtered_data = data[data["Category"] == selected]

    else:
        selected = st.selectbox("Select Region",sorted(data["Region"].unique()))
        filtered_data = data[data["Region"] == selected]

    # selecting the forecast horizon
    months = st.slider("Forecast Horizon (Months)", 1, 3, 3)

    # calculating monthly sales
    monthly_sales = (filtered_data.groupby(["Year", "Month"])["Sales"].sum().reset_index())
    
    # creating a datetime index for the monthly sales
    monthly_sales["Date"] = pd.to_datetime(monthly_sales["Year"].astype(str) + "-" + monthly_sales["Month"].astype(str))
    monthly_sales = monthly_sales.set_index("Date")
    
    # creating a copy of the monthly sales data
    xgb_data = monthly_sales[["Sales"]].copy()

    # creating lag features
    xgb_data["Lag_1"] = xgb_data["Sales"].shift(1)
    xgb_data["Lag_2"] = xgb_data["Sales"].shift(2)
    xgb_data["Lag_3"] = xgb_data["Sales"].shift(3)

    # calculating the rolling mean
    xgb_data["Rolling_Mean"] = (xgb_data["Sales"].rolling(3).mean())

    # extracting month and quarter features
    xgb_data["Month"] = xgb_data.index.month
    xgb_data["Quarter"] = xgb_data.index.quarter

    # creating a season feature
    def get_season(month):
        if month in [12,1,2]:
            return 1
        elif month in [3,4,5]:
            return 2
        elif month in [6,7,8]:
            return 3
        else:
            return 4
    xgb_data["Season"] = (xgb_data["Month"].apply(get_season))
    
    # removing rows with missing values
    xgb_data = xgb_data.dropna()

    # separating features and target variable
    X = xgb_data.drop("Sales", axis=1)
    y = xgb_data["Sales"]

    # splitting the data into training and testing sets
    X_train = X[:-3]
    X_test = X[-3:]
    y_train = y[:-3]
    y_test = y[-3:]

     # building the XGBoost forecasting model
    model = XGBRegressor(random_state=42)

    # training the model
    model.fit(X_train, y_train)

    # generating predictions
    predictions = model.predict(X_test)

    # calculating evaluation metrics
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    # displaying the forecast heading
    st.subheader(f"{months}-Month Forecast")

    # selecting the forecast based on the chosen horizon
    forecast = predictions[:months]

    # creating a forecast table
    forecast_df = pd.DataFrame({"Month": y_test.index[:months], "Forecasted Sales": forecast})

    # displaying the forecast table
    st.dataframe(forecast_df)

    # plotting the actual and forecasted sales
    fig, ax = plt.subplots(figsize=(13,5))
    ax.plot(y_test.index[:months], y_test.values[:months], marker="o", label="Actual")
    ax.plot(y_test.index[:months], forecast, marker="o", label="Forecast")

    # adding chart title and axis labels
    ax.set_title(f"{selected} Sales Forecast")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")

    # displaying the legend
    ax.legend()

    # displaying the chart
    st.pyplot(fig)

    # displaying the evaluation metrics
    st.write(f"**MAE:** {mae:.2f}")
    st.write(f"**RMSE:** {rmse:.2f}")
    
elif page == "Anomaly Report":

    # displaying the page title
    st.title("Sales Anomaly Report")

    # calculating weekly sales
    weekly_sales = (data.groupby("Order Date")["Sales"].sum().resample("W").sum())
    
    # creating a dataframe for anomaly detection
    weekly_anomaly_data = weekly_sales.reset_index()
    weekly_anomaly_data.columns = ["Order Date", "Sales"]
    
    # building the Isolation Forest model
    model = IsolationForest(contamination=0.05, random_state=42)

    # detecting anomalies in weekly sales
    weekly_anomaly_data["Anomaly"] = model.fit_predict(weekly_anomaly_data[["Sales"]])

    # extracting the detected anomalies
    anomalies = weekly_anomaly_data[weekly_anomaly_data["Anomaly"] == -1]

    # separating high and low anomalies
    high_anomalies = anomalies[anomalies["Sales"] > weekly_anomaly_data["Sales"].mean()]
    low_anomalies = anomalies[anomalies["Sales"] <= weekly_anomaly_data["Sales"].mean()]

    # plotting weekly sales
    fig, ax = plt.subplots(figsize=(12,6))
    ax.plot(weekly_anomaly_data["Order Date"],weekly_anomaly_data["Sales"],label="Weekly Sales")
    
    # marking high anomalies
    ax.scatter(high_anomalies["Order Date"],high_anomalies["Sales"],color="green",s=80,label="High Anomaly")

    # marking low anomalies
    ax.scatter(low_anomalies["Order Date"],low_anomalies["Sales"],color="orange",s=80,label="Low Anomaly")

    # adding chart title and axis labels
    ax.set_title("Weekly Sales Anomaly Detection")
    ax.set_xlabel("Week")
    ax.set_ylabel("Sales")

    # displaying gridlines and legend
    ax.grid(True)
    ax.legend()

    # displaying the chart
    st.pyplot(fig)

    # displaying the anomaly table
    st.subheader("Detected Anomalies")
    anomaly_table = anomalies[["Order Date", "Sales"]].copy()

    # classifying anomalies as high or low
    anomaly_table["Type"] = anomaly_table["Sales"].apply(lambda x: "High" if x > weekly_anomaly_data["Sales"].mean()else "Low")

    # displaying the anomaly details
    st.dataframe(anomaly_table.sort_values("Order Date"))

elif page == "Product Demand Segments":

    # displaying the page title
    st.title("Product Demand Segments")

    # calculating total sales for each sub-category
    subcategory_data = data.groupby("Sub-Category")["Sales"].sum().to_frame("Total_Sales")

    # calculating the average order value
    subcategory_data["Average_Order_Value"] = (
        data.groupby("Sub-Category")["Sales"].mean()
    )

    # calculating monthly sales for each sub-category
    monthly_sales = (data.groupby(["Sub-Category", "Year", "Month"])["Sales"].sum().reset_index())

    # calculating sales volatility
    subcategory_data["Sales_Volatility"] = (monthly_sales.groupby("Sub-Category")["Sales"].std())

    # calculating yearly sales
    yearly_sales = (data.groupby(["Sub-Category", "Year"])["Sales"].sum().unstack(fill_value=0))

    # calculating the average yearly growth rate
    subcategory_data["Growth_Rate"] = (yearly_sales.pct_change(axis=1).mean(axis=1)*100)

    # replacing missing values with zero
    subcategory_data = subcategory_data.fillna(0)
    
    # selecting features for clustering
    features = subcategory_data[["Total_Sales","Average_Order_Value","Growth_Rate","Sales_Volatility"]]

    # standardizing the selected features
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    
    # building the K-Means clustering model
    kmeans = KMeans(n_clusters=4,random_state=42,n_init=10)

    # assigning each sub-category to a cluster
    subcategory_data["Cluster"] = kmeans.fit_predict(scaled_features)
    
    # assigning meaningful labels to each cluster
    cluster_labels = {0: "High Volume, High Value Products",1: "Low Volume, Stable Demand",2: "High Volume, Stable Demand",3: "Growing Demand"}
    subcategory_data["Demand_Group"] = (subcategory_data["Cluster"].map(cluster_labels))

    # reducing the features to two principal components
    pca = PCA(n_components=2)
    pca_features = pca.fit_transform(scaled_features)

    # creating a dataframe for visualization
    pca_df = pd.DataFrame(pca_features,columns=["PC1","PC2"])
    pca_df["Cluster"] = subcategory_data["Cluster"].values
    pca_df["Sub-Category"] = subcategory_data.index

    # displaying the cluster visualization
    st.subheader("Product Demand Segmentation")
    fig, ax = plt.subplots(figsize=(10,6))
    scatter = ax.scatter(pca_df["PC1"],pca_df["PC2"],c=pca_df["Cluster"],cmap="viridis",s=150)

    # displaying the sub-category names
    for i in range(len(pca_df)):
        ax.text(pca_df["PC1"][i],pca_df["PC2"][i],pca_df["Sub-Category"][i],fontsize=9)

    # adding chart title, axis labels and grid
    ax.set_title("Product Demand Segmentation using PCA")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.grid(True)

    # displaying the cluster legend
    legend = ax.legend(*scatter.legend_elements(),title="Cluster")
    ax.add_artist(legend)

    # displaying the chart
    st.pyplot(fig)

    # displaying the demand group table
    st.subheader("Sub-Categories and Demand Groups")
    display_table = subcategory_data[["Total_Sales","Average_Order_Value","Growth_Rate","Sales_Volatility","Demand_Group"]]

    # displaying the clustered sub-category details
    st.dataframe(display_table)