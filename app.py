# I-M-P-O-R-T-S
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)

# Classification Models
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB

# Regression Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet

import os
from datetime import datetime
import requests

# Logger
def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")


# Session-State Initialization
if "df_clean" not in st.session_state:
    st.session_state.df_clean = None


# Folder Setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEANED_DIR = os.path.join(BASE_DIR, "data", "cleaned")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEANED_DIR, exist_ok=True)

# Page Config
st.set_page_config("End to End ML Platform", layout="wide")
st.title("End-to-End Machine Learning Platform")

# STEP 1: Data Ingestion
st.header("Step 1: Data Ingestion")

option = st.radio("Choose Data Source", ["Download Iris Dataset", "Upload CSV"])
df = None

if option == "Download Iris Dataset":
    if st.button("Download Dataset"):
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
        response = requests.get(url)
        raw_path = os.path.join(RAW_DIR, "iris.csv")

        with open(raw_path, "wb") as f:
            f.write(response.content)

        df = pd.read_csv(raw_path)
        st.success("Dataset downloaded successfully")

if option == "Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file:
        raw_path = os.path.join(RAW_DIR, uploaded_file.name)
        with open(raw_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        df = pd.read_csv(raw_path)
        st.success("File uploaded successfully")

# STEP 2: EDA
if df is not None:
    st.header("Step 2: Exploratory Data Analysis")

    st.dataframe(df.head())
    st.write("Shape:", df.shape)
    st.write("Missing Values:", df.isnull().sum())

    fig, ax = plt.subplots()
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="Blues", ax=ax)
    st.pyplot(fig)

# STEP 3: Data Cleaning
if df is not None:
    st.header("Step 3: Data Cleaning")

    strategy = st.selectbox(
        "Missing Value Strategy",
        ["Mean", "Median", "Drop Rows"]
    )

    df_clean = df.copy()

    if strategy == "Drop Rows":
        df_clean.dropna(inplace=True)
    else:
        for col in df_clean.select_dtypes(include=np.number):
            if strategy == "Mean":
                df_clean[col].fillna(df_clean[col].mean(), inplace=True)
            else:
                df_clean[col].fillna(df_clean[col].median(), inplace=True)

    st.session_state.df_clean = df_clean
    st.success("Data cleaning completed")


# STEP 4: Save Cleaned Dataset

if st.button("Save Cleaned Dataset"):
    if st.session_state.df_clean is None:
        st.error("No cleaned dataset available")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(CLEANED_DIR, f"cleaned_{timestamp}.csv")
        st.session_state.df_clean.to_csv(path, index=False)
        st.success(f"Dataset saved at {path}")


# STEP 5: Load Cleaned Dataset
st.header("Step 5: Load Cleaned Dataset")

files = os.listdir(CLEANED_DIR)
if not files:
    st.warning("No cleaned datasets found")
    st.stop()

selected_file = st.selectbox("Select Dataset", files)
df_model = pd.read_csv(os.path.join(CLEANED_DIR, selected_file))
st.dataframe(df_model.head())


# STEP 6: Train Model

st.header("Step 6: Model Training")

problem_type = st.selectbox("Select Problem Type", ["Classification", "Regression"])
target = st.selectbox("Select Target Column", df_model.columns)

y = df_model[target]
if y.dtype == "object":
    y = LabelEncoder().fit_transform(y)

X = df_model.drop(columns=[target])
X = X.select_dtypes(include=np.number)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42
)

# Model Selection
if problem_type == "Classification":
    model_name = st.selectbox(
        "Select Model",
        [
            "Logistic Regression",
            "KNN Classifier",
            "Decision Tree Classifier",
            "Random Forest Classifier",
            "SVC",
            "Naive Bayes"
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=300),
        "KNN Classifier": KNeighborsClassifier(),
        "Decision Tree Classifier": DecisionTreeClassifier(),
        "Random Forest Classifier": RandomForestClassifier(),
        "SVC": SVC(),
        "Naive Bayes": GaussianNB()
    }

    model = models[model_name]
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    st.success(f"Accuracy: {acc:.2f}")

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    st.pyplot(fig)

else:
    model_name = st.selectbox(
        "Select Model",
        [
            "Linear Regression",
            "Ridge",
            "Lasso",
            "ElasticNet",
            "KNN Regressor",
            "Decision Tree Regressor",
            "Random Forest Regressor",
            "SVR"
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(),
        "Lasso": Lasso(),
        "ElasticNet": ElasticNet(),
        "KNN Regressor": KNeighborsRegressor(),
        "Decision Tree Regressor": DecisionTreeRegressor(),
        "Random Forest Regressor": RandomForestRegressor(),
        "SVR": SVR()
    }

    model = models[model_name]
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    st.success(f"R² Score: {r2:.2f}")
    st.write(f"MAE: {mae:.2f}")
    st.write(f"MSE: {mse:.2f}")
    st.write(f"RMSE: {rmse:.2f}")

    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred, alpha=0.7)
    ax.plot([y_test.min(), y_test.max()],
            [y_test.min(), y_test.max()],
            "r--")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    st.pyplot(fig)
