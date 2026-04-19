import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import json

from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from utils import prepare_input

# -------------------------------
# LOAD MODEL + FEATURES
# -------------------------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

with open("features.json") as f:
    FEATURES = json.load(f)

st.set_page_config(page_title="Cancer Prediction App", layout="wide")

st.title("🧬 Cancer Prediction & Analysis Dashboard")

# -------------------------------
# LOAD SAMPLE DATA (OPTIONAL)
# -------------------------------
df = None

try:
    df = pd.read_csv("sample_data.csv")
except:
    st.warning("⚠️ Sample dataset not found. Please upload CSV for analysis.")

# -------------------------------
# SIDEBAR DATA OPTIONS
# -------------------------------
st.sidebar.header("📂 Data Options")

data_source = st.sidebar.radio(
    "Choose Data Source",
    ["Manual Input", "Select from Dataset", "Upload CSV"]
)

sample = None

# -------------------------------
# OPTION 1: SELECT FROM DATASET
# -------------------------------
if data_source == "Select from Dataset":

    if df is not None:
        st.subheader("📊 Dataset Preview")
        st.dataframe(df.head())

        idx = st.selectbox("Select Sample Index", df.index)
        sample = df.loc[idx]

        st.write("### 🔍 Selected Sample")
        st.write(sample)
    else:
        st.warning("No dataset available")

# -------------------------------
# OPTION 2: UPLOAD CSV
# -------------------------------
elif data_source == "Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV file")

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        st.subheader("📊 Uploaded Data Preview")
        st.dataframe(df.head())

        sample = df.iloc[0]

# -------------------------------
# INPUT FEATURES
# -------------------------------
st.sidebar.header("🧪 Input Features")

input_data = prepare_input(sample, FEATURES, st.sidebar)

# -------------------------------
# PREDICTION
# -------------------------------
if st.button("Predict"):

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)

    result = "Malignant" if prediction[0] == 1 else "Benign"

    st.subheader("🔍 Prediction Result")
    st.success(result)

    st.subheader("📊 Confidence Score")
    st.write(f"Malignant: {probability[0][1]:.3f}")
    st.write(f"Benign: {probability[0][0]:.3f}")

# -------------------------------
# BATCH PREDICTION
# -------------------------------
if df is not None and st.checkbox("Run Batch Prediction"):

    st.subheader("📊 Batch Prediction Results")

    try:
        clean_df = df.copy()

        # Ensure only required features
        clean_df = clean_df[FEATURES]

        scaled = scaler.transform(clean_df)
        preds = model.predict(scaled)

        df["Prediction"] = ["Malignant" if p == 1 else "Benign" for p in preds]

        st.dataframe(df)

    except Exception as e:
        st.error(f"Error in batch prediction: {e}")

# -------------------------------
# ANALYSIS SECTION
# -------------------------------
st.header("📈 Data & Model Analysis")

if df is not None:

    df_clean = df.copy()

    # Encode target if present
    if "Diagnosis" in df_clean.columns:
        df_clean["Diagnosis"] = df_clean["Diagnosis"].map({"M": 1, "B": 0})

    # Only proceed if Diagnosis exists
    if "Diagnosis" in df_clean.columns:

        try:
            X = df_clean[FEATURES]
            y = df_clean["Diagnosis"]

            X_scaled = scaler.transform(X)
            y_pred = model.predict(X_scaled)
            probs = model.predict_proba(X_scaled)[:, 1]

            # -------------------------------
            # CONFUSION MATRIX
            # -------------------------------
            if st.checkbox("Show Confusion Matrix"):
                st.subheader("📊 Confusion Matrix")

                cm = confusion_matrix(y, y_pred)

                fig, ax = plt.subplots()
                sns.heatmap(cm, annot=True, fmt="d", ax=ax)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")

                st.pyplot(fig)

            # -------------------------------
            # ROC CURVE
            # -------------------------------
            if st.checkbox("Show ROC Curve"):
                st.subheader("📉 ROC Curve")

                fpr, tpr, _ = roc_curve(y, probs)
                roc_auc = auc(fpr, tpr)

                fig, ax = plt.subplots()
                ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
                ax.plot([0, 1], [0, 1], linestyle="--")
                ax.legend()

                st.pyplot(fig)

            # -------------------------------
            # PRECISION-RECALL CURVE
            # -------------------------------
            if st.checkbox("Show Precision-Recall Curve"):
                st.subheader("📈 Precision-Recall Curve")

                precision, recall, _ = precision_recall_curve(y, probs)

                fig, ax = plt.subplots()
                ax.plot(recall, precision)

                st.pyplot(fig)

        except Exception as e:
            st.error(f"Analysis error: {e}")

    # -------------------------------
    # FEATURE DISTRIBUTION
    # -------------------------------
    if st.checkbox("Show Feature Distribution"):
        st.subheader("📊 Feature Distribution")

        feature = st.selectbox("Select Feature", FEATURES)

        try:
            fig, ax = plt.subplots()
            sns.histplot(df_clean[feature], kde=True, ax=ax)
            st.pyplot(fig)
        except:
            st.warning("Feature not found in dataset")

    # -------------------------------
    # CORRELATION HEATMAP
    # -------------------------------
    if st.checkbox("Show Correlation Heatmap"):
        st.subheader("🔥 Correlation Heatmap")

        try:
            corr = df_clean[FEATURES].corr()

            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr, cmap="coolwarm", ax=ax)

            st.pyplot(fig)
        except:
            st.warning("Not enough data for correlation")

    # -------------------------------
    # FEATURE IMPORTANCE
    # -------------------------------
    if st.checkbox("Show Feature Importance"):
        st.subheader("📈 Feature Importance")

        try:
            importances = model.feature_importances_

            fig, ax = plt.subplots()
            ax.barh(FEATURES, importances)

            st.pyplot(fig)
        except:
            st.warning("Model does not support feature importance")

else:
    st.info("Upload dataset to enable analysis features.")