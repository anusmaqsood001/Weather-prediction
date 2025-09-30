import streamlit as st
import pickle
import numpy as np
import pandas as pd

# -----------------------------
# Load trained model
# -----------------------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("features.pkl", "rb") as f:
    feature_names = pickle.load(f)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🌦️ Weather Prediction App")
st.write("Predict **Land and Ocean Average Temperature** using ML model")

# Sidebar input
st.sidebar.header("Input Features")

land_avg_temp = st.sidebar.number_input("Land Average Temperature (°C)", -50.0, 60.0, 20.0)
land_max_temp = st.sidebar.number_input("Land Max Temperature (°C)", -50.0, 60.0, 25.0)
land_min_temp = st.sidebar.number_input("Land Min Temperature (°C)", -50.0, 60.0, 15.0)

# Convert inputs to array
features = np.array([[land_avg_temp, land_max_temp, land_min_temp]])

# Prediction
if st.sidebar.button("Predict"):
    prediction = model.predict(features)
    st.success(f"🌍 Predicted Land and Ocean Avg Temp: **{prediction[0]:.2f} °C**")
