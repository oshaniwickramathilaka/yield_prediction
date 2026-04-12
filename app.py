import streamlit as st
import numpy as np
import pickle
import os
import pandas as pd
import streamlit.components.v1 as components

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Crop Yield Predictor", layout="centered")

# -----------------------------
# Tailwind base setup
# -----------------------------
TAILWIND = """
<script src="https://cdn.tailwindcss.com"></script>
"""

# -----------------------------
# Load dataset + model
# -----------------------------
df = pd.read_csv("yield_df.csv")

if not os.path.exists("dtr.pkl"):
    st.error("dtr.pkl not found!")
    st.stop()

if not os.path.exists("preprocessor.pkl"):
    st.error("preprocessor.pkl not found!")
    st.stop()

model = pickle.load(open("dtr.pkl", "rb"))
preprocessor = pickle.load(open("preprocessor.pkl", "rb"))

# -----------------------------
# Prediction function
# -----------------------------
def predict_yield(Year, rainfall, pesticides, temp, Country, Crop):
    features = np.array([[Year, rainfall, pesticides, temp, Country, Crop]], dtype=object)
    transformed = preprocessor.transform(features)
    prediction = model.predict(transformed)
    return prediction[0]

# -----------------------------
# HEADER (Tailwind)
# -----------------------------
components.html(TAILWIND + """
<div class="bg-transparent rounded-2xl shadow-2xl p-8 text-center mt-4">

    <h1 class="text-4xl font-extrabold 
               bg-gradient-to-r from-green-400 via-blue-500 to-purple-500 
               bg-clip-text text-transparent">
         Crop Yield Prediction App
    </h1>

    <p class="text-gray-400 mt-3 text-sm">
        Enter your details to get the predicted yield
    </p>

</div>
""", height=180)


# -----------------------------
# STREAMLIT INPUTS (unchanged logic)
# -----------------------------
Year = st.number_input("Year", min_value=1900, max_value=2100, value=2000)
rainfall = st.number_input("Average Rainfall (mm/year)", value=1000.0)
pesticides = st.number_input("Pesticides Used (tonnes)", value=50.0)
temp = st.number_input("Average Temperature (°C)", value=20.0)

countries = sorted(df["Area"].dropna().unique())
crops = sorted(df["Item"].dropna().unique())

Country = st.selectbox("Area", countries)
Crop = st.selectbox("Crop Type", crops)

# -----------------------------
# BUTTON
# -----------------------------
components.html(TAILWIND + """
<div class="mt-4"></div>
""", height=10)

predict = st.button(" Predict Yield")

# -----------------------------
# RESULT CARD
# -----------------------------
if predict:
    result = predict_yield(Year, rainfall, pesticides, temp, Country, Crop)


    components.html(TAILWIND + f"""
    <div class="mt-6 p-6 rounded-2xl text-white 
                bg-gradient-to-r from-emerald-500 to-blue-500 shadow-2xl
                flex items-center justify-center gap-3">

        <span class="text-lg opacity-90">Predicted Crop Yield</span>

        <span class="text-xl font-bold">:</span>

        <span class="text-3xl font-bold">{result:.2f} hg/ha</span>

    </div>
    """, height=120)