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
<div class="bg-transparent rounded-2xl shadow-2xl p-6 text-center mt-2">

    <h1 class="text-3xl font-extrabold 
               bg-gradient-to-r from-violet-500 via-fuchsia-500 to-cyan-500 
               bg-clip-text text-transparent">
         Crop Yield Prediction App
    </h1>

    <p class="text-gray-400 mt-2 text-sm">
        Enter your details to get the predicted yield
    </p>

</div>
""", height=140)


# -----------------------------
# STREAMLIT INPUTS (compact layout)
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    Year = st.number_input("Year", min_value=1900, max_value=2100, value=2000)
    rainfall = st.number_input("Average Rainfall (mm/year)", value=1000.0)
    pesticides = st.number_input("Pesticides Used (tonnes)", value=50.0)

with col2:
    temp = st.number_input("Average Temperature (°C)", value=20.0)
    countries = sorted(df["Area"].dropna().unique())
    crops = sorted(df["Item"].dropna().unique())
    Country = st.selectbox("Area", countries)
    Crop = st.selectbox("Crop Type", crops)

# -----------------------------
# BUTTON
# -----------------------------
components.html(TAILWIND + """
<div class="mt-2"></div>
""", height=10)

predict = st.button(" Predict Yield", use_container_width=True)

# -----------------------------
# RESULT CARD
# -----------------------------
if predict:
    result = predict_yield(Year, rainfall, pesticides, temp, Country, Crop)


    components.html(TAILWIND + f"""
    <div class="mt-4 p-4 rounded-2xl text-white 
                bg-gradient-to-r from-indigo-500 to-purple-500 shadow-2xl
                flex items-center justify-center gap-3">

        <span class="text-lg opacity-90">Predicted Crop Yield</span>

        <span class="text-xl font-bold">:</span>

        <span class="text-3xl font-bold">{result:.2f} hg/ha</span>

    </div>
    """, height=100)



    #commands
    #.\.venv\Scripts\Activate.ps1
    #pip install streamlit pandas numpy scikit-learn
    #streamlit run app.py