import streamlit as st
import numpy as np
import pickle
import os
import pandas as pd
import streamlit.components.v1 as components


# PAGE CONFIG
st.set_page_config(
    page_title="Crop Yield Predictor",
    page_icon="🌾",
    layout="wide"
)


# LOAD DATA
df = pd.read_csv("yield_df.csv")

if not os.path.exists("dtr.pkl"):
    st.error("dtr.pkl not found!")
    st.stop()

if not os.path.exists("preprocessor.pkl"):
    st.error("preprocessor.pkl not found!")
    st.stop()

model = pickle.load(open("dtr.pkl", "rb"))
preprocessor = pickle.load(open("preprocessor.pkl", "rb"))


# PREDICTION FUNCTION
def predict_yield(
    Year,
    rainfall,
    pesticides,
    temp,
    Country,
    Crop
):
    features = np.array([[
        Year,
        rainfall,
        pesticides,
        temp,
        Country,
        Crop
    ]], dtype=object)

    transformed = preprocessor.transform(features)
    prediction = model.predict(transformed)

    return prediction[0]


# GLOBAL STYLING
st.markdown("""
<style>

/* Main background (UNCHANGED) */
.stApp {
    background: linear-gradient(135deg, #0f172a, #111827);
    color: white;
}

/* Input styling */
.stNumberInput input {
    background-color: rgba(255,255,255,0.05) !important;
    color: white !important;
    border-radius: 12px !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background-color: rgba(255,255,255,0.05) !important;
    color: white !important;
    border-radius: 12px !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
}

/* Labels */
label {
    color: #e2e8f0 !important;
    font-weight: 500 !important;
}

/* BUTTON - GREEN GRADIENT */
div.stButton > button:first-child {
    background: linear-gradient(90deg, #16a34a, #22c55e, #15803d);
    color: white;
    border: none;
    border-radius: 14px;
    height: 3.3em;
    font-size: 18px;
    font-weight: 600;
    transition: 0.3s;
}

div.stButton > button:first-child:hover {
    transform: translateY(-2px);
    box-shadow: 0px 10px 30px rgba(34,197,94,0.35);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(15,23,42,0.95);
}

</style>
""", unsafe_allow_html=True)


# TAILWIND
TAILWIND = """
<script src="https://cdn.tailwindcss.com"></script>
"""


# SIDEBAR
with st.sidebar:

    st.markdown("""
    Agricultural yield prediction system
    using climate and crop data.
    """)

    st.markdown("---")

    st.markdown("### 🚀 Features")
    st.write(" Machine Learning Prediction")
    st.write(" Climate-based Analysis")
    st.write(" Interactive Dashboard")
    st.write(" Real-time Yield Forecasting")

    st.markdown("---")

    st.markdown("### 🧠 Model")
    st.write("Decision Tree Regressor")


# HERO SECTION (GREEN GRADIENT TEXT ONLY)
components.html(TAILWIND + """
<div class="w-full px-6 py-10">

    <div class="
        max-w-6xl mx-auto
        bg-white/5
        backdrop-blur-xl
        border border-white/10
        rounded-3xl
        p-10
        shadow-2xl
    ">

        <div class="text-center">

            <h1 class="
                text-4xl
                font-extrabold
                bg-gradient-to-r
                from-green-300
                via-emerald-400
                to-green-600
                bg-clip-text
                text-transparent
            ">
                🌾 Crop Yield Predictor
            </h1>

        </div>

    </div>

</div>
""", height=200)


# INPUT SECTION
st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    Year = st.number_input("📅 Year", 1900, 2100, 2013)
    rainfall = st.number_input("🌧 Average Rainfall (mm/year)", value=1485.0)
    pesticides = st.number_input("🧪 Pesticides Used (tonnes)", value=75.0)

with col2:
    temp = st.number_input("🌡 Average Temperature (°C)", value=24.5)

    countries = sorted(df["Area"].dropna().unique())
    crops = sorted(df["Item"].dropna().unique())

    Country = st.selectbox("🌍 Country", countries)
    Crop = st.selectbox("🌱 Crop Type", crops)


# BUTTON
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    predict = st.button(" Predict Crop Yield", use_container_width=True)

# RESULT SECTION (GREEN GRADIENT CARD)
if predict:

    result = predict_yield(
        Year,
        rainfall,
        pesticides,
        temp,
        Country,
        Crop
    )

    components.html(TAILWIND + f"""
<div class="px-4 overflow-visible">

    <div class="
        max-w-2xl mx-auto
        bg-gradient-to-r
        from-green-600
        via-emerald-500
        to-green-700
        rounded-2xl
        p-4
        shadow-xl
        text-center
    ">

        <p class="
            text-xl
            text-white/95
            font-bold
            m-0
        ">
            Predicted Crop Yield : {result:.2f} hg/ha
        </p>

    </div>

</div>
""", height=130)