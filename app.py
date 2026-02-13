import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ==============================
# Developer Info
# ==============================
DEVELOPER_NAME = "HIMA SRI"

# ==============================
# Page Configuration
# ==============================
st.set_page_config(
    page_title="YouTube Views Predictor 🌟",
    page_icon="🎬",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ==============================
# Custom CSS (TEXT COLOR FIXED)
# ==============================
st.markdown(
    """
    <style>
    /* Background */
    .stApp {
        background-image: url("https://tse4.mm.bing.net/th/id/OIP.Qrd4NAO2ONC-uj7W0J0UcwHaEK?pid=Api&P=0&h=180");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        color: #000000;
    }

    /* White Box */
    .content-box {
        background-color: rgba(255, 255, 255, 0.92);
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0px 0px 15px rgba(0,0,0,0.2);
        color: #000000;
    }

    /* Headings */
    h1, h2, h3, h4, h5, h6, p, label {
        color: #000000 !important;
    }

    /* Input labels */
    .stNumberInput label {
        color: #000000 !important;
        font-weight: 600;
    }

    /* Sidebar text */
    .css-1d391kg, .css-1cpxqw2 {
        color: #000000 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==============================
# Header
# ==============================
st.markdown(
    """
    <div class="content-box" style="text-align:center;">
        <img src="https://upload.wikimedia.org/wikipedia/commons/b/b8/YouTube_Logo_2017.svg" width="180">
        <h1>📊 YouTube Views Prediction App</h1>
        <p>Predict your YouTube video views using Machine Learning</p>
    </div>
    <br>
    """,
    unsafe_allow_html=True
)

# ==============================
# Load Model & Scaler
# ==============================
MODEL_PATH = "linear_regression_model.pkl"
SCALER_PATH = "scaler.pkl"

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
else:
    st.warning("⚠️ Model or Scaler not found. Using demo predictions.")

    class MockModel:
        def predict(self, X):
            return [int(np.random.randint(10_000, 500_000))]

    class MockScaler:
        def transform(self, X):
            return X

    model = MockModel()
    scaler = MockScaler()

# ==============================
# Sidebar
# ==============================
st.sidebar.header("📌 About Project")
st.sidebar.write("""
This app predicts **YouTube video views** based on:
- 👍 Likes
- 💬 Comments
- 📅 Days Since Publish

**Algorithm:** Linear Regression
""")

st.sidebar.markdown("---")
st.sidebar.write(f"👨‍💻 Developed by **{DEVELOPER_NAME}**")

# ==============================
# Input Section
# ==============================
st.markdown(
    """
    <div class="content-box">
        <h2 style="text-align:center;">
            📥 Enter Video Engagement Details
        </h2>
    """,
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    likes = st.number_input("👍 Likes", min_value=0, step=1, value=0)

with col2:
    comments = st.number_input("💬 Comments", min_value=0, step=1, value=0)

with col3:
    days = st.number_input("📅 Days Since Publish", min_value=0, step=1, value=0)

st.markdown("</div><br>", unsafe_allow_html=True)

# ==============================
# Prediction
# ==============================
if st.button("🚀 Predict Views"):
    input_df = pd.DataFrame(
        [[likes, comments, days]],
        columns=['Like_count', 'Comment_Count', 'days_since_publish']
    )

    try:
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)

        final_views = max(0, int(prediction[0]))

        st.balloons()

        st.markdown(
            f"""
            <div class="content-box" style="text-align:center;">
                <h2>✅ Views Predicted Successfully!</h2>
                <h1>🎬 {final_views:,} Views</h1>
            </div>
            """,
            unsafe_allow_html=True
        )

    except Exception as e:
        st.error("❌ Prediction failed")
        st.error(e)

# ==============================
# Footer
# ==============================
st.markdown(
    f"""
    <br>
    <div class="content-box" style="text-align:center; font-size:14px;">
        📊 Machine Learning | 🎬 YouTube Views Prediction | 🚀 Developed by {DEVELOPER_NAME}
    </div>
    """,
    unsafe_allow_html=True
)
