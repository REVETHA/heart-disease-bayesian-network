import sys
import os

# Allow imports from project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

from utils.preprocessing import load_and_clean_data
from models.structure_learning import learn_structure
from models.predict import predict_heart_disease
from utils.visualize_network import visualize_network

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination


# Page configuration
st.set_page_config(
    page_title="Heart Disease Diagnosis System",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Disease Diagnosis System")
st.write("Enter patient details to predict heart disease probability.")


# Cache model training
@st.cache_resource
def load_model():

    data = load_and_clean_data("data/heart.csv")

    dag = learn_structure(data)

    model = DiscreteBayesianNetwork(dag.edges())

    model.fit(data, estimator=BayesianEstimator)

    inference = VariableElimination(model)

    return model, inference


# Load model
model, inference = load_model()


# -----------------------------
# USER INPUT SECTION
# -----------------------------

age = st.selectbox("Age Category", ["young", "middle", "old"])

cp = st.selectbox(
    "Chest Pain Type",
    ["typical angina", "atypical angina", "non-anginal", "asymptomatic"]
)

trestbps = st.selectbox("Blood Pressure", ["low", "medium", "high"])

chol = st.selectbox("Cholesterol", ["low", "medium", "high"])

thalch = st.selectbox("Maximum Heart Rate", ["low", "medium", "high"])

oldpeak = st.selectbox("ST Depression", ["low", "medium", "high"])

exang = st.selectbox("Exercise Induced Angina", [True, False])


# -----------------------------
# PREDICTION
# -----------------------------

if st.button("Predict"):

    evidence = {
        "age": age,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "thalch": thalch,
        "oldpeak": oldpeak,
        "exang": exang
    }

    p0, p1 = predict_heart_disease(inference, evidence)

    st.subheader("Prediction Result")

    st.write("Probability of NO heart disease:", round(p0, 3))
    st.write("Probability of heart disease:", round(p1, 3))

    if p1 > 0.6:
        st.error("High Risk of Heart Disease")
    elif p1 > 0.4:
        st.warning("Moderate Risk")
    else:
        st.success("Low Risk")


# -----------------------------
# NETWORK VISUALIZATION
# -----------------------------

st.markdown("---")
st.subheader("Bayesian Network Structure")

fig = visualize_network(model)

st.pyplot(fig)


# -----------------------------
# FOOTER
# -----------------------------

st.markdown("---")

st.markdown(
    "<p style='text-align: center; font-size: 14px;'>"
    "Developed by <b>Revetha K</b> 🚀"
    "</p>",
    unsafe_allow_html=True
)
