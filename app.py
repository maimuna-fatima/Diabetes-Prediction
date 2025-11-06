import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

@st.cache_resource
def train_model():
    df = pd.read_csv("diabetes.csv")
    df = df.rename(columns={'DiabetesPedigreeFunction': 'DPF'})

    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)

    classifier = RandomForestClassifier(n_estimators=20, random_state=0)
    classifier.fit(X_train, y_train)

    return classifier, sc

classifier, sc = train_model()

st.set_page_config(page_title="Diabetes Classification", page_icon="🩺", layout="centered")
st.title("🩺 Diabetes Prediction")
st.markdown("### Enter the patient details below to predict diabetes risk.")

with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        Pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=2)
        Glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
        BloodPressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
        SkinThickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)

    with col2:
        Insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80)
        BMI = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
        DPF = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
        Age = st.number_input("Age", min_value=1, max_value=120, value=33)

    submitted = st.form_submit_button("🔍 Predict Diabetes")

def predict_diabetes(Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DPF, Age):
    x = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DPF, Age]])
    x = sc.transform(x)
    return classifier.predict(x)[0]

if submitted:
    result = predict_diabetes(Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DPF, Age)
    prediction = "🩸 **Diabetic**" if result == 1 else "✅ **Non-Diabetic**"

    st.subheader("Prediction Result")
    st.markdown(prediction)
