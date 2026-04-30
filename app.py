import streamlit as st
import joblib
import numpy as np
import os

# Load model with robust path handling
model_path = os.path.join(os.path.dirname(__file__), 'diabetes_model.pkl')
model = joblib.load(model_path)

st.set_page_config(page_title="Diabetes Prediction", layout="centered")
st.title('Diabetes Prediction App')

st.write('Enter the following details to predict diabetes:')

preg = st.number_input('Pregnancy Count', min_value=0, max_value=20, value=1)
glucose = st.number_input('Glucose Concentration', min_value=0, max_value=200, value=100)
bp = st.number_input('Diastolic Blood Pressure', min_value=0, max_value=150, value=70)
skin = st.number_input('Triceps Skin Fold Thickness', min_value=0, max_value=100, value=20)
insulin = st.number_input('Two Hour Serum Insulin', min_value=0, max_value=900, value=80)
bmi = st.number_input('BMI', min_value=0.0, max_value=70.0, value=25.0)
pedi = st.number_input('Diabetes Pedigree Function', min_value=0.0, max_value=3.0, value=0.5)
age = st.number_input('Age', min_value=0, max_value=120, value=30)

if st.button('Predict'):
    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, pedi, age]])
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]
    if prediction == 1:
        st.write(f'Prediction: Diabetic (Probability: {prob:.2f})')
    else:
        st.write(f'Prediction: Not Diabetic (Probability: {1-prob:.2f})')