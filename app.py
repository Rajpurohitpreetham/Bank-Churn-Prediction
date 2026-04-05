import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.title("Bank Customer Churn Prediction")

# Inputs
credit_score = st.number_input("Credit Score")
age = st.slider("Age", 18, 80)
tenure = st.number_input("Tenure")
balance = st.number_input("Balance")
products = st.number_input("Number of Products")
active = st.selectbox("Active Member", [0,1])
salary = st.number_input("Estimated Salary")

# Extra inputs (important for matching model)
geography_germany = st.selectbox("Germany?", [0,1])
geography_spain = st.selectbox("Spain?", [0,1])
gender_male = st.selectbox("Male?", [0,1])
has_card = st.selectbox("Has Credit Card?", [0,1])

if st.button("Predict"):
    
    # Feature engineering (same as training)
    balance_salary_ratio = balance / (salary + 1)
    age_tenure = age * tenure
    products_per_tenure = products / (tenure + 1)

    input_data = np.array([[
        credit_score, age, tenure, balance,
        products, has_card, active, salary,
        geography_germany, geography_spain, gender_male,
        balance_salary_ratio, age_tenure, products_per_tenure
    ]])

    prediction = model.predict(input_data)
    prob = model.predict_proba(input_data)[0][1]

    st.write("Churn Probability:", prob)

    if prediction == 1:
        st.error("Customer likely to churn")
    else:
        st.success("Customer likely to stay")