import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.title("Bank Customer Churn Prediction")

credit_score = st.number_input("Credit Score")
age = st.slider("Age", 18, 80)
tenure = st.number_input("Tenure")
balance = st.number_input("Balance")
products = st.number_input("Number of Products")
active = st.selectbox("Active Member", [0,1])
salary = st.number_input("Estimated Salary")

if st.button("Predict"):
    input_data = np.array([[credit_score, age, tenure, balance,
                            products, active, salary]])

    prediction = model.predict(input_data)
    prob = model.predict_proba(input_data)[0][1]

    st.write("Churn Probability:", prob)

    if prediction == 1:
        st.error("Customer likely to churn")
    else:
        st.success("Customer likely to stay")