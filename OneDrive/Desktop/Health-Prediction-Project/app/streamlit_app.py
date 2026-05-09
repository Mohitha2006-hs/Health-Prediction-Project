import streamlit as st
import numpy as np

from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

# Load dataset
data = load_diabetes()

X = data.data
y = data.target

# Train model
model = LinearRegression()
model.fit(X, y)

# Title
st.title("Diabetes Prediction App")

st.write("Enter 10 feature values")

inputs = []

# Input boxes
for i in range(10):
    value = st.number_input(f"Feature {i+1}")
    inputs.append(value)

# Prediction button
if st.button("Predict"):

    prediction = model.predict([inputs])

    st.success(f"Predicted Value: {prediction[0]}")