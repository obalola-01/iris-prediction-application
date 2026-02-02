import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import google.generativeai as genai
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

st.title("Machine Learning Prediction App")

st.write("""
### Iris Flower Prediction
This app predicts the **Iris flower** type based on sepal and petal measurements.
""")

# 1. Load Dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# 2. Sidebar for User Input
st.sidebar.header('User Input Parameters')

# Model Hyperparameters
st.sidebar.subheader('Model Hyperparameters')
n_estimators = st.sidebar.slider('Number of Trees', 10, 200, 100)
max_depth = st.sidebar.slider('Max Depth', 1, 20, 5)

# Gemini API Key Input
api_key_input = st.sidebar.text_input("Enter Gemini API Key", type="password")

# Use input if provided, otherwise check environment variable
api_key = api_key_input if api_key_input else os.getenv("GEMINI_API_KEY")

def user_input_features():
    features = {}
    for col in X.columns:
        min_val = float(X[col].min())
        max_val = float(X[col].max())
        mean_val = float(X[col].mean())
        features[col] = st.sidebar.slider(col, min_val, max_val, mean_val)
    return pd.DataFrame(features, index=[0])

input_df = user_input_features()

st.subheader('User Input features')
st.write(input_df)

# 3. Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
clf.fit(X_train, y_train)

# Show Accuracy
acc = accuracy_score(y_test, clf.predict(X_test))
st.write(f"Model Accuracy: **{acc:.2f}**")

st.subheader("Confusion Matrix")
fig, ax = plt.subplots()
ConfusionMatrixDisplay.from_estimator(clf, X_test, y_test, display_labels=iris.target_names, ax=ax)
st.pyplot(fig)

# 4. Prediction
prediction = clf.predict(input_df)
prediction_proba = clf.predict_proba(input_df)

st.subheader('Prediction')
predicted_species = iris.target_names[prediction][0]
st.write(predicted_species)

st.subheader('Prediction Probability')
st.bar_chart(pd.DataFrame(prediction_proba, columns=iris.target_names).T)

# Gemini Integration
st.divider()
st.subheader(f"AI Explanation: {predicted_species}")

if api_key:
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.0-flash')
        response = model.generate_content(f"Explain the characteristics of the Iris {predicted_species} flower in 2 sentences.")
        st.write(response.text)
    except Exception as e:
        try:
            # Fallback to Gemini 1.5 Flash
            model = genai.GenerativeModel('gemini-1.5-flash-001')
            response = model.generate_content(f"Explain the characteristics of the Iris {predicted_species} flower in 2 sentences.")
            st.write(response.text)
        except Exception as e2:
            st.error(f"Error: {e}")
else:
    st.warning("Please enter your Gemini API Key in the sidebar (or set GEMINI_API_KEY env var) to see the AI explanation.")