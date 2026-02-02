# Machine Learning Prediction App with Gemini AI

This project is a Streamlit-based web application that demonstrates a complete Machine Learning workflow integrated with Generative AI.

## Features

*   **ML Classification**: Predicts Iris flower species using a Random Forest Classifier (Scikit-learn).
*   **Interactive Tuning**: Users can adjust model hyperparameters (Number of Trees, Max Depth) via the sidebar to observe impact on accuracy.
*   **Performance Metrics**: Visualizes model performance using a Confusion Matrix and accuracy scores.
*   **AI Explanations**: Integrates Google's **Gemini API** (specifically `gemini-2.0-flash` with fallback to `1.5-flash`) to generate context-aware explanations for the predicted results.

## Dependencies

*   streamlit
*   pandas
*   numpy
*   matplotlib
*   scikit-learn
*   google-generativeai

## How to Run

1.  Install dependencies:
    ```bash
    pip install streamlit pandas numpy matplotlib scikit-learn google-generativeai
    ```
2.  Run the app:
    ```bash
    streamlit run app.py
    ```
3.  Enter your Gemini API Key in the sidebar to enable AI features.