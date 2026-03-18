import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="AI Bias Detection", layout="centered")

st.title("🤖 AI Bias Detection System")

file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if file is not None:
    data = pd.read_csv(file)

    st.subheader("Dataset Preview")
    st.dataframe(data.head())

    # Convert data
    temp = data.copy()
    temp['gender'] = temp['gender'].map({'Male': 1, 'Female': 0})
    temp['education'] = temp['education'].map({'Btech': 1, 'MBA': 0})

    # Train model
    X = temp[['gender', 'experience', 'education']]
    y = temp['selected']

    model = LogisticRegression()
    model.fit(X, y)

    # Bias check
    male_rate = temp[temp['gender'] == 1]['selected'].mean()
    female_rate = temp[temp['gender'] == 0]['selected'].mean()
    fairness = 1 - abs(male_rate - female_rate)

    st.write("Male Selection Rate:", round(male_rate,2))
    st.write("Female Selection Rate:", round(female_rate,2))
    st.write("Fairness Score:", round(fairness,2))

    if abs(male_rate - female_rate) > 0.2:
        st.error("Bias Detected")
        result = "Bias Detected"
    else:
        st.success("Fair System")
        result = "Fair System"

    # Graph without matplotlib
    st.subheader("Selection Rates")
    chart_data = pd.DataFrame({
        "Rate": [male_rate, female_rate]
    }, index=["Male", "Female"])
    st.bar_chart(chart_data)

    # Prediction
    st.subheader("Candidate Prediction")

    gender = st.selectbox("Gender", ["Male", "Female"])
    experience = st.slider("Experience", 0, 10, 2)
    education = st.selectbox("Education", ["Btech", "MBA"])

    g = 1 if gender == "Male" else 0
    e = 1 if education == "Btech" else 0

    if st.button("Predict"):
        pred = model.predict([[g, experience, e]])[0]
        pred_prob = model.predict_proba([[g, experience, e]])[0]  # [Rejected_prob, Selected_prob]

        st.write(f"Prediction: {'Selected' if pred==1 else 'Rejected'}")
        st.subheader("Prediction Probability (%)")
        prob_data = pd.DataFrame({
            "Probability": [pred_prob[0]*100, pred_prob[1]*100]
        }, index=["Rejected", "Selected"])
        st.bar_chart(prob_data)

    # Report
    report = f"""
Bias Detection Report

Male Rate: {male_rate}
Female Rate: {female_rate}
Fairness: {fairness}
Result: {result}
"""

    st.download_button("Download Report", report, "report.txt")