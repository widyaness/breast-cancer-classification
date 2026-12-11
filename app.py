
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Breast Tumor Classification",
    page_icon="🎗️",
    layout="wide"
)

data = joblib.load("breast_cancer_model.pkl")

model = data["model"]
features = data["features"]
selected_features = data["selected_features"]

st.title("Breast Tumor Classification")
st.write("Machine Learning Classification System")

menu = st.sidebar.radio(
    "Navigation",
    ["Home", "Model Performance", "Prediction"]
)

if menu == "Home":

    st.header("About This Project")

    st.write("""
    This application demonstrates the classification
    of benign and malignant breast tumors using
    machine learning algorithms.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Observations", 569)
    col2.metric("Benign", 357)
    col3.metric("Malignant", 212)

    st.subheader("Distribution of Diagnosis")

    distribusi = pd.DataFrame({
        "Diagnosis": ["Benign", "Malignant"],
        "Jumlah": [357, 212]
    })

    st.bar_chart(
        distribusi.set_index("Diagnosis")
    )

    st.subheader("Best Model")
    st.write(data["model_name"])

elif menu == "Model Performance":

    st.header("Model Performance")

    metrics = data["metrics"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{metrics['Accuracy']:.2%}"
    )

    col2.metric(
        "Recall",
        f"{metrics['Recall']:.2%}"
    )

    col3.metric(
        "F1-Score",
        f"{metrics['F1-Score']:.2%}"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Precision",
        f"{metrics['Precision']:.2%}"
    )

    col5.metric(
        "F2-Score",
        f"{metrics['F2-Score']:.2%}"
    )

    col6.metric(
        "ROC-AUC",
        f"{metrics['ROC-AUC']:.4f}"
    )

    st.subheader("Selected Features")

    st.dataframe(pd.DataFrame({
        "Feature": selected_features
    }))

elif menu == "Prediction":

    st.header("Breast Tumor Classification")

    st.write("Enter the measured feature values.")

    st.info(
        "Default values are training-data medians "
        "for demonstration purposes."
    )

    input_data = data["median"].copy()

    with st.form("prediction_form"):

        columns = st.columns(3)

        for i, feature in enumerate(selected_features):

            with columns[i % 3]:

                input_data[feature] = st.number_input(
                    feature,
                    min_value=0.0,
                    value=float(data["median"][feature]),
                    format="%.6f"
                )

        submit = st.form_submit_button("Predict")

    if submit:

        input_df = pd.DataFrame(
            [input_data],
            columns=features
        )

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]

        st.subheader("Prediction Result")

        if prediction == 0:
            st.success("Predicted Class: Benign")

        else:
            st.warning("Predicted Class: Malignant")

        st.write(
            f"Estimated Benign Probability: {probability[0]:.2%}"
        )

        st.write(
            f"Estimated Malignant Probability: {probability[1]:.2%}"
        )

        st.progress(float(probability[1]))

st.sidebar.caption(
    "Data Mining and Visualization Final Project"
)

st.caption(
    "For educational purposes only. "
    "Not a substitute for professional medical diagnosis."
)
