
import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------
# 2. Load Saved Model
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("diabetes_model.pkl")

model = load_model()

# --------------------------------
# 3. Application Title
# --------------------------------

st.title("🩺 Diabetes Prediction Using Machine Learning")

st.write(
    "Enter the health indicators below to predict "
    "the diabetes class."
)

st.info(
    "This application is for educational purposes only. "
    "It is not a substitute for professional medical diagnosis."
)

# --------------------------------
# 4. Input Features
# --------------------------------

st.subheader("Enter Health Information")

with st.form("diabetes_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        HighBP = st.selectbox(
            "High Blood Pressure",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        HighChol = st.selectbox(
            "High Cholesterol",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        CholCheck = st.selectbox(
            "Cholesterol Check in Last 5 Years",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        BMI = st.number_input(
            "BMI",
            min_value=12.0,
            max_value=98.0,
            value=25.0,
            step=0.1
        )

        Smoker = st.selectbox(
            "Smoked at Least 100 Cigarettes",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        Stroke = st.selectbox(
            "History of Stroke",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        HeartDiseaseorAttack = st.selectbox(
            "Heart Disease or Heart Attack",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        PhysActivity = st.selectbox(
            "Physical Activity",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        Fruits = st.selectbox(
            "Consume Fruits Regularly",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        Veggies = st.selectbox(
            "Consume Vegetables Regularly",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        HvyAlcoholConsump = st.selectbox(
            "Heavy Alcohol Consumption",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col2:

        AnyHealthcare = st.selectbox(
            "Have Healthcare Coverage",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        NoDocbcCost = st.selectbox(
            "Could Not Visit Doctor Due to Cost",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        GenHlth = st.selectbox(
            "General Health",
            [1, 2, 3, 4, 5],
            format_func=lambda x: {
                1: "Excellent",
                2: "Very Good",
                3: "Good",
                4: "Fair",
                5: "Poor"
            }[x]
        )

        MentHlth = st.slider(
            "Days of Poor Mental Health (Last 30 Days)",
            0, 30, 0
        )

        PhysHlth = st.slider(
            "Days of Poor Physical Health (Last 30 Days)",
            0, 30, 0
        )

        DiffWalk = st.selectbox(
            "Difficulty Walking",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        Sex = st.selectbox(
            "Sex",
            [0, 1],
            format_func=lambda x: {
                0: "Female",
                1: "Male"
            }[x]
        )

        Age = st.selectbox(
            "Age Category",
            list(range(1, 14)),
            format_func=lambda x: {
                1: "18-24",
                2: "25-29",
                3: "30-34",
                4: "35-39",
                5: "40-44",
                6: "45-49",
                7: "50-54",
                8: "55-59",
                9: "60-64",
                10: "65-69",
                11: "70-74",
                12: "75-79",
                13: "80 or older"
            }[x]
        )

        Education = st.selectbox(
            "Education Level",
            list(range(1, 7)),
            format_func=lambda x: {
                1: "Never attended / Kindergarten",
                2: "Grades 1-8",
                3: "Grades 9-11",
                4: "High School Graduate",
                5: "Some College / Technical School",
                6: "College Graduate"
            }[x]
        )

        Income = st.selectbox(
            "Income Category",
            list(range(1, 9)),
            format_func=lambda x: {
                1: "Less than $10,000",
                2: "$10,000-$14,999",
                3: "$15,000-$19,999",
                4: "$20,000-$24,999",
                5: "$25,000-$34,999",
                6: "$35,000-$49,999",
                7: "$50,000-$74,999",
                8: "$75,000 or more"
            }[x]
        )

    submit = st.form_submit_button(
        "Predict Diabetes",
        use_container_width=True
    )

# --------------------------------
# 5. Prediction
# --------------------------------

if submit:

    input_data = pd.DataFrame([{
        "HighBP": HighBP,
        "HighChol": HighChol,
        "CholCheck": CholCheck,
        "BMI": BMI,
        "Smoker": Smoker,
        "Stroke": Stroke,
        "HeartDiseaseorAttack": HeartDiseaseorAttack,
        "PhysActivity": PhysActivity,
        "Fruits": Fruits,
        "Veggies": Veggies,
        "HvyAlcoholConsump": HvyAlcoholConsump,
        "AnyHealthcare": AnyHealthcare,
        "NoDocbcCost": NoDocbcCost,
        "GenHlth": GenHlth,
        "MentHlth": MentHlth,
        "PhysHlth": PhysHlth,
        "DiffWalk": DiffWalk,
        "Sex": Sex,
        "Age": Age,
        "Education": Education,
        "Income": Income
    }])

    # Match the model's original feature order
    input_data = input_data[model.feature_names_in_]

    # Generate prediction
    prediction = model.predict(input_data)[0]

    # Display result
    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Model Prediction: Diabetes")
    else:
        st.success("Model Prediction: No Diabetes")

    st.caption(
        "This prediction is based on a machine learning model "
        "and should not be used as a medical diagnosis."
    )
