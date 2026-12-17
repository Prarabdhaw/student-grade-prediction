
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Student Grade Prediction System",
    layout="wide"
)


# ==================================================
# 2. LOAD TRAINED MODELS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


@st.cache_resource
def load_models():

    regression_model = joblib.load(
        MODEL_DIR / "best_regression_pipeline.joblib"
    )

    classification_model = joblib.load(
        MODEL_DIR / "best_classification_pipeline.joblib"
    )

    metadata = joblib.load(
        MODEL_DIR / "model_metadata.joblib"
    )

    return regression_model, classification_model, metadata


try:
    regression_model, classification_model, metadata = load_models()

except Exception as e:
    st.error(f"Unable to load trained models: {e}")
    st.stop()


# ==================================================
# 3. APPLICATION HEADER
# ==================================================

st.title("Student Grade Prediction System")

st.write(
    """
    An intelligent machine learning application that estimates
    students' final mathematics grades and academic outcomes
    using their previous academic performance, study habits,
    family background, and lifestyle information.
    """
)

st.info(
    "Prediction timing: After the second grading period. "
    "First-period (G1) and second-period (G2) grades are required."
)


# ==================================================
# 4. STUDENT INFORMATION FORM
# ==================================================

st.header("Student Information")

with st.form("student_prediction_form"):

    # --------------------------------------------------
    # SECTION 1: ACADEMIC PERFORMANCE AND SUPPORT
    # --------------------------------------------------

    st.subheader("1. Academic Performance and Support")

    st.caption(
        "These are the primary features used to estimate "
        "the student's academic performance."
    )

    col1, col2 = st.columns(2)

    with col1:

        G1 = st.number_input(
            "First Period Grade (G1)",
            min_value=0,
            max_value=20,
            value=10
        )

        G2 = st.number_input(
            "Second Period Grade (G2)",
            min_value=0,
            max_value=20,
            value=10
        )

        studytime = st.selectbox(
            "Weekly Study Time",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "1 - Less than 2 hours",
                2: "2 - 2 to 5 hours",
                3: "3 - 5 to 10 hours",
                4: "4 - Over 10 hours"
            }[x]
        )

        failures = st.number_input(
            "Previous Class Failures",
            min_value=0,
            max_value=20,
            value=0
        )

    with col2:

        absences = st.number_input(
            "Number of School Absences",
            min_value=0,
            max_value=100,
            value=0
        )

        schoolsup = st.selectbox(
            "Extra Educational Support from School",
            ["yes", "no"]
        )

        famsup = st.selectbox(
            "Family Educational Support",
            ["yes", "no"]
        )

        paid = st.selectbox(
            "Extra Paid Classes",
            ["yes", "no"]
        )

    st.divider()


    # --------------------------------------------------
    # SECTION 2: FAMILY EDUCATIONAL BACKGROUND
    # --------------------------------------------------

    st.subheader("2. Family Educational Background")

    st.caption(
        "Education levels of the student's parents."
    )

    education_options = {
        0: "0 - No education",
        1: "1 - Primary education",
        2: "2 - 5th to 9th grade",
        3: "3 - Secondary education",
        4: "4 - Higher education"
    }

    col1, col2 = st.columns(2)

    with col1:

        Medu = st.selectbox(
            "Mother's Education",
            [0, 1, 2, 3, 4],
            format_func=lambda x: education_options[x]
        )

    with col2:

        Fedu = st.selectbox(
            "Father's Education",
            [0, 1, 2, 3, 4],
            format_func=lambda x: education_options[x]
        )

    st.divider()


    # --------------------------------------------------
    # SECTION 3: FAMILY AND SOCIAL INFORMATION
    # --------------------------------------------------

    st.subheader("3. Family and Social Information")

    col1, col2 = st.columns(2)

    with col1:

        famrel = st.slider(
            "Family Relationship Quality",
            1, 5, 4
        )

        freetime = st.slider(
            "Free Time",
            1, 5, 3
        )

        goout = st.slider(
            "Going Out Frequency",
            1, 5, 3
        )

    with col2:

        health = st.slider(
            "Current Health",
            1, 5, 3
        )

        Dalc = st.slider(
            "Workday Alcohol Consumption",
            1, 5, 1
        )

        Walc = st.slider(
            "Weekend Alcohol Consumption",
            1, 5, 1
        )

    st.divider()


    # --------------------------------------------------
    # SECTION 4: PERSONAL AND DEMOGRAPHIC INFORMATION
    # --------------------------------------------------

    st.subheader("4. Personal and Demographic Information")

    col1, col2 = st.columns(2)

    with col1:

        sex = st.selectbox(
            "Sex",
            ["F", "M"]
        )

        age = st.number_input(
            "Age",
            min_value=15,
            max_value=22,
            value=17
        )

        address = st.selectbox(
            "Home Address Type",
            ["U", "R"],
            format_func=lambda x: {
                "U": "Urban",
                "R": "Rural"
            }[x]
        )

        famsize = st.selectbox(
            "Family Size",
            ["LE3", "GT3"],
            format_func=lambda x: {
                "LE3": "3 or fewer",
                "GT3": "Greater than 3"
            }[x]
        )

        Pstatus = st.selectbox(
            "Parents' Cohabitation Status",
            ["T", "A"],
            format_func=lambda x: {
                "T": "Living Together",
                "A": "Apart"
            }[x]
        )

        Mjob = st.selectbox(
            "Mother's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )

        Fjob = st.selectbox(
            "Father's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )

    with col2:

        reason = st.selectbox(
            "Reason for Choosing School",
            ["home", "reputation", "course", "other"]
        )

        guardian = st.selectbox(
            "Student's Guardian",
            ["mother", "father", "other"]
        )

        traveltime = st.selectbox(
            "Home to School Travel Time",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Less than 15 minutes",
                2: "15 to 30 minutes",
                3: "30 minutes to 1 hour",
                4: "More than 1 hour"
            }[x]
        )

        activities = st.selectbox(
            "Extracurricular Activities",
            ["yes", "no"]
        )

        nursery = st.selectbox(
            "Attended Nursery School",
            ["yes", "no"]
        )

        higher = st.selectbox(
            "Wants Higher Education",
            ["yes", "no"]
        )

        internet = st.selectbox(
            "Internet Access at Home",
            ["yes", "no"]
        )

        romantic = st.selectbox(
            "In a Romantic Relationship",
            ["yes", "no"]
        )

    st.divider()


    # --------------------------------------------------
    # PREDICTION BUTTON
    # --------------------------------------------------

    submitted = st.form_submit_button(
        "Predict Student Performance",
        use_container_width=True
    )


# ==================================================
# 5. PREDICTION
# ==================================================

if submitted:

    # --------------------------------------------------
    # COLLECT ALL 30 ORIGINAL FEATURES
    # --------------------------------------------------

    input_values = {

        # Personal and demographic features
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,

        # Academic features
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,

        # Family education
        "Medu": Medu,
        "Fedu": Fedu,

        # Family and social features
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences,

        # Academic grades
        "G1": G1,
        "G2": G2
    }


    # --------------------------------------------------
    # ENGINEERED FEATURES
    # --------------------------------------------------

    input_values["Total Grade"] = G1 + G2

    input_values["Average Grade"] = (
        G1 + G2
    ) / 2

    input_values["Previous Failures"] = int(
        failures > 0
    )


    # --------------------------------------------------
    # VALIDATE MODEL FEATURES
    # --------------------------------------------------

    feature_columns = metadata.get("feature_columns")

    if feature_columns is None or len(feature_columns) == 0:

        st.error(
            "Feature columns were not found in model metadata. "
            "Please check your training notebook."
        )

        st.stop()


    missing_features = [
        feature
        for feature in feature_columns
        if feature not in input_values
    ]


    if missing_features:

        st.error(
            "The trained models expect additional features "
            "that are not collected by this application."
        )

        st.warning(
            "The model and application feature sets must match."
        )

        with st.expander("Missing model features"):

            for feature in missing_features:
                st.write(f"- {feature}")

        st.stop()


    # --------------------------------------------------
    # CREATE INPUT DATAFRAME IN MODEL FEATURE ORDER
    # --------------------------------------------------

    input_df = pd.DataFrame(
        [input_values]
    ).reindex(columns=feature_columns)


    # --------------------------------------------------
    # MODEL PREDICTIONS
    # --------------------------------------------------

    try:

        predicted_grade = float(
            regression_model.predict(input_df)[0]
        )

        predicted_result = 1 if predicted_grade >= 10 else 0


        # --------------------------------------------------
        # PASS PROBABILITY
        # --------------------------------------------------

        pass_probability = None

        if hasattr(classification_model, "predict_proba"):

            probabilities = (
                classification_model.predict_proba(input_df)[0]
            )

            classes = list(
                classification_model.classes_
            )

            if 1 in classes:

                class_index = classes.index(1)

                pass_probability = float(
                    probabilities[class_index]
                )


        # --------------------------------------------------
        # DISPLAY PREDICTION RESULTS
        # --------------------------------------------------

        st.divider()

        st.header("📊 Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Final Grade",
                f"{predicted_grade:.2f} / 20"
            )

        with col2:

            st.metric(
                "Predicted Academic Result",
                "PASS" if predicted_result == 1 else "FAIL"
            )


        # --------------------------------------------------
        # PASS PROBABILITY
        # --------------------------------------------------

        if pass_probability is not None:

            st.subheader("Estimated Pass Probability")

            st.progress(
                max(0.0, min(1.0, pass_probability))
            )

            st.write(
                f"**{pass_probability * 100:.2f}%**"
            )


        # --------------------------------------------------
        # GRADE INTERPRETATION
        # --------------------------------------------------

        st.subheader("Grade Interpretation")

        if predicted_grade >= 16:

            st.success(
                "Excellent predicted academic performance."
            )

        elif predicted_grade >= 12:

            st.info(
                "Good predicted academic performance."
            )

        elif predicted_grade >= 10:

            st.warning(
                "Moderate predicted academic performance."
            )

        else:

            st.error(
                "The predicted grade indicates a need "
                "for additional academic support."
            )


        # --------------------------------------------------
        # STUDENT INPUT SUMMARY
        # --------------------------------------------------

        with st.expander(
            "View Submitted Student Information"
        ):

            st.dataframe(
                pd.DataFrame(
                    input_values.items(),
                    columns=["Feature", "Value"]
                ),
                use_container_width=True,
                hide_index=True
            )


        # --------------------------------------------------
        # DISCLAIMER
        # --------------------------------------------------

        st.caption(
            "These predictions are machine learning estimates, "
            "not guaranteed academic outcomes. Results depend "
            "on the training data, selected features, and "
            "limitations of the trained models."
        )


    except Exception as e:

        st.error(
            f"Prediction failed: {e}"
        )


# ==================================================
# 6. FOOTER
# ==================================================

st.divider()

st.caption(
    "Student Grade Prediction System | "
    "Machine Learning Project | "
    "Prarabdha Wagle"
)
