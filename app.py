
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Titanic Survival Predictor")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict survival.")

pclass = st.selectbox("Ticket Class", [1, 2, 3])
sex = st.radio("Sex", ["female", "male"])
age = st.slider("Age", 1, 80, 30)
fare = st.slider("Fare", 0, 500, 30)

if st.button("Predict Survival"):
    try:
        model = load_model()

        data = pd.DataFrame(
            [[pclass, 1 if sex == "female" else 0, age, fare]],
            columns=["pclass", "sex", "age", "fare"]
        )

        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0][1]

        if prediction == 1:
            st.success("Prediction: Survived")
        else:
            st.error("Prediction: Did not survive")

        st.metric("Estimated survival probability", f"{probability:.1%}")
        st.caption("Educational project using historical Titanic data.")

    except FileNotFoundError:
        st.error("Model file missing. Please upload model.joblib.")
    except Exception as e:
        st.error(f"Prediction error: {e}")
