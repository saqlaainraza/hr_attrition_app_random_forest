import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
DROP = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]

st.set_page_config(page_title="HR Attrition Predictor", layout="wide")


@st.cache_resource
def load_artifacts():
    with open(BASE / "random_forest_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(BASE / "preprocessor_tree.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    return model, preprocessor


@st.cache_data
def load_data():
    df = pd.read_csv(BASE / "HR.csv", encoding="utf-8-sig")
    return df.drop(columns=DROP + ["Attrition"])


def predict(frame):
    X = preprocessor.transform(frame[features.columns])
    return model.predict_proba(X)[:, 1]  # column 1 = "Yes"


model, preprocessor = load_artifacts()
features = load_data()

st.title("HR Attrition Predictor")
st.write("Estimate how likely an employee is to leave, using a Random Forest model.")

threshold = st.sidebar.slider("Flag as at risk from (%)", 10, 90, 30, 5) / 100
st.sidebar.caption("Lower values catch more leavers but raise more false alarms.")

single, batch = st.tabs(["One employee", "CSV upload"])

with single:
    with st.form("employee"):
        cols = st.columns(3)
        values = {}
        for i, name in enumerate(features.columns):
            s = features[name]
            with cols[i % 3]:
                if pd.api.types.is_numeric_dtype(s):
                    values[name] = st.number_input(
                        name, int(s.min()), int(s.max()), int(s.median())
                    )
                else:
                    options = sorted(s.unique())
                    values[name] = st.selectbox(
                        name, options, index=options.index(s.mode()[0])
                    )
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        p = predict(pd.DataFrame([values]))[0]
        st.metric("Chance of leaving", f"{p:.1%}")
        if p >= threshold:
            st.error("At risk of leaving")
        else:
            st.success("Likely to stay")

with batch:
    st.write("Upload a CSV with the same column names as HR.csv.")
    file = st.file_uploader("Employee CSV", type="csv")
    if file:
        data = pd.read_csv(file, encoding="utf-8-sig")
        missing = [c for c in features.columns if c not in data.columns]
        if missing:
            st.error(f"Add these columns and upload again: {', '.join(missing)}")
        else:
            p = predict(data)
            data.insert(0, "AtRisk", p >= threshold)
            data.insert(0, "LeaveProbability", p.round(3))
            st.dataframe(data)
            st.download_button(
                "Download results", data.to_csv(index=False), "predictions.csv"
            )
