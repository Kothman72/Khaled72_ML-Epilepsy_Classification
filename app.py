import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_DIR = Path(__file__).parent / "model"

# Widget bounds and defaults for numeric inputs: (min, max, default, step)
NUMERIC_INPUTS = {
    "Age": (1, 90, 40, 1),
    "Weight": (10.0, 200.0, 65.0, 0.1),
    "Height": (100.0, 220.0, 165.0, 0.1),
    "Seizure Frequency": (0, 50, 2, 1),
    "Seizure Duration": (0, 600, 60, 1),
}
PATIENT_FIELDS = ["Age", "Gender", "Weight", "Height"]
SEIZURE_FIELDS = [
    "Seizure Frequency",
    "Seizure Duration",
    "Seizure Onset Type",
    "Aura Before Seizure",
    "Loss of Consciousness",
    "Muscle Stiffness",
    "Jerky Movements",
    "Blank Stare Episodes",
    "Eye Rolling",
    "Postictal Confusion",
]

st.set_page_config(page_title="Epilepsy type classifier", page_icon=":material/neurology:")


@st.cache_resource
def load_model():
    pipeline = joblib.load(MODEL_DIR / "epilepsy_pipeline.joblib")
    metadata = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    return pipeline, metadata


def categorical_options(pipeline):
    """Read the allowed values of each categorical feature from the fitted encoder."""
    transformer = pipeline.named_steps["preprocess"]
    columns = transformer.transformers_[1][2]
    encoder = transformer.named_transformers_["categorical"].named_steps["onehot"]
    return {column: list(values) for column, values in zip(columns, encoder.categories_)}


def feature_input(name, options):
    key = f"feature_{name}"
    if name in NUMERIC_INPUTS:
        low, high, default, step = NUMERIC_INPUTS[name]
        return st.number_input(
            name, min_value=low, max_value=high, value=default, step=step, key=key
        )
    values = options[name]
    if len(values) <= 3:
        return st.segmented_control(
            name, values, default=values[0], required=True, key=key
        )
    return st.selectbox(name, values, key=key)


def render_fields(names, options, columns=2):
    values = {}
    grid = st.columns(columns)
    for index, name in enumerate(names):
        with grid[index % columns]:
            values[name] = feature_input(name, options)
    return values


st.title("Epilepsy type classifier")
st.warning(
    "Research demonstration only. This model is not clinically validated and must "
    "not be used for diagnosis or treatment.",
    icon=":material/warning:",
)

try:
    pipeline, metadata = load_model()
except FileNotFoundError:
    st.error(
        "The saved pipeline was not found in the `model` folder. "
        "Run the notebook to train and save it first."
    )
    st.stop()

feature_names = [feature["name"] for feature in metadata["features"]]
if list(pipeline.feature_names_in_) != feature_names:
    st.error("The saved model and its metadata describe different features.")
    st.stop()

options = categorical_options(pipeline)
history_fields = [name for name in feature_names if name not in PATIENT_FIELDS + SEIZURE_FIELDS]

with st.form("patient_form"):
    with st.container(border=True):
        st.subheader("Patient")
        values = render_fields(PATIENT_FIELDS, options)
    with st.container(border=True):
        st.subheader("Seizure characteristics")
        values |= render_fields(SEIZURE_FIELDS, options)
    with st.container(border=True):
        st.subheader("Triggers, history and medical findings")
        values |= render_fields(history_fields, options, columns=3)
    submitted = st.form_submit_button("Predict", type="primary", icon=":material/psychology:")

if submitted:
    row = pd.DataFrame({name: [values[name]] for name in feature_names})
    probabilities = pd.Series(pipeline.predict_proba(row)[0], index=pipeline.classes_)
    prediction = str(probabilities.idxmax())

    st.subheader("Result")
    with st.container(border=True, horizontal=True):
        st.metric("Predicted class", prediction, border=False)
        st.metric("Model confidence", f"{probabilities[prediction]:.0%}", border=False)
    if prediction == "Unknown Epilepsy":
        st.info(
            "This class had the lowest precision (about 45%) in the exploratory "
            "evaluation, so treat this prediction with extra caution.",
            icon=":material/info:",
        )

    chart_data = (
        probabilities.rename("Probability")
        .rename_axis("Class")
        .reset_index()
        .sort_values("Probability")
    )
    st.echarts_chart(
        {
            "dataset": {"source": chart_data},
            "grid": {"left": 160, "right": 30},
            "tooltip": {"trigger": "item"},
            "xAxis": {"type": "value", "max": 1, "name": "Probability"},
            "yAxis": {"type": "category"},
            "series": [{"type": "bar", "encode": {"x": "Probability", "y": "Class"}}],
        },
        height=280,
        alt=f"Predicted class probabilities, highest for {prediction} at "
        f"{probabilities[prediction]:.0%}",
    )
    st.caption(
        "Probabilities are model scores, not calibrated clinical risk. Inputs far "
        "outside the training data (ages 1-80, height 123-205 cm, weight up to "
        "about 125 kg) are unreliable."
    )
