"""Streamlit UI for the End-to-End House Price Prediction System."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "extracted_data" / "AmesHousing.csv"
TARGET = "SalePrice"

st.set_page_config(
    page_title="Ames House Price Predictor",
    page_icon="🏠",
    layout="wide",
)


@st.cache_data

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


@st.cache_resource

def train_model():
    """Train the same numeric-modeling approach used by the project pipeline.

    The existing outlier step keeps numeric columns, so the deployed predictor
    expects the numeric feature set from AmesHousing.csv.
    """
    df = load_data().copy()

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols.remove(TARGET)

    # Match the project's preprocessing order.
    df[numeric_cols + [TARGET]] = df[numeric_cols + [TARGET]].apply(
        lambda col: col.fillna(col.mean())
    )
    df["Gr Liv Area"] = np.log1p(df["Gr Liv Area"])
    df[TARGET] = np.log1p(df[TARGET])

    # Match the project's Z-score outlier removal on numeric data.
    numeric_for_outliers = df.select_dtypes(include=[np.number])
    z_scores = np.abs(
        (numeric_for_outliers - numeric_for_outliers.mean())
        / numeric_for_outliers.std()
    )
    df = df[(z_scores <= 3).all(axis=1)].copy()

    X = df[numeric_cols]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="mean"),
                numeric_cols,
            )
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LinearRegression()),
        ]
    )
    model.fit(X_train, y_train)

    r2 = model.score(X_test, y_test)
    return model, numeric_cols, r2, len(X_train), len(X_test)


st.title("🏠 Ames House Price Predictor")
st.caption("End-to-End Machine Learning • Linear Regression • Ames Housing Dataset")

try:
    model, feature_columns, r2, train_rows, test_rows = train_model()
except Exception as exc:
    st.error(f"Could not load/train the prediction model: {exc}")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Model", "Linear Regression")
col2.metric("Test R²", f"{r2:.3f}")
col3.metric("Training Rows", f"{train_rows:,}")

st.divider()

st.subheader("Enter Property Details")
st.write("Adjust the property features below and click **Predict House Price**.")

# Use dataset medians as sensible, real-data defaults.
dataset = load_data()
medians = dataset[feature_columns].median(numeric_only=True)

primary_features = [
    "Overall Qual",
    "Gr Liv Area",
    "Garage Cars",
    "Garage Area",
    "Total Bsmt SF",
    "1st Flr SF",
    "2nd Flr SF",
    "Year Built",
    "Year Remod/Add",
    "Full Bath",
    "Half Bath",
    "Bedroom AbvGr",
    "TotRms AbvGrd",
    "Fireplaces",
    "Lot Area",
]
primary_features = [f for f in primary_features if f in feature_columns]

values = {}
left, right = st.columns(2)
for i, feature in enumerate(primary_features):
    container = left if i % 2 == 0 else right
    default = float(medians[feature]) if pd.notna(medians[feature]) else 0.0
    if feature in {"Overall Qual", "Garage Cars", "Full Bath", "Half Bath", "Bedroom AbvGr", "TotRms AbvGrd", "Fireplaces", "Year Built", "Year Remod/Add"}:
        values[feature] = container.number_input(
            feature, value=int(round(default)), step=1
        )
    else:
        values[feature] = container.number_input(
            feature, min_value=0.0, value=round(default, 2), step=10.0
        )

with st.expander("Advanced features"):
    advanced = [f for f in feature_columns if f not in primary_features]
    cols = st.columns(3)
    for i, feature in enumerate(advanced):
        default = float(medians[feature]) if pd.notna(medians[feature]) else 0.0
        values[feature] = cols[i % 3].number_input(
            feature, min_value=0.0, value=round(default, 2), step=10.0
        )

if st.button("🔮 Predict House Price", type="primary", use_container_width=True):
    input_df = pd.DataFrame([values], columns=feature_columns)
    input_df = input_df.apply(pd.to_numeric, errors="coerce")
    input_df["Gr Liv Area"] = np.log1p(input_df["Gr Liv Area"])

    log_prediction = float(model.predict(input_df)[0])
    prediction = max(0.0, float(np.expm1(log_prediction)))

    st.success("Prediction generated successfully!")
    st.metric("Estimated House Price", f"${prediction:,.0f}")
    st.caption("The estimate is produced by the trained Linear Regression pipeline.")

st.divider()
st.subheader("About this project")
st.markdown(
    """
    **End-to-End House Price Prediction System**

    - Data ingestion and cleaning
    - Missing-value handling
    - Feature engineering with log transformation
    - Z-score outlier detection
    - Train/test splitting
    - Scikit-learn Linear Regression pipeline
    - MLflow / ZenML project structure
    - Interactive Streamlit prediction interface
    """
)
