import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

MODEL_PATH = "rf_customer_segment.joblib"
SCALER_PATH = "rf_scaler.joblib"

FEATURES = ["Age", "Income", "Spending"]


def prepare_training_data(df):
    """
    Ensure required features exist.
    If not, generate reasonable proxy values.
    """

    df = df.copy()

    # Create proxy features if not present
    if "Age" not in df.columns:
        df["Age"] = 30  # default / average age

    if "Income" not in df.columns:
        df["Income"] = df.select_dtypes(include="number").iloc[:, -1]

    if "Spending" not in df.columns:
        df["Spending"] = df.select_dtypes(include="number").iloc[:, -1]

    return df[FEATURES + ["Cluster"]]


def train_model(df):
    """
    Train Random Forest using consistent features
    """

    df_train = prepare_training_data(df)

    X = df_train[FEATURES]
    y = df_train["Cluster"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_scaled, y)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)


def predict_cluster(input_data):
    """
    Predict cluster for new customer
    """

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    X = pd.DataFrame([input_data])[FEATURES]
    X_scaled = scaler.transform(X)

    return int(model.predict(X_scaled)[0])
