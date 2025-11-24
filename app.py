import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# -------------------------
# Load Dataset
# -------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("winequality-red.csv")   # make sure this file is in same folder
    return df

# -------------------------
# Train Model
# -------------------------
@st.cache_resource
def train_model(df):
    df["quality_label"] = df["quality"].apply(lambda q: 1 if q >= 7 else 0)

    X = df.drop(["quality", "quality_label"], axis=1)
    y = df["quality_label"]

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    return model, scaler, df.drop(["quality", "quality_label"], axis=1).columns

# -------------------------
# Streamlit UI
# -------------------------
def main():
    st.title("🍷 Wine Quality Prediction")
    st.write("Enter the wine features to predict if it's Good (1) or Not Good (0).")

    df = load_data()
    model, scaler, features = train_model(df)

    st.subheader("Enter Wine Properties")

    user_input = []
    for col in features:
        value = st.number_input(f"{col}", float(df[col].min()), float(df[col].max()), float(df[col].mean()))
        user_input.append(value)

    if st.button("Predict"):
        input_array = np.array(user_input).reshape(1, -1)
        scaled_input = scaler.transform(input_array)
        prediction = model.predict(scaled_input)[0]

        st.success(f"Prediction: {'✅ Good Quality Wine' if prediction == 1 else '❌ Not Good'}")


if __name__ == "__main__":
    main()
