import streamlit as st
import pandas as pd
import numpy as np

# TITLE

st.title("Medical Insurance Cost Prediction")

st.write("Predict insurance charges using Machine Learning")

# LOAD DATA

@st.cache_data
def load_data():
    data = pd.read_csv("insurance.csv")
    return data

data = load_data()

st.subheader("Step 1: Original Dataset")
st.write(data.head())

# FEATURE ENGINEERING


st.subheader("Step 2: Feature Engineering")

# BMI Category
def bmi_category(bmi):

    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"

data["BMI_Category"] = data["bmi"].apply(bmi_category)
st.write("Dataset after adding BMI Category")
st.write(data[["bmi", "BMI_Category"]])

# Age Group
def age_group(age):

    if age < 30:
        return "Young"
    elif age < 50:
        return "Adult"
    else:
        return "Senior"

data["Age_Group"] = data["age"].apply(age_group)
st.write("Dataset after adding Age Group")
st.write(data[["age", "Age_Group"]])

# Interaction Feature
data["Smoker_BMI"] = data["bmi"] * (data["smoker"] == "yes").astype(int)
st.write("Dataset after adding Smoker_BMI interaction feature")
st.write(data[["bmi", "smoker", "Smoker_BMI"]])

st.write("Dataset after Feature Engineering")
st.write(data.head())

# OUTLIER DETECTION USING IQR

st.subheader("Step 3: Outlier Detection (IQR Method)")

Q1 = data["charges"].quantile(0.25)
Q3 = data["charges"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

data = data[(data["charges"] >= lower) & (data["charges"] <= upper)]

st.write("Dataset after removing outliers")
st.write(data.head())

# ENCODE CATEGORICAL VARIABLES

data = pd.get_dummies(data, drop_first=True)

st.subheader("Step 4: Encoded Dataset")
data = data.astype(int, errors='ignore')
st.write(data.head())

# SPLIT FEATURES AND TARGET

X = data.drop("charges", axis=1)
y = data["charges"]

st.subheader("Step 5: Features")
st.write(X.head())

# TRAIN TEST SPLIT

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MODEL TRAINING

st.subheader("Step 6: Model Training")

lin_model = LinearRegression()
lin_model.fit(X_train, y_train)

rf_model = RandomForestRegressor()
rf_model.fit(X_train, y_train)


st.success("Models Trained")

st.write("Linear Regression Coefficients:")
#table of feature names and coefficients
lin_coef_df = pd.DataFrame({'Feature': X.columns, 'Coefficient': lin_model.coef_})
st.table(lin_coef_df)
st.write("Random Forest Feature Importances:")
rf_importance_df = pd.DataFrame({'Feature': X.columns, 'Importance': rf_model.feature_importances_})
st.table(rf_importance_df)

# MODEL EVALUATION

st.subheader("Step 7: Model Evaluation")

# Linear Regression
lin_pred = lin_model.predict(X_test)

lin_mae = mean_absolute_error(y_test, lin_pred)
lin_rmse = np.sqrt(mean_squared_error(y_test, lin_pred))
lin_r2 = r2_score(y_test, lin_pred)

# Random Forest
rf_pred = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_r2 = r2_score(y_test, rf_pred)

st.write("### Linear Regression")
st.write("MAE:", lin_mae)
st.write("RMSE:", lin_rmse)
st.write("R²:", lin_r2)

st.write("### Random Forest")
st.write("MAE:", rf_mae)
st.write("RMSE:", rf_rmse)
st.write("R²:", rf_r2)

# PREDICTION FORM

st.subheader("Step 8: Predict Insurance Cost")

age = st.number_input("Age", 18, 100)

bmi = st.number_input("BMI", 10.0, 50.0)

children = st.slider("Children", 0, 5)

sex = st.selectbox("Sex", ["male", "female"])

smoker = st.selectbox("Smoker", ["yes", "no"])

region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])

# interaction feature
smoker_bmi = bmi if smoker == "yes" else 0

# Create input dataframe
input_data = pd.DataFrame({

    "age":[age],
    "bmi":[bmi],
    "children":[children],
    "Smoker_BMI":[smoker_bmi],
    "sex_male":[1 if sex=="male" else 0],
    "smoker_yes":[1 if smoker=="yes" else 0],
    "region_northwest":[1 if region=="northwest" else 0],
    "region_southeast":[1 if region=="southeast" else 0],
    "region_southwest":[1 if region=="southwest" else 0]

})

if st.button("Predict Insurance Cost"):

    # Create empty dataframe with same columns as training data
    input_df = pd.DataFrame(columns=X.columns)

    input_df.loc[0] = 0

    # Numeric features
    input_df["age"] = age
    input_df["bmi"] = bmi
    input_df["children"] = children

    # Interaction feature
    smoker_bmi = bmi if smoker == "yes" else 0
    input_df["Smoker_BMI"] = smoker_bmi

    # Sex encoding
    if "sex_male" in input_df.columns and sex == "male":
        input_df["sex_male"] = 1

    # Smoker encoding
    if "smoker_yes" in input_df.columns and smoker == "yes":
        input_df["smoker_yes"] = 1

    # Region encoding
    region_col = "region_" + region
    if region_col in input_df.columns:
        input_df[region_col] = 1

    # BMI Category encoding
    if bmi < 18.5:
        bmi_cat = "Underweight"
    elif bmi < 25:
        bmi_cat = "Normal"
    elif bmi < 30:
        bmi_cat = "Overweight"
    else:
        bmi_cat = "Obese"

    bmi_col = "BMI_Category_" + bmi_cat
    if bmi_col in input_df.columns:
        input_df[bmi_col] = 1

    # Age Group encoding
    if age < 30:
        age_group = "Young"
    elif age < 50:
        age_group = "Adult"
    else:
        age_group = "Senior"

    age_col = "Age_Group_" + age_group
    if age_col in input_df.columns:
        input_df[age_col] = 1

    # Prediction
    prediction = rf_model.predict(input_df)

    st.success(f"Estimated Insurance Charges: ${prediction[0]:,.2f}")