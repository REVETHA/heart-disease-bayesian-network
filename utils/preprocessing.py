import pandas as pd


def load_and_clean_data(path):

    data = pd.read_csv(path)

    # Remove unnecessary columns
    data = data.drop(columns=["id", "dataset"])

    # Drop columns with too many missing values
    data = data.drop(columns=["ca", "thal"])

    # Convert target to binary
    data["num"] = data["num"].apply(lambda x: 0 if x == 0 else 1)

    # Fill numeric missing values
    numeric_cols = ["trestbps", "chol", "thalch", "oldpeak"]

    for col in numeric_cols:
        data[col] = data[col].fillna(data[col].median())


    # Fill categorical missing values
    categorical_cols = ["fbs", "restecg", "exang", "slope", "cp", "sex"]

    for col in categorical_cols:
        data[col] = data[col].fillna(data[col].mode()[0])


    # -------- DISCRETIZATION -------- #

    data["age"] = pd.qcut(data["age"], 3, labels=["young", "middle", "old"])
    data["trestbps"] = pd.qcut(data["trestbps"], 3, labels=["low", "medium", "high"])
    data["chol"] = pd.qcut(data["chol"], 3, labels=["low", "medium", "high"])
    data["thalch"] = pd.qcut(data["thalch"], 3, labels=["low", "medium", "high"])
    data["oldpeak"] = pd.qcut(data["oldpeak"], 3, labels=["low", "medium", "high"])

    return data
