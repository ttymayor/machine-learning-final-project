import pathlib
import warnings

import kagglehub
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from lazypredict.Supervised import LazyClassifier
from matplotlib import font_manager
from pandas.core.dtypes.dtypes import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

font_path = pathlib.Path("fonts/LINESeedTW_TTF_Rg.ttf")
custom_font_prop = font_manager.FontProperties(fname=font_path)


def load_data() -> str:
    path = kagglehub.dataset_download("uom190346a/sleep-health-and-lifestyle-dataset")
    print(path)
    return path


def preprocess_data(data: pd.DataFrame) -> pd.DataFrame:
    # Perform data preprocessing steps here
    print(data.isnull().sum())

    # find NaN
    print("Find NaN")
    rows = data[pd.isna(data["Sleep Disorder"])]
    print(rows)
    # replace NaN with 'Nothing'
    data["Sleep Disorder"].fillna("Nothing", inplace=True)

    # fix BMI Category 'Normal Weight' to 'Normal'
    data["BMI Category"] = data["BMI Category"].replace("Normal Weight", "Normal")

    # find duplicates
    duplicate_rows = data[data.duplicated()]
    print("Duplicate Rows:")
    print(duplicate_rows)

    no_duplicates = data.drop_duplicates(subset=["Person ID", "Gender"])
    print("No Duplicates:")
    print(no_duplicates)

    #
    dict = {}
    for i in list(data.columns):
        dict[i] = data[i].value_counts().shape[0]

    pd.DataFrame(dict, index=["unique count"]).transpose()

    # find Objects types and do Label Encoding
    print("Objects types:")
    print(data.select_dtypes(include=["object"]).columns)

    label_encoder = LabelEncoder()
    cat_cols = ["Gender", "Occupation", "BMI Category", "Sleep Disorder"]
    for col in cat_cols:
        data[col] = label_encoder.fit_transform(data[col])
    print(data.tail(2))

    # process Blood Pressure
    # 140/95 to 140, 95
    data[["Systolic BP", "Diastolic BP"]] = data["Blood Pressure"].str.split(
        "/", expand=True
    )
    data[["Systolic BP", "Diastolic BP"]] = data[["Systolic BP", "Diastolic BP"]].apply(
        pd.to_numeric
    )
    data.drop("Blood Pressure", axis=1, inplace=True)
    print(data.head(2))

    # drop Person ID
    data.drop("Person ID", axis=1, inplace=True)

    print(data.info())

    return data


def correlation_heatmap(data: pd.DataFrame):
    plt.figure(figsize=(10, 8))
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
    plt.title("相關係數熱力圖 Correlation Heatmap", fontproperties=custom_font_prop)
    plt.show()


def predict(data: pd.DataFrame):
    # Initialize the StandardScaler
    scaler = StandardScaler()
    # Use LazyClassifier
    clf = LazyClassifier()

    X = data.drop("Sleep Disorder", axis=1)  # Features
    y = data["Sleep Disorder"]  # Target variable
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Fit and transform the scaler on the training data
    X_train_scaled = scaler.fit_transform(X_train)

    # Transform the testing data using the same scaler
    X_test_scaled = scaler.transform(X_test)

    models, predictions = clf.fit(X_train_scaled, X_test_scaled, y_train, y_test)

    # Print the model performance
    print(models)


def improve_model(data: pd.DataFrame):
    scaler = StandardScaler()
    clf = LazyClassifier()

    num_col = [
        "Age",
        "Sleep Duration",
        "Quality of Sleep",
        "Physical Activity Level",
        "Stress Level",
        "Heart Rate",
        "Daily Steps",
        "Systolic BP",
        "Diastolic BP",
    ]

    Q1 = data[num_col].quantile(0.25)
    Q3 = data[num_col].quantile(0.75)
    IQR = Q3 - Q1

    data = data[
        ~((data[num_col] < (Q1 - 1.5 * IQR)) | (data[num_col] > (Q3 + 1.5 * IQR))).any(
            axis=1
        )
    ]

    # Splitting the data into features (X) and the target variable (y)
    X = data.drop("Sleep Disorder", axis=1)  # Features
    y = data["Sleep Disorder"]  # Target variable

    # Splitting the data into training and testing sets (e.g., 80% training, 20% testing)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Fit and transform the scaler on the training data
    X_train_scaled = scaler.fit_transform(X_train)

    # Transform the testing data using the same scaler
    X_test_scaled = scaler.transform(X_test)

    models, predictions = clf.fit(X_train_scaled, X_test_scaled, y_train, y_test)

    # Print the model performance
    print(models)


def main() -> None:
    path = load_data()
    data = pd.read_csv(path + "/Sleep_health_and_lifestyle_dataset.csv")
    # print(data.head(20))
    # print(data.info())

    # Preprocess the data
    preprocessed_data = preprocess_data(data)

    # Visualize the data
    correlation_heatmap(preprocessed_data)

    # Predict
    predict(preprocessed_data)

    # After preprocessing, predict again
    improve_model(preprocessed_data)


if __name__ == "__main__":
    main()
