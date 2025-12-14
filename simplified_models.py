import warnings

import kagglehub
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")


def load_data():
    # path = kagglehub.dataset_download("uom190346a/sleep-health-and-lifestyle-dataset")
    # df = pd.read_csv(path + "/Sleep_health_and_lifestyle_dataset.csv")
    path = kagglehub.dataset_download(
        "fortressenebe/sleep-health-and-lifestyle-dataset-extended"
    )
    df = pd.read_csv(path + "/expanded_sleep_health_dataset.csv")
    print("載入成功")
    return df


def preprocess_data(data: pd.DataFrame) -> pd.DataFrame:
    """預處理數據"""
    print("1. Preprocessing")

    data["Sleep Disorder"].fillna("Nothing", inplace=True)
    data["BMI Category"] = data["BMI Category"].replace("Normal Weight", "Normal")

    initial_rows = len(data)
    data = data.drop_duplicates(subset=["Person ID", "Gender"])

    label_encoder = LabelEncoder()
    cat_cols = ["Gender", "Occupation", "BMI Category", "Sleep Disorder"]
    for col in cat_cols:
        data[col] = label_encoder.fit_transform(data[col])

    data[["Systolic BP", "Diastolic BP"]] = data["Blood Pressure"].str.split(
        "/", expand=True
    )
    data[["Systolic BP", "Diastolic BP"]] = data[["Systolic BP", "Diastolic BP"]].apply(
        pd.to_numeric
    )
    data.drop("Blood Pressure", axis=1, inplace=True)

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

    initial_outliers = len(data)
    data = data[
        ~((data[num_col] < (Q1 - 1.5 * IQR)) | (data[num_col] > (Q3 + 1.5 * IQR))).any(
            axis=1
        )
    ]

    data.drop("Person ID", axis=1, inplace=True)

    print(f"- 移除重複: {initial_rows - len(data)}")
    print(f"- 移除異常值: {initial_outliers - len(data)}")
    print(f"- 最終樣本數: {len(data)}\n")

    return data


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Feature Engineering"""
    print("2. Feature Engineering")

    df = data.copy()

    df["BP_Index"] = df["Systolic BP"] * 0.6 + df["Diastolic BP"] * 0.4
    df["BP_Ratio"] = df["Systolic BP"] / (df["Diastolic BP"] + 1)
    df["Pulse_Pressure"] = df["Systolic BP"] - df["Diastolic BP"]

    df["Sleep_Quality_Score"] = df["Quality of Sleep"] * df["Sleep Duration"] / 10
    df["Sleep_Quality_Ratio"] = df["Quality of Sleep"] / (df["Sleep Duration"] + 0.1)

    df["Activity_Score"] = df["Physical Activity Level"] * df["Daily Steps"] / 5000
    df["Activity_to_Stress"] = df["Physical Activity Level"] / (df["Stress Level"] + 1)

    df["Health_Index"] = (
        df["Quality of Sleep"] * 0.3
        + df["Sleep Duration"] / 8 * 10 * 0.3
        + df["Physical Activity Level"] * 0.2
        + (10 - df["Stress Level"]) * 0.2
    )

    df["Age_Group"] = pd.cut(
        df["Age"], bins=[0, 30, 40, 50, 100], labels=[0, 1, 2, 3]
    ).astype(int)

    df["Sleep_Category"] = pd.cut(
        df["Sleep Duration"],
        bins=[0, 5, 6, 7, 8, 12],
        labels=[0, 1, 2, 3, 4],
    ).astype(int)

    new_features = len(df.columns) - len(data.columns)
    print(f"- 新增特徵: {new_features}")
    print(f"- 總特徵數: {len(df.columns) - 1}\n")

    return df


# 平衡數據
def balance_data(X, y):
    print("3. Balancing")

    unique, counts = np.unique(y, return_counts=True)

    max_count = counts.max()
    target_count = int(max_count * 0.7)

    X_balanced = X.copy()
    y_balanced = y.copy()

    for class_label in unique[1:]:
        class_indices = np.where(y == class_label)[0]
        if len(class_indices) < target_count:
            indices_to_add = np.random.choice(
                class_indices, size=target_count - len(class_indices), replace=True
            )
            X_balanced = pd.concat(
                [X_balanced, X_balanced.iloc[indices_to_add]], ignore_index=True
            )
            y_balanced = pd.concat(
                [y_balanced, y_balanced.iloc[indices_to_add]], ignore_index=True
            )

    majority_indices = np.where(y_balanced == unique[0])[0]
    if len(majority_indices) > target_count:
        keep_indices = np.random.choice(
            majority_indices, size=target_count, replace=False
        )
        other_indices = np.where(y_balanced != unique[0])[0]
        final_indices = np.concatenate([keep_indices, other_indices])
        X_balanced = X_balanced.iloc[final_indices].reset_index(drop=True)
        y_balanced = y_balanced.iloc[final_indices].reset_index(drop=True)

    print(f"- 訓練集大小: {len(X_balanced)}")
    print("- 類別分佈均衡化完成\n")

    return X_balanced, y_balanced


def create_models():
    """Create 6 classic models"""
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        ),
        "SVM": SVC(kernel="rbf", C=10, gamma="scale", random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=15, min_samples_split=5, random_state=42
        ),
    }
    return models


def train_models(X_train, X_test, y_train, y_test):
    """Train all models"""
    print("4. Training")

    models = create_models()
    results = {}

    for name, model in models.items():
        pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", model)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        results[name] = {
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "model": pipeline,
            "y_pred": y_pred,
        }

        print(f"  ✓ {name:<30} | Acc: {acc:.4f} | F1: {f1:.4f}")

    print()
    return results


def create_metrics_comparison(results):
    """Create multi-metric comparison chart"""
    sorted_results = sorted(
        results.items(), key=lambda x: x[1]["accuracy"], reverse=True
    )

    model_names = []
    accuracies, precisions, recalls, f1_scores = [], [], [], []

    for name, metrics in sorted_results:
        model_names.append(name.split("(")[0].strip())
        accuracies.append(metrics["accuracy"])
        precisions.append(metrics["precision"])
        recalls.append(metrics["recall"])
        f1_scores.append(metrics["f1"])

    fig = go.Figure(
        data=[
            go.Bar(name="Accuracy", x=model_names, y=accuracies),
            go.Bar(name="Precision", x=model_names, y=precisions),
            go.Bar(name="Recall", x=model_names, y=recalls),
            go.Bar(name="F1-Score", x=model_names, y=f1_scores),
        ]
    )

    fig.update_layout(
        title="模型性能對比",
        xaxis=dict(title="Model"),
        yaxis=dict(title="Score"),
        barmode="group",
        height=500,
        width=1000,
        template="plotly_white",
    )

    fig.show()


def plot_feature_importance(best_model, feature_names, best_model_name):
    """繪製特徵重要性圖表"""
    clf = best_model.named_steps["classifier"]

    if not hasattr(clf, "feature_importances_"):
        print(f"⚠️  {best_model_name} 不支持特徵重要性分析\n")
        return

    importance = clf.feature_importances_
    sorted_indices = np.argsort(importance)[::-1]
    sorted_importance = importance[sorted_indices]
    sorted_features = feature_names[sorted_indices]

    top_n = min(10, len(sorted_features))
    sorted_features_top = sorted_features[:top_n]
    sorted_importance_top = sorted_importance[:top_n]

    fig = go.Figure(
        data=go.Bar(
            x=sorted_importance_top,
            y=sorted_features_top,
            orientation="h",
            marker=dict(
                color=sorted_importance_top, colorscale="Viridis", showscale=True
            ),
        )
    )

    fig.update_layout(
        title=f"特徵重要性 - {best_model_name} (Top {top_n})",
        xaxis=dict(title="Importance"),
        yaxis=dict(title="Feature"),
        height=600,
        width=900,
        template="plotly_white",
        yaxis_autorange="reversed",
    )

    fig.show()


def print_results(results, y_test):
    """Print results"""

    sorted_results = sorted(
        results.items(), key=lambda x: x[1]["accuracy"], reverse=True
    )

    best_name, best_metrics = sorted_results[0]
    best_accuracy = best_metrics["accuracy"]
    best_pred = best_metrics["y_pred"]

    print(classification_report(y_test, best_pred))

    cm = confusion_matrix(y_test, best_pred)
    print(cm)

    return best_name, best_accuracy, sorted_results


def main():
    """主程序"""
    data = load_data()
    preprocessed = preprocess_data(data)
    engineered = engineer_features(preprocessed)

    X = engineered.drop("Sleep Disorder", axis=1)
    y = engineered["Sleep Disorder"]

    X_balanced, y_balanced = balance_data(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced
    )

    results = train_models(X_train, X_test, y_train, y_test)
    best_name, best_accuracy, sorted_results = print_results(results, y_test)

    # generate visualization charts
    create_metrics_comparison(results)

    print("特徵重要性")
    best_model = results[best_name]["model"]
    plot_feature_importance(best_model, X.columns, best_name)

    print("交叉驗證")
    cv_scores = cross_val_score(
        best_model, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1
    )

    print(f"CV 分數: {[f'{score:.4f}' for score in cv_scores]}")
    print(f"CV 平均: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n")

    return best_name, best_accuracy, sorted_results


if __name__ == "__main__":
    best_name, best_accuracy, sorted_results = main()
