
# Titanic Feature Engineering Pipeline Assignment
# Author: <your name>
# Dataset: Titanic survival prediction, 891 samples, classification target = Survived

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix

RANDOM_STATE = 42
DATA_PATH = os.path.join("data", "titanic.csv")
OUT_DIR = "outputs"
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# 1. Data loading

df = pd.read_csv(DATA_PATH)
print("Data shape:", df.shape)
print(df.head())
print(df.info())
print(df.describe(include="all"))

# 2. EDA tables
missing_ratio = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False).reset_index()
missing_ratio.columns = ["column", "missing_ratio_percent"]
missing_ratio.to_csv(os.path.join(OUT_DIR, "missing_ratio.csv"), index=False)

num_cols_original = ["Age", "SibSp", "Parch", "Fare"]
outlier_rows = []
for col in num_cols_original:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_rows.append([col, lower, upper, int(count), round(count / len(df) * 100, 2)])
outlier_table = pd.DataFrame(outlier_rows, columns=["column", "lower_bound", "upper_bound", "outlier_count", "outlier_percent"])
outlier_table.to_csv(os.path.join(OUT_DIR, "outlier_table.csv"), index=False)

target_dist = df["Survived"].value_counts(normalize=True).rename_axis("Survived").reset_index(name="ratio")
target_dist["count"] = df["Survived"].value_counts().sort_index().values
target_dist.to_csv(os.path.join(OUT_DIR, "target_distribution.csv"), index=False)

# 3. EDA visualizations
sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))
sns.histplot(df["Age"].dropna(), bins=30, kde=True, color="steelblue")
plt.title("Age Distribution")
plt.xlabel("Age")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "hist_age.png"), dpi=160)
plt.close()

plt.figure(figsize=(8, 5))
sns.histplot(df["Fare"], bins=35, kde=True, color="steelblue")
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "hist_fare.png"), dpi=160)
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df[["Age", "Fare"]], color="lightblue")
plt.title("Boxplot of Age and Fare")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "box_age_fare.png"), dpi=160)
plt.close()

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Survived", color="steelblue")
plt.title("Target Distribution: Survived")
plt.xlabel("Survived (0=Dead, 1=Survived)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "count_survived.png"), dpi=160)
plt.close()

plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="Sex", y="Survived", color="steelblue")
plt.title("Survival Rate by Sex")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "bar_survival_by_sex.png"), dpi=160)
plt.close()

plt.figure(figsize=(8, 6))
corr_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
sns.heatmap(df[corr_cols].corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "heatmap_corr.png"), dpi=160)
plt.close()

# 4. Feature engineering

def add_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
    data["IsAlone"] = (data["FamilySize"] == 1).astype(int)
    data["FarePerPerson"] = data["Fare"] / data["FamilySize"].replace(0, 1)
    data["HasCabin"] = data["Cabin"].notna().astype(int)

    title = data["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).fillna("Unknown")
    common_titles = ["Mr", "Miss", "Mrs", "Master"]
    data["Title"] = title.where(title.isin(common_titles), "Other")

    data["AgeGroup"] = pd.cut(
        data["Age"],
        bins=[0, 12, 18, 35, 60, np.inf],
        labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"]
    ).astype("object").fillna("Unknown")
    return data

fe_df = add_features(df)
fe_df.to_csv(os.path.join(OUT_DIR, "titanic_with_engineered_features.csv"), index=False)

feature_cols = [
    "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
    "FamilySize", "IsAlone", "FarePerPerson", "HasCabin", "Title", "AgeGroup"
]
target_col = "Survived"

X = fe_df[feature_cols]
y = fe_df[target_col]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# 5. Pipeline functions

def make_preprocessor(num_strategy="median", encoder="onehot", scaler="standard"):
    numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone", "FarePerPerson", "HasCabin"]
    categorical_features = ["Sex", "Embarked", "Title", "AgeGroup"]

    scaler_obj = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
        "none": "passthrough",
    }[scaler]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy=num_strategy)),
        ("scaler", scaler_obj),
    ])

    if encoder == "onehot":
        cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif encoder == "label":
        cat_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        cat_encoder = "passthrough"

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", cat_encoder),
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features),
    ])


def get_feature_names(preprocessor):
    names = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "remainder" and trans == "drop":
            continue
        if name == "num":
            names.extend(cols)
        elif name == "cat":
            encoder = trans.named_steps["encoder"]
            if hasattr(encoder, "get_feature_names_out"):
                names.extend(encoder.get_feature_names_out(cols).tolist())
            else:
                names.extend(cols)
    return np.array(names)

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced"),
}

experiments = [
    {"experiment": "Exp-1", "missing": "mean", "encoding": "onehot", "scaling": "standard", "feature_selection": False, "description": "Mean + One-Hot + StandardScaler"},
    {"experiment": "Exp-2", "missing": "median", "encoding": "label", "scaling": "minmax", "feature_selection": True, "description": "Median + Label/Ordinal + MinMaxScaler + SelectKBest"},
    {"experiment": "Exp-3", "missing": "most_frequent", "encoding": "onehot", "scaling": "robust", "feature_selection": True, "description": "Most Frequent + One-Hot + RobustScaler + SelectKBest"},
]

results = []
fitted_objects = {}

# Base: no imputation/encoding/scaling/feature selection - use only complete numeric variables with no missing values.
base_features = ["Pclass", "SibSp", "Parch", "Fare"]
X_base = fe_df[base_features]
y_base = fe_df[target_col]
Xb_train, Xb_test, yb_train, yb_test = train_test_split(X_base, y_base, test_size=0.2, random_state=RANDOM_STATE, stratify=y_base)

for model_name, model in models.items():
    model.fit(Xb_train, yb_train)
    pred = model.predict(Xb_test)
    proba = model.predict_proba(Xb_test)[:, 1] if hasattr(model, "predict_proba") else pred
    results.append({
        "Experiment": "Base",
        "Missing": "None",
        "Encoding": "None",
        "Scaling": "None",
        "Feature Selection": "None",
        "Model": model_name,
        "Accuracy": accuracy_score(yb_test, pred),
        "Precision": precision_score(yb_test, pred),
        "Recall": recall_score(yb_test, pred),
        "F1": f1_score(yb_test, pred),
        "ROC_AUC": roc_auc_score(yb_test, proba),
    })
    fitted_objects[("Base", model_name)] = model

for exp in experiments:
    pre = make_preprocessor(exp["missing"], exp["encoding"], exp["scaling"])
    pre.fit(X_train, y_train)
    n_features = pre.transform(X_train).shape[1]
    k = min(15, n_features)

    for model_name, model in models.items():
        steps = [("preprocess", make_preprocessor(exp["missing"], exp["encoding"], exp["scaling"]))]
        if exp["feature_selection"]:
            steps.append(("select", SelectKBest(score_func=f_classif, k=k)))
        steps.append(("model", model))
        pipe = Pipeline(steps=steps)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else pred
        results.append({
            "Experiment": exp["experiment"],
            "Missing": exp["missing"],
            "Encoding": exp["encoding"],
            "Scaling": exp["scaling"],
            "Feature Selection": f"SelectKBest top {k}" if exp["feature_selection"] else "None",
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC_AUC": roc_auc_score(y_test, proba),
        })
        fitted_objects[(exp["experiment"], model_name)] = pipe

results_df = pd.DataFrame(results)
for col in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
    results_df[col] = results_df[col].round(4)
results_df.to_csv(os.path.join(OUT_DIR, "experiment_results.csv"), index=False)
print("\nExperiment results")
print(results_df)

# Feature selection ablation: same preprocessing as Exp-3, RF with/without selection
ablation_rows = []
for use_fs in [False, True]:
    pre = make_preprocessor("most_frequent", "onehot", "robust")
    pre.fit(X_train, y_train)
    k = min(15, pre.transform(X_train).shape[1])
    steps = [("preprocess", make_preprocessor("most_frequent", "onehot", "robust"))]
    if use_fs:
        steps.append(("select", SelectKBest(score_func=f_classif, k=k)))
    steps.append(("model", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced")))
    pipe = Pipeline(steps=steps)
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    ablation_rows.append({
        "Setting": "With SelectKBest" if use_fs else "Without SelectKBest",
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "F1": round(f1_score(y_test, pred), 4),
        "ROC_AUC": round(roc_auc_score(y_test, proba), 4),
    })
ablation_df = pd.DataFrame(ablation_rows)
ablation_df.to_csv(os.path.join(OUT_DIR, "feature_selection_ablation.csv"), index=False)
print("\nFeature selection ablation")
print(ablation_df)

# 6. GridSearchCV for extra reproducibility/bonus
best_exp_name = results_df.sort_values(["F1", "ROC_AUC"], ascending=False).iloc[0]["Experiment"]
# Use a robust candidate pipeline for grid search. RF usually performs well for mixed engineered features.
grid_pipe = Pipeline(steps=[
    ("preprocess", make_preprocessor("median", "onehot", "robust")),
    ("select", SelectKBest(score_func=f_classif, k=15)),
    ("model", RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced")),
])
param_grid = {
    "model__n_estimators": [100],
    "model__max_depth": [4, 6, None],
    "model__min_samples_split": [2],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(grid_pipe, param_grid=param_grid, scoring="f1", cv=cv, n_jobs=1)
grid.fit(X_train, y_train)
grid_pred = grid.predict(X_test)
grid_proba = grid.predict_proba(X_test)[:, 1]
grid_result = pd.DataFrame([{
    "Best Params": str(grid.best_params_),
    "CV Best F1": round(grid.best_score_, 4),
    "Test Accuracy": round(accuracy_score(y_test, grid_pred), 4),
    "Test Precision": round(precision_score(y_test, grid_pred), 4),
    "Test Recall": round(recall_score(y_test, grid_pred), 4),
    "Test F1": round(f1_score(y_test, grid_pred), 4),
    "Test ROC_AUC": round(roc_auc_score(y_test, grid_proba), 4),
}])
grid_result.to_csv(os.path.join(OUT_DIR, "gridsearch_result.csv"), index=False)
print("\nGridSearchCV result")
print(grid_result)

# 7. Feature importance from tuned RF pipeline
best_pipe = grid.best_estimator_
pre = best_pipe.named_steps["preprocess"]
all_names = get_feature_names(pre)
selector = best_pipe.named_steps["select"]
selected_names = all_names[selector.get_support()]
importances = best_pipe.named_steps["model"].feature_importances_
importance_df = pd.DataFrame({"feature": selected_names, "importance": importances}).sort_values("importance", ascending=False)
importance_df.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"), index=False)

plt.figure(figsize=(9, 6))
sns.barplot(data=importance_df.head(12), y="feature", x="importance", color="steelblue")
plt.title("Top Feature Importances - Tuned Random Forest")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=160)
plt.close()

# Confusion matrix for tuned model
plt.figure(figsize=(5.5, 4.5))
cm = confusion_matrix(y_test, grid_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Confusion Matrix - Tuned Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "confusion_matrix.png"), dpi=160)
plt.close()

print("\nTop feature importances")
print(importance_df.head(15))
print("\nClassification report for tuned RF")
print(classification_report(y_test, grid_pred))
