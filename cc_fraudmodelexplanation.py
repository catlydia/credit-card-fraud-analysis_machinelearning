# xgboost
# imblearn


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


from catboost.utils import eval_metric


from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    RocCurveDisplay,
    ConfusionMatrixDisplay,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


from sklearn.feature_extraction.text import TfidfVectorizer


# spam detection
from imblearn.over_sampling import SMOTE


from sklearn.pipeline import Pipeline


from sklearn.preprocessing import OneHotEncoder, StandardScaler


from xgboost import XGBClassifier


from sklearn.linear_model import LogisticRegression


from sklearn.ensemble import RandomForestClassifier


import xgboost as xgb
import joblib
import os
import time


from catboost import CatBoostClassifier




# --------------------------------
# 1. Load Dataset
# --------------------------------


train_df = pd.read_csv("fraudTrain.csv")
test_df = pd.read_csv("fraudTest.csv")


print(train_df["is_fraud"].value_counts())
print(test_df["is_fraud"].value_counts())


sns.countplot(x="is_fraud", data=train_df)
plt.xlabel("0 - Genuine, 1 - Fraud")
plt.ylabel("Number of transactions")
plt.show()




# --------------------------------
# 2. Rename Columns
# --------------------------------


train_df.rename(columns={"Unnamed: 0": "Trans Index"}, inplace=True)
test_df.rename(columns={"Unnamed: 0": "Trans Index"}, inplace=True)


print(train_df.head())
print(test_df.head())




# --------------------------------
# 3. Date Feature Engineering
# --------------------------------


train_df["trans_date_trans_time"] = pd.to_datetime(
    train_df["trans_date_trans_time"]
)


test_df["trans_date_trans_time"] = pd.to_datetime(
    test_df["trans_date_trans_time"]
)


for df in [train_df, test_df]:


    df["trans_hours"] = df["trans_date_trans_time"].dt.hour
    df["trans_day"] = df["trans_date_trans_time"].dt.day
    df["trans_month"] = df["trans_date_trans_time"].dt.month
    df["trans_weekday"] = df["trans_date_trans_time"].dt.dayofweek


print(df.head())




# --------------------------------
# 4. Age Feature Engineering
# --------------------------------


for df in [train_df, test_df]:


    df["dob"] = pd.to_datetime(df["dob"])


    df["age"] = (
        df["trans_date_trans_time"].dt.year -
        df["dob"].dt.year
    )


print(df["age"])




# --------------------------------
# 5. Distance Calculation
# --------------------------------


for df in [train_df, test_df]:


    lat1 = np.radians(df["lat"])
    long1 = np.radians(df["long"])


    lat2 = np.radians(df["merch_lat"])
    long2 = np.radians(df["merch_long"])


    dlat = lat2 - lat1
    dlog = long2 - long1


    x = (
        np.sin(dlat / 2) ** 2 +
        np.cos(lat1) * np.cos(lat2) *
        np.sin(dlog / 2) ** 2
    )


    c = 2 * np.arcsin(np.sqrt(x))


    df["dis_km"] = 6371 * c


print(df["dis_km"])




# --------------------------------
# 6. Drop Unnecessary Columns
# --------------------------------


total_start = time.perf_counter()


c_drop = [
    "trans_date_trans_time",
    "cc_num",
    "first",
    "last",
    "street",
    "dob",
    "long",
    "lat",
    "merch_lat",
    "merch_long",
    "trans_num"
]


train_df.drop(columns=c_drop, inplace=True, errors="ignore")
test_df.drop(columns=c_drop, inplace=True, errors="ignore")




# --------------------------------
# 7. Separate Features and Target
# --------------------------------


X = train_df.drop("is_fraud", axis=1)
y = train_df["is_fraud"]


X_test = test_df.drop("is_fraud", axis=1)
y_test = test_df["is_fraud"]


# Synchronize columns


X_test = X_test.reindex(columns=X.columns)




# --------------------------------
# 8. Handle Categorical Columns
# --------------------------------


cat_col = X.select_dtypes(
    include=["object", "string"]
).columns.tolist()


for col in cat_col:


    X[col] = X[col].fillna("unknown").astype(str)


    X_test[col] = (
        X_test[col].fillna("unknown").astype(str)
    )




# --------------------------------
# 9. Train Validation Split
# --------------------------------


X_train, X_test_val, y_train, y_test_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)




# --------------------------------
# 10. Preprocessing
# --------------------------------


num_col = X.select_dtypes(
    include=["number"]
).columns.tolist()




num_transform = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)




cat_transform = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)




preprocess = ColumnTransformer(
    transformers=[
        ("num", num_transform, num_col),
        ("cat", cat_transform, cat_col)
    ]
)




# --------------------------------
# 11. Logistic Regression
# --------------------------------


log_mode = Pipeline(
    steps=[
        ("preprocessor", preprocess),


        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ]
)




# --------------------------------
# 12. Random Forest
# --------------------------------


rand_forest = Pipeline(
    steps=[
        ("preprocessor", preprocess),


        ("model", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            max_depth=15
        ))
    ]
)




# --------------------------------
# 13. XGBoost
# --------------------------------


n_count = (y_train == 0).sum()
p_count = (y_train == 1).sum()


fraud_weight = n_count / p_count


print("Genuine:", n_count)
print("Fraud:", p_count)
print("Fraud weightage:", fraud_weight)




x_boost = Pipeline(
    steps=[
        ("preprocessor", preprocess),


        ("model", XGBClassifier(
            n_estimators=300,
            learning_rate=0.1,
            random_state=42,
            objective="binary:logistic",
            eval_metric="logloss",
            max_depth=6,
            subsample=0.8,
            scale_pos_weight=fraud_weight
        ))
    ]
)




# --------------------------------
# 14. CatBoost
# --------------------------------


x_cat_train = X_train.copy()
x_cat_test = X_test.copy()
x_cat_val = X_test_val.copy()




catboost_model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.1,
    depth=6,
    loss_function="Logloss",
    random_seed=42,
    class_weights=[1, fraud_weight],
    early_stopping_rounds=100
)




# --------------------------------
# 15. Model Training
# --------------------------------


start = time.perf_counter()


print("Logistic model training started")


log_mode.fit(X_train, y_train)


end_time = time.perf_counter()


print("Logistic model training completed")
print("Time:", end_time - start)




start = time.perf_counter()


print("Random Forest model training started")


rand_forest.fit(X_train, y_train)


end_time = time.perf_counter()


print("Random Forest model training completed")
print("Time:", end_time - start)




start = time.perf_counter()


print("XGBoost model training started")


x_boost.fit(X_train, y_train)


end_time = time.perf_counter()


print("XGBoost model training completed")
print("Time:", end_time - start)




start = time.perf_counter()


print("CatBoost model training started")


catboost_model.fit(
    x_cat_train,
    y_train,
    cat_features=cat_col,
    use_best_model=True,
    eval_set=(x_cat_val, y_test_val)
)


end_time = time.perf_counter()


print("CatBoost model training completed")
print("Time:", end_time - start)




# --------------------------------
# 16. Validation Predictions
# --------------------------------


l_model = log_mode.predict(X_test_val)


r_model = rand_forest.predict(X_test_val)


x_model = x_boost.predict(X_test_val)


c_model = catboost_model.predict(x_cat_val).ravel()




print("L model", l_model)
print("R model", r_model)
print("X model", x_model)
print("C model", c_model)




# --------------------------------
# 17. Store Trained Models
# --------------------------------


trained_model = {
    "LR": log_mode,
    "RF": rand_forest,
    "XBoost": x_boost,
    "CatBoost": catboost_model
}


joblib.dump(trained_model, "job_lib_fraud.pkl")




# --------------------------------
# 18. Model Comparison
# --------------------------------


results = []


prediction = {}


prob = {}




for name, model in trained_model.items():


    y_pred = model.predict(X_test).ravel()


    y_prob = model.predict_proba(X_test)[:, 1]


    prediction[name] = y_pred


    prob[name] = y_prob


    accuracy = accuracy_score(y_test, y_pred)


    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )


    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )


    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )


    roc_a = roc_auc_score(y_test, y_prob)


    pr_auc = average_precision_score(y_test, y_prob)




    results.append({


        "Model": name,


        "Accuracy": accuracy,


        "Precision": precision,


        "F1": f1,


        "recall": recall,


        "roc_curve": roc_a,


        "Pr_auc": pr_auc


    })




# --------------------------------
# 19. Results DataFrame
# --------------------------------


results_df = pd.DataFrame(results)


results_df.to_csv("fraud_compare.csv", index=False)


print(results_df)




# --------------------------------
# 20. Save CatBoost Model
# --------------------------------


catboost_model.save_model("fraud_catboost.cbm")




# --------------------------------
# 21. Model Comparison Graph
# --------------------------------


metric = [
    "Accuracy",
    "Precision",
    "F1",
    "recall",
    "roc_curve",
    "Pr_auc"
]


plt.figure(figsize=(13, 6))


results_df.set_index("Model")[metric].plot(kind="bar")


plt.xlabel("Classification Model")


plt.ylabel("Score")


plt.tight_layout()


plt.show()




total_end = time.perf_counter()


print("Total execution time:", total_end - total_start)




