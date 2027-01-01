
##################################################################################################################
### Spliting Data ( Training + Validation + Testing ) & Data Preprocessing ( Label Encoding & Normalization ) ####
##################################################################################################################



import joblib
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import warnings

warnings.filterwarnings('ignore')

df = pd.read_csv("../data/cleaned_data.csv")

X = df.drop(columns=["Churn"])
y = df["Churn"].map({'No': 0,'Yes': 1})


#  تقسيم 70% تدريب و 30% لباقي البيانات
X_train , X_temp , y_train , y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

# تقسيم الـ 30% إلى قسمين متساويين: 15% تحقق و 15% اختبار
X_val , X_test , y_val , y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)


numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, numeric_features),
    ("cat", cat_pipe, categorical_features),
])

joblib.dump(
    {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "preprocessor": preprocessor,
    },
    "../app/artifacts/splits.joblib",
)

print("Train:", len(X_train), "Val:", len(X_val), "Test:", len(X_test))

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation and test data
X_val_processed = preprocessor.transform(X_val)

X_test_processed = preprocessor.transform(X_test)

# Display transformed dimensions
print("Original Training Shape:", X_train.shape)

print("Processed Training Shape:",
      X_train_processed.shape)

print("Processed Validation Shape:",
      X_val_processed.shape)

print("Processed Testing Shape:",
      X_test_processed.shape)

print("\nPreprocessing Completed Successfully!")