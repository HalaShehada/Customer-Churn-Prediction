
##################################################################################################################
############ Training Second Model ( Random Forest ) Using GridSearchCV With 5-Fold Cross-Validation #############
##################################################################################################################

import joblib
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

import warnings

warnings.filterwarnings('ignore')


data = joblib.load("../app/artifacts/splits.joblib")
X_train, y_train = data["X_train"], data["y_train"]
preprocessor = data["preprocessor"]

pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("clf", RandomForestClassifier(random_state=42, n_jobs=-1)),
])

param_grid = {
    "clf__n_estimators": [150, 200, 300],
    "clf__max_depth": [6, 8, 12, None],
    "clf__max_features": ["sqrt", "log2", 0.5, None],
    "clf__class_weight": [None, "balanced"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
grid.fit(X_train, y_train)

joblib.dump(grid.best_estimator_, "../app/artifacts/rf_model.joblib")
print("Random Forest Best CV ROC-AUC :", round(grid.best_score_, 4))
print("Random Forest Best Parameters Are :", grid.best_params_)

