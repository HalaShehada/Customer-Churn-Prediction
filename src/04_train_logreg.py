
##################################################################################################################
######### Training First Model ( Logistic Regression ) Using GridSearchCV With 5-Fold Cross-Validation ###########
##################################################################################################################

import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

import warnings

warnings.filterwarnings('ignore')

data = joblib.load("../app/artifacts/splits.joblib")
X_train, y_train = data["X_train"], data["y_train"]
preprocessor = data["preprocessor"]

pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])

param_grid = [
    {
        "clf__solver": ["liblinear"],
        "clf__penalty": ["l1", "l2"],
        "clf__C": [0.1, 1.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    },
    {
        "clf__solver": ["lbfgs"],
        "clf__penalty": ["l2"],
        "clf__C": [0.1, 1.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    },
]

#For The New Version of Scikit-Learn Library The Hyperparameters Should Be as Following
#param_grid = [
#    {
#        "clf__solver": ["liblinear"],
#        "clf__l1_ratio": [0.0, 1.0],  # 0.0 ~ L2, 1.0 ~ L1
#        "clf__C": [0.1, 1.0, 10.0],
#        "clf__class_weight": [None, "balanced"],
#    },
#    {
#        "clf__solver": ["lbfgs"],
#        "clf__l1_ratio": [0.0],       # L2 فقط
#        "clf__C": [0.1, 1.0, 10.0],
#        "clf__class_weight": [None, "balanced"],
#    },
#
#]
#However, we adhered to the requirements specified in the assignment description.

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
grid.fit(X_train, y_train)

joblib.dump(grid.best_estimator_, "../app/artifacts/logreg_model.joblib")
print("Logistic Regression Best CV ROC-AUC :", round(grid.best_score_, 4))
print("Logistic Regression Best Parameters Are :", grid.best_params_)