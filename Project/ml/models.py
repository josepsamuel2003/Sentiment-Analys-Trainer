from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def get_model(model_name):
    models = {
        "logreg": LogisticRegression(max_iter=1000),
        "dt": DecisionTreeClassifier(),
        "rf": RandomForestClassifier(),
        "xgb": XGBClassifier(eval_metric="logloss")
    }
    return models[model_name]