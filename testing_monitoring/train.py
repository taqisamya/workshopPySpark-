import mlflow
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


def load_data():
    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y, test_size=0.2, random_state=42)


def train(X_train, y_train, n_estimators=50, max_depth=6):
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    return f1_score(y_test, model.predict(X_test))


def log_run(params, f1):
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metric("f1", f1)