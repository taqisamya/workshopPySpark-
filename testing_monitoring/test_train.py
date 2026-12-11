import numpy as np
import pytest
from unittest.mock import patch
from train import load_data, train, evaluate, log_run

SEUIL_F1 = 0.90


@pytest.fixture
def data():
    return load_data()


# --- Tests des données ---
def test_pas_de_valeurs_manquantes(data):
    X_train, X_test, y_train, y_test = data
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()


def test_labels_binaires(data):
    _, _, y_train, _ = data
    assert set(np.unique(y_train)) == {0, 1}


# --- Tests du modèle ---
def test_f1_au_dessus_du_seuil(data):
    X_train, X_test, y_train, y_test = data
    model = train(X_train, y_train)
    assert evaluate(model, X_test, y_test) >= SEUIL_F1


def test_reproductible(data):
    X_train, X_test, y_train, y_test = data
    f1_a = evaluate(train(X_train, y_train), X_test, y_test)
    f1_b = evaluate(train(X_train, y_train), X_test, y_test)
    assert f1_a == f1_b


# --- Test avec mock : MLflow n'est pas vraiment appelé ---
def test_log_run_appelle_mlflow():
    with patch("train.mlflow") as mock_mlflow:
        log_run({"n_estimators": 50}, 0.95)
    mock_mlflow.log_params.assert_called_once_with({"n_estimators": 50})
    mock_mlflow.log_metric.assert_called_once_with("f1", 0.95)


