import unittest
from unittest.mock import patch
import numpy as np
from train import load_data, train, evaluate, log_run

SEUIL_F1 = 0.90


class TestDonnees(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Équivalent de la fixture pytest : exécuté une seule fois pour la classe
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = load_data()

    def test_pas_de_valeurs_manquantes(self):
        self.assertFalse(np.isnan(self.X_train).any())
        self.assertFalse(np.isnan(self.X_test).any())

    def test_labels_binaires(self):
        self.assertEqual(set(np.unique(self.y_train)), {0, 1})


class TestModele(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = load_data()

    def test_f1_au_dessus_du_seuil(self):
        model = train(self.X_train, self.y_train)
        f1 = evaluate(model, self.X_test, self.y_test)
        self.assertGreaterEqual(f1, SEUIL_F1)

    def test_reproductible(self):
        f1_a = evaluate(train(self.X_train, self.y_train), self.X_test, self.y_test)
        f1_b = evaluate(train(self.X_train, self.y_train), self.X_test, self.y_test)
        self.assertEqual(f1_a, f1_b)


class TestMock(unittest.TestCase):

    @patch("train.mlflow")
    def test_log_run_appelle_mlflow(self, mock_mlflow):
        log_run({"n_estimators": 50}, 0.95)
        mock_mlflow.log_params.assert_called_once_with({"n_estimators": 50})
        mock_mlflow.log_metric.assert_called_once_with("f1", 0.95)


if __name__ == "__main__":
    unittest.main()