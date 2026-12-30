import unittest
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.features import prepare_features, make_pipeline, FEATURES, CATEGORICAL

class TestFeatures(unittest.TestCase):
    def setUp(self):
        row = {"tenure": 12, "MonthlyCharges": 25.0, "TotalCharges": "300"}
        row.update({col: "No" for col in CATEGORICAL})
        self.df = pd.DataFrame([row])

    def test_columns(self):
        self.assertEqual(list(prepare_features(self.df).columns), FEATURES)

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            prepare_features(self.df.drop(columns=["Contract"]))

    def test_blank_total(self):
        self.df["TotalCharges"] = " "
        self.assertTrue(prepare_features(self.df)["TotalCharges"].isna().all())

    def test_pipeline_fit(self):
        other = self.df.copy()
        other["tenure"] = 2
        other["TotalCharges"] = " "
        x = prepare_features(pd.concat([self.df, other], ignore_index=True))
        model = make_pipeline(LogisticRegression()).fit(x, [0, 1])
        self.assertEqual(model.predict_proba(x).shape, (2, 2))

if __name__ == "__main__":
    unittest.main()
