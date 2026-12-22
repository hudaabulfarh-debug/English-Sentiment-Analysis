"""Local smoke-test using a tiny fixture; never substitute this for trained team model exports."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
from api import app as service

class ApiTests(unittest.TestCase):
    def test_real_baseline_pipeline_and_missing_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            (path/"baseline").mkdir()
            model=make_pipeline(TfidfVectorizer(), LogisticRegression())
            model.fit(["wonderful delightful amazing","excellent great love","bad awful boring","terrible disappointing hate"],["pos","pos","neg","neg"])
            joblib.dump(model,path/"baseline"/"tfidf_logistic_regression.joblib")
            with patch.object(service,"MODEL_ROOT",path), TestClient(service.app) as c:
                self.assertEqual(c.get("/health").json()["loaded_models"], ["baseline"])
                self.assertEqual(c.get("/health").json()["status"], "degraded")
                self.assertEqual(c.get("/docs").status_code, 200)
                self.assertEqual(c.get("/").status_code, 200)
                for text in ["wonderful delightful amazing","terrible disappointing hate"]:
                    p=c.post("/predict", json={"text":text,"model":"baseline"})
                    self.assertEqual(p.status_code,200)
                    d=p.json()
                    self.assertAlmostEqual(sum(d["probabilities"].values()),1)
                    self.assertEqual(d["confidence"], max(d["probabilities"].values()))
                    self.assertEqual(d["model"],"baseline")
                self.assertEqual(c.post("/predict",json={"text":"   "}).status_code,422)
                self.assertEqual(c.post("/predict",json={"text":"test","model":"unknown"}).status_code,422)
                self.assertEqual(c.post("/predict",json={"text":"great movie","model":"roberta"}).status_code,503)
                self.assertEqual(c.post("/predict",json={"text":"great movie"}).status_code,200)

if __name__=="__main__":
    unittest.main()
