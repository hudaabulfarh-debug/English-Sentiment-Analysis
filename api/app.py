"""Local, offline inference on the team's fine-tuned model exports."""
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
import os
import re
import time
import logging
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = Path(os.environ.get("SENTIMENT_MODELS_DIR", str(ROOT / "models")))
KEYS = {
    "roberta": "RoBERTa",
    "albert": "ALBERT",
    "bert": "BERT",
    "distilbert": "DistilBERT",
    "electra": "ELECTRA-small",
    "baseline": "TF-IDF + Logistic Regression",
}
ModelKey = Literal["roberta", "albert", "bert", "distilbert", "electra", "baseline"]
log = logging.getLogger(__name__)

def normalize_label(label):
    name = str(label).strip().lower()
    if name in {"negative", "neg"}:
        return "Negative"
    if name in {"positive", "pos"}:
        return "Positive"
    raise ValueError(f"Unrecognized class label: {label!r}. Use the original trained export.")

def clean_text(value):
    # Same HTML break removal and whitespace normalization documented in Member 1 notebook.
    return re.sub(r"\s+", " ", re.sub(r"<br\s*/?>", " ", value, flags=re.I)).strip()

class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000, examples=["I loved the acting and the story."])
    model: ModelKey | None = Field(default=None, description="Defaults to the best available model (RoBERTa first).")

    @field_validator("text")
    @classmethod
    def valid_text(cls, value):
        result = clean_text(value)
        if not result:
            raise ValueError("Enter a non-empty English review.")
        return result

class Prediction(BaseModel):
    model: str
    label: Literal["Positive", "Negative"]
    confidence: float
    probabilities: dict[str, float]
    inference_ms: float

class Baseline:
    def __init__(self, path):
        import joblib
        self.model = joblib.load(path)
        self.labels = [normalize_label(x) for x in self.model.classes_]
        if set(self.labels) != {"Negative", "Positive"}:
            raise ValueError("Expected binary sentiment labels.")
        self.lock = Lock()

    def predict(self, text):
        with self.lock:
            values = self.model.predict_proba([text])[0]
        return dict(zip(self.labels, map(float, values)))

class Transformer:
    def __init__(self, path, device):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        ).to(self.device).eval()
        self.labels = [normalize_label(self.model.config.id2label[i]) for i in range(self.model.config.num_labels)]
        if set(self.labels) != {"Negative", "Positive"} or len(self.labels) != 2:
            raise ValueError("Expected the two labeled classes in the team's fine-tuned export.")
        self.lock = Lock()

    def predict(self, text):
        with self.lock, self.torch.inference_mode():
            inputs = self.tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            values = self.torch.softmax(self.model(**inputs).logits, dim=-1)[0].cpu().tolist()
        return dict(zip(self.labels, map(float, values)))

@asynccontextmanager
async def lifespan(app):
    app.state.models = {}
    app.state.failures = {}
    device = os.environ.get("SENTIMENT_DEVICE", "cpu")
    if device not in {"cpu", "cuda"}:
        raise ValueError("SENTIMENT_DEVICE must be cpu or cuda.")
    for key in KEYS:
        path = MODEL_ROOT / key
        if key == "baseline":
            path = path / "tfidf_logistic_regression.joblib"
        if not path.exists() or (key != "baseline" and not (path / "config.json").is_file()):
            app.state.failures[key] = "Model export not installed."
            continue
        try:
            # One initialization per installed model, outside request handlers.
            app.state.models[key] = Baseline(path) if key == "baseline" else Transformer(path, device)
        except Exception as exc:
            log.exception("Failed to initialize model %s", key)
            app.state.failures[key] = f"Could not load export ({type(exc).__name__}); check server log."
    app.state.default = next(iter(app.state.models), None)
    app.state.device = device
    yield
    app.state.models.clear()

app = FastAPI(
    title="English Sentiment Analysis",
    description="Classify movie reviews with the team's locally saved binary sentiment models.",
    version="1.0.0", lifespan=lifespan,
)

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")

@app.get("/health")
def health():
    return {
        "status": "ready" if "roberta" in app.state.models else ("degraded" if app.state.models else "unavailable"),
        "default_model": app.state.default,
        "loaded_models": list(app.state.models),
        "transformer_device": app.state.device,
    }

@app.get("/models")
def models():
    return {"default_model": app.state.default, "models": [
        {"id": key, "name": label, "available": key in app.state.models,
         "message": app.state.failures.get(key)}
        for key, label in KEYS.items()
    ]}

@app.post("/predict", response_model=Prediction)
def predict(request: PredictRequest):
    key = request.model or app.state.default
    if key is None or key not in app.state.models:
        raise HTTPException(status_code=503, detail="Selected model is not loaded. Import its trained submission ZIP and restart the server.")
    start = time.perf_counter()
    try:
        probabilities = app.state.models[key].predict(request.text)
    except Exception:
        log.exception("Prediction failed for %s", key)
        raise HTTPException(status_code=500, detail="Model inference failed. Check server log.")
    if set(probabilities) != {"Positive", "Negative"}:
        raise HTTPException(status_code=500, detail="Unexpected model class labels.")
    winner = max(probabilities, key=probabilities.get)
    return Prediction(model=key, label=winner, confidence=probabilities[winner],
                      probabilities=probabilities, inference_ms=1000*(time.perf_counter()-start))
