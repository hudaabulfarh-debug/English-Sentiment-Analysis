# English Sentiment Analysis — Deployment Bonus

Local FastAPI + browser front end with live predictions from the team's fine-tuned sentiment models. This implementation covers the requested mechanisms for FastAPI, front end and real-time inference (4 potential bonus points after demonstrating them working). Quantization was separately evaluated in the executed RoBERTa quantization notebook.

## 1. Export and import the real weights

In each completed Colab notebook, run this new cell in the same runtime that saved the submission:
```python
from google.colab import files
files.download(zip_path)
```
If the runtime was disconnected, check your saved Drive/output archive first. Do not point to a new, untrained base checkpoint. Copy the downloaded archives to a convenient local directory. The notebook files alone do not contain model weights.

Extract this bonus ZIP to a folder. Open a terminal in that folder. Import the exact latest RoBERTa submission ZIP (best original-test F1), and at least one more model so model selection can be demonstrated:
```powershell
python import_model.py roberta "C:\path\to\roberta_submission.zip"
python import_model.py albert "C:\path\to\albert_submission.zip"
```
Change paths to your actual ZIP filenames. Other supported model identifiers: distilbert, bert, electra, baseline. Example:
```powershell
python import_model.py baseline "C:\path\to\baseline_submission.zip"
```
Use only ZIPs produced by teammates you trust. Never load untrusted Joblib or PyTorch checkpoint files.

## 2. Install dependencies (Windows)
Recommended Python 3.12 on a CPU laptop:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
If Python 3.12 isn't installed, install it or use a compatible installed Python version. For CPU-only PyTorch, use the official CPU wheel installation method if the standard installation is unsuitable. Package pins for Transformers, scikit-learn and joblib match the executed notebooks; dependency installation on your computer is not independently verified here.

## 3. Start the local service
```powershell
.\.venv\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```
On macOS/Linux, use `.venv/bin/python` instead. Open:
- http://127.0.0.1:8000/ — live front end.
- http://127.0.0.1:8000/docs — Swagger UI.
- http://127.0.0.1:8000/health — confirm the loaded models.
- http://127.0.0.1:8000/models — inspect model availability.

The API loads installed exports once at startup. Missing or broken exports are listed as unavailable; nothing downloads automatically. Default model is RoBERTa when installed successfully; other models are ranked by reported original-test F1. Restart after importing more models. Default device CPU; optionally set SENTIMENT_DEVICE=cuda if you have PyTorch with working CUDA. Import only two or three models first if RAM is limited.

## 4. Swagger demonstration
Open /docs, select POST /predict → Try it out. Send:
```json
{"text":"I loved the acting and the story.","model":"roberta"}
```
A successful response contains label, confidence (0–1), both class probabilities, selected model and measured inference milliseconds. These are actual probabilities from installed weights, not fixed demo values. Try empty text for validation and an alternative installed model. Use the browser UI to type a review; with live mode enabled the API is called after a 450 ms typing pause. Test the positive and negative examples (the model may make mistakes). The latency shown includes the inference pipeline, not browser network time.

## 5. Evaluation context
Your test set contains 25,000 reviews; the original results reported RoBERTa 94.51% accuracy and 94.57% positive-class F1. Overlapping review text was disclosed in the notebooks; the deployment does not repair that evaluation limitation. Scores are not recalculated by this API. Input normalization removes HTML line breaks and normalizes whitespace; Transformers use the saved tokenizer and max_length=256. Confidence is the model's estimated probability, not a guarantee.

## 6. Repository placement
Copy api/, import_model.py and requirements.txt into your GitHub project alongside notebooks/, models/ and docs/. Avoid committing large model files directly; use approved storage/download links. Keep your project-level README and add these deployment instructions. Each member should make their own contribution commits.

## Validation scope
The included service can be tested locally. Real pretrained weights and tokenizer files must come from your team's exports; this package does not contain them. The tests use a small local classifier only to verify request routing and validation; they do not certify accuracy of the team's RoBERTa model. The local demo has three installed models (RoBERTa, ALBERT and baseline) with observed example predictions; the remaining three still require trained weights and testing. See Bonus_Validation.md. Install the genuine weights and confirm the Swagger and browser predictions before claiming the deployment bonus.
