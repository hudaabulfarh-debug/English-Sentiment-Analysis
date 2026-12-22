# English Sentiment Analysis — IMDB 50K

Binary classification of English movie reviews using a classical TF-IDF + Logistic Regression baseline and five pretrained Transformer architectures. The team investigates predictive quality, training cost, inference time, model size, interpretability, and a working local deployment.

## Dataset and reproducibility

Source: [Stanford Large Movie Review Dataset (IMDB)](https://ai.stanford.edu/~amaas/data/sentiment/). The original 25,000 labeled training reviews were stratified into 22,500 training and 2,500 validation reviews using seed 42; the original 25,000 labeled test reviews were held for final evaluation. Each split is balanced between positive and negative labels. The shared CSV schema is `text,label` with labels `neg` and `pos`. Cleaning removes HTML line breaks and normalizes whitespace while retaining sentiment-bearing language, including negation.

Place the team's exact three CSVs in `data/` before running notebooks. See [data instructions](data/README.md) for SHA-256 fingerprints. The CSVs are not included in this package. The baseline notebook documents acquisition and preprocessing; it loads and audits the team's already-prepared split rather than automatically downloading/rebuilding the source.

**Limitation:** normalized exact text overlap was found across train/validation (18 distinct pairwise shared texts), train/test (111), and validation/test (12). The original shared split is retained for comparison, not claimed to be leakage-free. A supplementary 24,676-row subset was evaluated for the baseline, ALBERT and ELECTRA; other supplementary metrics remain unreported. Rigorous resolution requires a common disjoint split with retraining, or an agreed explicitly documented sensitivity analysis across all models. See [comparison notebook](notebooks/07_Final_Model_Comparison.ipynb).

## Models and experimental design

- Baseline: TF-IDF (50,000 features, unigrams/bigrams) + Logistic Regression.
- DistilBERT: distilbert-base-uncased.
- BERT: bert-base-uncased.
- RoBERTa: FacebookAI/roberta-base.
- ALBERT: albert-base-v2.
- ELECTRA-small: google/electra-small-discriminator.

All Transformer notebooks use seed 42, fixed max length 256, effective training batch 16, two epochs of frozen feature extraction followed by two epochs of full fine-tuning. Checkpoints are selected using validation F1. Individual notebooks contain performance metrics, confusion matrices, error examples, LIME explanations and model export code. Baseline uses coefficient analysis.

## Original test-set results

All rows are measured results on the same 25,000 test reviews. Precision, recall and F1 refer to the positive class. The baseline, RoBERTa and ALBERT rows use the newer reruns created to save their deployment weights, not the earlier runs. ALBERT run: 20261222T035053283708Z. The new ALBERT accuracy is 92.872% (previous run 92.976%); the deployment weights and current results refer to this same new run.

| Model | Accuracy | Precision | Recall | F1 | Package (MiB) | Train (s) | Inference (ms/review) | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| RoBERTa | 94.51% | 93.53% | 95.63% | 94.57% | 478.91 | 837.99 | 3.674 | Tesla T4 |
| ALBERT | 92.87% | 92.22% | 93.65% | 92.93% | 46.75 | 1249.26 | 6.823 | Tesla T4 |
| BERT | 92.40% | 91.71% | 93.23% | 92.47% | 418.35 | 825.78 | 3.458 | Tesla T4 |
| DistilBERT | 91.72% | 91.32% | 92.22% | 91.76% | 256.11 | 409.04 | 1.644 | Tesla T4 |
| ELECTRA-small | 90.32% | 87.42% | 94.19% | 90.68% | 52.39 | 276.63 | 0.790 | Tesla T4 |
| Baseline | 89.20% | 88.88% | 89.62% | 89.25% | 0.95 | 25.36 | 0.834 | CPU |

RoBERTa leads quality on the original held-out split (94.51% accuracy, 94.57% F1; 1,373 errors). ELECTRA-small is the fastest Transformer in the reported GPU benchmark; ALBERT has the smallest Transformer package. The baseline is the smallest classical model.

**Benchmark scope:** Transformer inference was measured on an NVIDIA Tesla T4, 1,000 already-tokenized reviews, batch size 32, float32. The baseline timing is end-to-end TF-IDF + classification on CPU. Do not directly rank these heterogeneous timings as a fair deployment speed contest. The full comparison has plots, matrices, validation-stage improvements and examples: [Notebook](notebooks/07_Final_Model_Comparison.ipynb), [CSV](docs/model_comparison.csv).

## Deployment bonus

FastAPI + Uvicorn, HTML/CSS/JavaScript frontend, model selection and live predictions after a short typing pause. The app loads locally saved trained model exports once at startup, validates inputs, returns the label and confidence, and exposes Swagger UI.

The local demo was verified with RoBERTa, TF-IDF + Logistic Regression and ALBERT. ALBERT correctly classified both example reviews in the UI (99.9% displayed confidence for each). The remaining three model IDs require their saved trained weights and testing before they can be selected. No model files are bundled, because the deployment weights are saved separately in the team's Drive.

### Run on Windows (Python 3.12 recommended)

1. Extract this project. Place the team's saved RoBERTa, baseline and ALBERT submission ZIPs in the project directory (or provide their full paths). Download links are in [models/README.md](models/README.md). Import them:
   ```cmd
   python import_model.py roberta "roberta_submission.zip"
   python import_model.py baseline "baseline_submission.zip"
   python import_model.py albert "albert_submission.zip"
   ```
2. Install dependencies:
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install -r requirements.txt
   ```
3. Start the server:
   ```cmd
   python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
   ```
4. Open http://127.0.0.1:8000 for the frontend and http://127.0.0.1:8000/docs for Swagger. See [deployment setup](docs/Deployment_Setup.md) for additional details, model IDs and sample payloads.

### Quantization bonus

RoBERTa FP32 versus dynamic INT8 on CPU, 74 Linear layers quantized. The same balanced 500-test-review subset (seed 42, batch 8, max length 256, 2 CPU threads, x86 backend) was used for both models. Timings exclude tokenization and browser latency.

| Variant | Serialized state size | Accuracy | F1 | CPU inference / review |
|---|---:|---:|---:|---:|
| FP32 | 475.57 MiB | 96.00% | 96.05% | 860.79 ms |
| INT8 | 230.94 MiB | 93.80% | 94.00% | 653.19 ms |

51.44% lower state size, 24.12% lower inference time, approximately 2.20 percentage points lower subset accuracy. The FP32 model is still used in the browser deployment. The subset scores are not the 25,000-review leaderboard scores. The executed quantization notebook includes the final chart, 96.20% prediction agreement, both confusion matrices and a Drive save confirmation for the INT8 state and result files. See the [quantization notebook](notebooks/08_RoBERTa_Quantization_Bonus.ipynb) and [bonus evidence](docs/Bonus_Validation.md).

## Train and evaluate in Colab

Use GPU T4 for Transformer training; CPU is sufficient for baseline and quantization. Open the relevant notebook from `notebooks/` and run in sequence. Install missing training dependencies from `requirements-training.txt` if needed, using the versions documented by each notebook. The notebooks contain the original run instructions and recorded outputs.

## Repository structure

```text
data/           Exact team CSVs (add separately)
notebooks/      Data/baseline, 5 Transformer notebooks, comparison, quantization
models/         Local trained exports (add or link separately)
api/            FastAPI app and browser UI
docs/           Metrics, bonus evidence, deployment instructions
tests/          API smoke test
import_model.py
requirements.txt
requirements-training.txt
README.md
```

## Team roles

Complete member names and actual contributions before submitting. The initial five-member division was:

## Team Members and Responsibilities

| Member | Responsibility |
|---|---|
| Mohamed Essam | Data acquisition, EDA, preprocessing, dataset splitting and baseline |
| Nassem Yasser Kamel | DistilBERT |
| Neigar Mohamed Heikal | BERT-base |
| Huda Mohamed Abulfarh | RoBERTa |
| Salma Ahmed | ALBERT |

ELECTRA-small contribution: to be confirmed by the team before submission.

ELECTRA-small was added as the fifth Transformer; confirm and record its actual owner. Document the actual contributions to comparison, LIME/error analysis, deployment, quantization, README, GitHub and presentation rather than inventing member names or commits.

## Submission checklist

- [x] Six model/baseline notebooks with recorded runs
- [x] Unified metrics, confusion matrices, plots and explainability
- [x] Local bonus app observed running with three installed models
- [x] Quantization paired benchmark result observed
- [x] Quantization export/plot cell executed and saved
- [ ] Add exact team CSVs or a verified access/download link and instructions
- [x] Add download links for RoBERTa, baseline and ALBERT
- [ ] Obtain and install BERT, DistilBERT and ELECTRA-small exports for full model selection
- [ ] Confirm split-overlap handling with instructor/team and document the decision
- [ ] Confirm all actual contributions (including ELECTRA-small and bonus tasks) and individual GitHub commits
- [ ] Prepare the final presentation and required cover sheet

The repository contains the executed notebooks and deployment code; remaining submission tasks and access checks are listed above. No contributions or grades are claimed on behalf of team members.
## Trained Model Downloads
.
- [RoBERTa](https://drive.google.com/file/d/1Ne1WN_-nYwyZN9ogM7i_CvpCX4zqkPJt/view?usp=sharing)
- [TF-IDF + Logistic Regression](https://drive.google.com/file/d/1qO8GwQ_S-0r4lvfG6mAIV14QOpkk4pK8/view?usp=sharing)
- - [ALBERT](https://drive.google.com/file/d/1X5W_8bfPWU4D_8X2U-ThXL6H4ZfR4tB_/view?usp=sharing)
## Download the Team Dataset

[Download train, validation and test CSV files](https://drive.google.com/drive/folders/1itorPZIX4C5x3NDwVVNvpDlkzQkIeFLt?usp=sharing)

Place the three CSV files in the data/ directory.

- Train: 22,500 reviews
- Validation: 2,500 reviews
- Test: 25,000 reviews
- Total: 50,000 reviews
