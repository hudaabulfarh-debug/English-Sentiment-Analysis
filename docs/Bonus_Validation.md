# Observed bonus validation

Evidence: user-provided screenshots of actual local deployment and executed model/quantization notebook outputs, December 22, 2026.

| Test | Observed result |
|---|---|
| Frontend startup | RoBERTa loaded, later 3 models loaded |
| Positive review with RoBERTa | Positive, displayed 100.0% confidence; 230.5 ms |
| Negative review with RoBERTa | Negative, displayed 100.0% confidence; 149.0 ms |
| Swagger POST /predict, positive review | HTTP 200; Positive; probability approximately 0.999789; 51.05 ms |
| Swagger empty text | HTTP 422; string_too_short |
| Model switching to baseline | Positive, 90.8% displayed confidence; 38.7 ms |
| ALBERT positive review | Positive, 99.9% displayed confidence; 153.3 ms |
| ALBERT negative review | Negative, 99.9% displayed confidence; 59.8 ms |
| INT8 conversion | 74/74 Linear layers, 51.44% state size reduction |
| Paired evaluation | FP32 96.0% and INT8 93.8% accuracy on the same 500 reviews |

The displayed 100.0% is a rounded model confidence, not accuracy or a guarantee. UI timing examples are individual requests, not controlled comparative benchmarks. Model selection is demonstrated for three installed models (RoBERTa, ALBERT and baseline); other compared models are supported by code but were not installed/tested in the observed demonstration.

Quantization uses the same Drive RoBERTa run as deployment, and paired FP32/INT8 CPU timings. See quantization_comparison.csv. The latest quantization notebook shows the executed export cell, saving results and INT8 state_dict to Sentiment_Project/Quantization/20261222T021601191805Z. Observed prediction agreement: 96.20%; FP32 confusion matrix [[237, 13], [7, 243]], INT8 [[226, 24], [7, 243]]. Do not claim an awarded bonus score; grading is the instructor's decision.

Suggested presentation demo: show model selection, type a positive then negative review with live mode, inspect Swagger /predict, send empty text, discuss INT8 accuracy/size/speed trade-off.
