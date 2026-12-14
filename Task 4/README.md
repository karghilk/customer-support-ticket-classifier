# Week 3 - Day 5 | Task 4: FastAPI Ticket Classifier

Serve the two selected TF-IDF + Logistic Regression classifiers from Task 3. The service loads `baseline.joblib` once per server process during the FastAPI lifespan, with no training or loading per request. Input is validated with Pydantic; blank, whitespace-only, non-string and overlong tickets return HTTP 422. No Transformer weights or internet connection are needed at inference time.

## Run on Windows (PowerShell)

Extract the package into `D:\pykar\Deep learning\Day 5\Task 4` with `main.py` directly inside that folder. Keep Task 1 and Task 3 next to Task 4. Use the same virtual environment that trained the models, to avoid scikit-learn serialization-version incompatibility.

```powershell
cd "D:\pykar\Deep learning\Day 5\Task 4"
& "..\Task 1\.venv\Scripts\python.exe" -m pip install -r requirements.txt
Test-Path "..\Task 3\models\baseline.joblib"
& "..\Task 1\.venv\Scripts\python.exe" -m pytest -q
& "..\Task 1\.venv\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The `Test-Path` command should return `True`. If you placed Task 3 elsewhere, set `$env:TICKET_MODEL_PATH = 'D:\path\to\models\baseline.joblib'` in the same terminal before running tests or Uvicorn. Missing or structurally invalid artifacts fail startup. Only use locally trained, trusted joblib files (deserialization can execute arbitrary code).

Open http://127.0.0.1:8000/docs for Swagger UI. Stop with Ctrl+C. Use a second PowerShell terminal for requests and demo:

```powershell
cd "D:\pykar\Deep learning\Day 5\Task 4"
curl.exe http://127.0.0.1:8000/health
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@examples/predict.json"
curl.exe -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@examples/empty.json"
curl.exe -X POST http://127.0.0.1:8000/predict-batch -H "Content-Type: application/json" --data-binary "@examples/batch.json"
& "..\Task 1\.venv\Scripts\python.exe" demo.py
```

JSON files avoid Windows shell quote-escaping issues. Equivalent POSIX curl example:

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"text":"I was charged twice"}'
```

## API contract

| Method | Endpoint | Input | Output |
|---|---|---|---|
| GET | /health | None | status, model_loaded, model |
| POST | /predict | {"text":"..."} | category, priority, confidence |
| POST | /predict-batch | {"tickets":[{"text":"..."}]} | count, predictions in request order |

`confidence` is the smaller of the two predicted-class probabilities, rounded to 4 decimals. It is not a calibrated joint probability or a guarantee of correctness. The example assignment response is illustrative: the real classifiers may infer Low rather than High from a short ticket with no urgency cues. Do not force an expected label or score. Ticket limit: 5,000 characters after trimming; batch limit: 1–100 valid tickets. An invalid ticket rejects the whole batch with 422. The service is a local demo, not a public production deployment; production needs auth, request-size limits, rate limits, monitoring and evaluation on real data.

## Verification

`python -m pytest -q` runs 15 tests, including health, real model inference, confidence consistency, invalid input, batch parity, invalid batches, one startup load, and missing model failure. `reports/test_results.txt` and `reports/demo_output.txt` are actual verification from the author's execution environment using the Task 3 preflight baseline bundle, not the model file on your laptop. The model files are deliberately excluded; run again locally with the final Task 3 artifact. The preflight uses the same synthetic training data, not independent real-world validation.

## Pull request workflow

See `PR_AND_DEMO.md`. PR creation, review and merge require your own repository and reviewer approval. This package does not change your GitHub repository.
