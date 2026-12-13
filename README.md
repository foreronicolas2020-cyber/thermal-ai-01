# Thermal AI 01 — Physics-Guided Heat Exchanger Inference

A Chemical Engineering / AI Engineering portfolio project by Nicolás Forero. A trained PyTorch surrogate predicts counter-current exchanger effectiveness from log(1+NTU) and Cr. The energy balance reconstructs heat duty and outlet temperatures. A closed-form epsilon–NTU baseline handles out-of-training-box inputs and provides a reference for every prediction.

[![Thermal AI CI](https://github.com/foreronicolas2020-cyber/thermal-ai-01/actions/workflows/ci.yml/badge.svg)](https://github.com/foreronicolas2020-cyber/thermal-ai-01/actions/workflows/ci.yml)

> All 23 production files are published, including the original PyTorch weights and research notebook. Hosted CI status is shown above.

## Reproducibility and integrity

The original model, scaler and manifest match the SHA-256 digests in `models/checksums.json`. The original notebook and model Git blob identifiers also match the uploaded files. The initial hosted CI run failed because extra trailing newlines changed the JSON artifact hashes during publication. The exact original bytes have been restored without changing weights, preprocessing values, evaluation metrics or test thresholds. The original archive passed all 14 tests locally during the audit; hosted CI must independently confirm the corrected revision.

To verify artifact integrity locally:

```bash
python -c "import hashlib,json,pathlib; p=pathlib.Path('models'); d=json.loads((p/'checksums.json').read_text()); assert all(hashlib.sha256((p/k).read_bytes()).hexdigest()==v for k,v in d.items()); print('Artifact checksums OK')"
```

Full synthetic dataset is distributed separately from this production repository. The notebook contains the simulation and training workflow.

## Quick start (Linux x86-64, Python 3.12)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

On Windows use `.venv\Scripts\activate` and install the matching CPU PyTorch wheel if needed. Open http://localhost:8000 for the dashboard or http://localhost:8000/docs for OpenAPI. The pinned CPU wheel target is Linux x86-64; other platforms may need dependency adjustments.

## Docker

```bash
docker build -t thermal-ai:1.0.0 .
docker run --rm -p 127.0.0.1:8000:8000 thermal-ai:1.0.0
```

## API example

```bash
curl -X POST http://localhost:8000/v1/predict -H 'Content-Type: application/json' -d '{"m_h":2,"m_c":3,"cp_h":4000,"cp_c":4000,"Th_in":400,"Tc_in":300,"U":500,"A":20}'
```

Input units: kg/s, J/(kg K), K, W/(m² K), m². Heat duty is returned in kW. Optional `mode: analytical` requests the exact baseline. `/health` checks liveness, `/ready` checks loaded model, `/v1/model` reports provenance and phase-1 metrics. Invalid payloads return HTTP 422. Logs and response headers expose request IDs and processing time; no raw input payloads are logged by application middleware.

## Architecture

```mermaid
flowchart LR
  A[Browser dashboard] --> B[FastAPI + Pydantic]
  B --> C[Domain check]
  C -->|Inside box| D[PyTorch MLP]
  C -->|Outside box or analytical mode| E[Exact epsilon NTU]
  D --> F[Energy reconstruction and physical checks]
  E --> F
  F --> B
```

The original weights are preserved from phase 1. The fitted scaler has been converted from joblib to plain JSON; inference does not deserialize a pickle scaler. Model weights are loaded with weights_only=True and checked against SHA-256 digests (integrity checks, not signatures). Model training remains in the original notebook; regeneration requires rerunning it and explicitly refreshing the artifacts and checksums.

## Validation and limitations

Phase-1 held-out synthetic test: effectiveness R² 0.999937; hot/cold outlet RMSE 0.197/0.188 K. These are inherited metrics, not measured plant performance. See `reports/` and `models/manifest.json` in the complete project. Phase-2 tests independently exercise API inputs, numerical limit Cr=1, fallback, counter-current temperature crossing, and 500 new seeded simulated cases. Energy and entropy checks are necessary, not sufficient to establish real-world accuracy. The domain guard checks a rectangular training envelope, not statistical uncertainty. The analytical baseline is cheap and exact under the assumptions; this surrogate is a learning demonstration, not a speed or accuracy improvement over the formula. No phase changes, pressure drop, variable properties, fouling or sensor calibration. Do not use for safety-critical control or design certification.

## CI/CD

The project workflow runs pytest, builds Docker, and smoke-tests the container on push/PR. There is no automatic production deployment or registry publication; configure a deployment target, credentials, authentication, TLS, limits and monitoring before external exposure. See the live CI badge and Actions history for hosted test and container results. A successful CI run does not constitute industrial validation.

## Repository layout (complete project)

- `app/`: physics, inference, API, dashboard
- `models/`: versioned model and scaler with checksums
- `notebooks/`: original phase-1 research notebook
- `reports/`: inherited evaluation tables and local test evidence
- `tests/`: automated tests
- `.github/workflows/`: CI workflow

Licensing: see LICENSE if present; no license is granted by this README alone. The application is a portfolio prototype, not a certified industrial tool.


## Engineering Toolkit v1.1.0

### Start from scratch (Linux)
Install Git and Python 3.12, then:
```bash
git clone https://github.com/foreronicolas2020-cyber/thermal-ai-01.git
cd thermal-ai-01
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Windows (PowerShell)
Install Git and Docker Desktop (Linux containers), start Docker Desktop, then:
```powershell
git clone https://github.com/foreronicolas2020-cyber/thermal-ai-01.git
cd thermal-ai-01
docker build -t thermal-ai:1.1.0 .
docker run --rm -p 127.0.0.1:8000:8000 thermal-ai:1.1.0
```
Docker avoids the platform-specific Python wheel issue. Alternatively use WSL2 and the Linux instructions.

Open http://127.0.0.1:8000/toolkit for the new interface. The original dashboard remains at /. Swagger is at /docs.

### Public static demo
The standalone analytical browser demo is available as source at app/toolkit.html. GitHub Pages hosting requires enabling Pages with GitHub Actions as the source in repository settings. The static demo does NOT load the PyTorch model; local FastAPI provides the original ML model. Never treat an analytical-only result as ML inference.

### Reproducible example
Load the industrial example in the toolkit or import examples/industrial_case.csv. Inputs are SI internally; the interactive form converts °C and kg/h. CSV accepts the exact eight-column SI header, 1–500 rows. Reports contain input assumptions and both predictions when available. Print to PDF using the browser. Inverse area uses the exact counter-current epsilon–NTU relationship and rejects unreachable finite-area targets. Profiles and sensitivity are analytical. Economic results are gross savings in the currency of the supplied tariff, not profit or ROI.

New endpoints: POST /v1/engineering (original input plus target_K, hours, utilization, tariff, sensitivity_field) and POST /v1/batch (rows of SI input objects).

### Browser tests
Install the browser test dependencies and Chromium:
```bash
pip install -r requirements-dev.txt playwright
python -m playwright install chromium
python -m pytest -q
```
The browser tests require the local FastAPI server to be running only when explicitly indicated by the test fixture. See CI status for verified results.

Original model weights and scientific reports are unchanged. No new training or real-plant validation is claimed.
