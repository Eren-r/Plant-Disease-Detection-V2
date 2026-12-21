# Plant Disease Detection System — V3

A multi-crop, AI-assisted plant disease screening application built with EfficientNet-B0, FastAPI, Streamlit, Grad-CAM explainability, confidence calibration, and Docker Compose.

V3 extends the original Potato/Tomato V2 system with separate crop-specific model pathways for Grapes, Mango, Papaya, and Pomegranate fruit.

> **Research-use notice:** This application is a screening and research prototype, not an agricultural diagnosis system. The V3 expansion models are provisional and have not completed independent field validation. Dataset labels are not expert-confirmed diagnoses. Always seek confirmation from a qualified agricultural expert before taking treatment or crop-management decisions.

## Supported crops

| Crop | Model pathway | Supported organ | Status |
|---|---|---|---|
| Potato | V2 EfficientNet-B0 | Leaf | Established project baseline |
| Tomato | V2 EfficientNet-B0 | Leaf | Established project baseline |
| Grapes | Separate V3 EfficientNet-B0 | Leaf | Provisional / experimental |
| Mango | V3 expansion EfficientNet-B0 | Leaf | Provisional / experimental |
| Papaya | V3 expansion EfficientNet-B0 | Leaf | Provisional / experimental |
| Pomegranate | V3 expansion EfficientNet-B0 | Fruit only | Provisional / experimental |

The API reports currently activated crops through `GET /supported-crops`. Activation indicates that a model pathway is available in the application; it does not indicate external validation or agronomic approval.

**Organ restriction:** The Pomegranate model is configured for fruit images only. Do not use it to screen pomegranate leaves.

## Features

- Six-crop application architecture with crop-specific model routing.
- EfficientNet-B0 image classification.
- FastAPI backend with prediction and explanation endpoints.
- Streamlit user interface with dynamic crop and organ selection.
- Grad-CAM visual explanations for supported model pathways.
- Confidence calibration and reliability evaluation artifacts.
- Image upload validation and model metadata.
- Docker Compose deployment for the API and dashboard.
- Automated regression tests and GitHub Actions CI.
- Dataset preparation, training, evaluation, and reproducibility utilities.

## Architecture

```text
                         User
                           |
                           v
                  Streamlit Dashboard
                       Port 8501
                           |
                           v
                      FastAPI
                       Port 8000
                           |
                    Crop selection
                           |
          +----------------+----------------+
          |                |                |
          v                v                v
     Potato/Tomato       Grapes       V3 Expansion
          V2               V3        Mango / Papaya /
                                         Pomegranate
          |                |                |
          +----------------+----------------+
                           |
                           v
                  Prediction response
                           |
                +----------+----------+
                |                     |
                v                     v
          Model metadata        Grad-CAM explanation
          and screening result   where supported
```

## Technology stack

- **Language:** Python
- **Deep learning:** PyTorch, Torchvision, EfficientNet-B0
- **Backend:** FastAPI
- **Frontend:** Streamlit
- **Image processing:** Pillow and supporting image utilities
- **Explainability:** Grad-CAM
- **Deployment:** Docker and Docker Compose
- **Testing:** Pytest and FastAPI TestClient

## Run with Docker Compose

### Prerequisites

- Windows, Linux, or macOS
- Docker Desktop or Docker Engine with the Docker Compose plugin
- The project model checkpoints and required local model/data assets

The model checkpoints and datasets may be maintained locally rather than committed to GitHub. Ensure the required files and directories are present before starting the services.

### Start the application

From the repository root:

```powershell
docker compose config --quiet
docker compose up -d --build
docker compose ps
```

Wait until both services report healthy.

### Open the application

| Service | URL |
|---|---|
| Streamlit dashboard | http://localhost:8501 |
| FastAPI documentation | http://localhost:8000/docs |
| API health | http://localhost:8000/health |

To inspect service logs:

```powershell
docker compose logs --tail 100 api
docker compose logs --tail 100 streamlit
```

To stop the services:

```powershell
docker compose down
```

Stopping the containers does not require deleting local datasets or model checkpoints.

## API endpoints

The API provides the following principal routes:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API and model-service health |
| GET | `/supported-crops` | List available crop pathways and metadata |
| POST | `/predict-crop` | Run crop-specific screening |
| POST | `/explain-crop` | Generate a Grad-CAM explanation |
| POST | `/predict` | Original V2 prediction route |
| POST | `/explain` | Original V2 explanation route |

### Crop-specific prediction

`POST /predict-crop` accepts multipart form data:

- `file`: the image file
- `crop`: the selected crop name returned by `/supported-crops`

Use the interactive API documentation at `http://localhost:8000/docs` to inspect schemas and try requests.

### Grad-CAM explanation

`POST /explain-crop` accepts the same `file` and `crop` fields and returns an image response when explanation generation succeeds.

Grad-CAM highlights image regions that influence the model output. These visualizations are not proof that a highlighted region contains a disease.

## Model evaluation and reliability

Each crop model has its own dataset, class definitions, training/evaluation workflow, and reliability limitations. Do not treat metrics from one crop as evidence of performance on another crop.

Evaluation artifacts are maintained under `reports/` and model-specific manifests. Consult the corresponding evaluation outputs before interpreting any reported score.

Important distinctions:

- A successful API response confirms that the request was processed; it does not confirm that the prediction is correct.
- A validation or test score is specific to its dataset and split.
- Calibration can improve the reliability of model scores but does not establish field accuracy.
- Unknown-image or out-of-distribution screening can miss unsupported inputs.
- Dataset labels may contain errors or ambiguity.
- Independent field testing and expert review remain necessary.

The Grapes, Mango, Papaya, and Pomegranate pathways are experimental. Their results should not be presented as independently validated agricultural diagnoses.

## Testing

Run the project's regression suite from the repository root using the project's configured Python environment:

```powershell
python -m pytest -q
```

The local multi-crop API smoke-test utility, where present, also depends on the corresponding local datasets and model assets. A successful smoke test establishes request and response compatibility for the tested samples, not full model accuracy.

## Repository organization

The project contains application code, crop-specific model services, training and evaluation utilities, configuration, tests, model assets, and reports.

Key areas include:

- `app/` — FastAPI application and Streamlit interface.
- `v3/` — V3 crop-specific model pathways and shared expansion specifications.
- `training/` — training and dataset workflow utilities.
- `models/` — local model checkpoints and activation metadata.
- `data/` — local datasets and manifests.
- `reports/` — evaluation outputs and reliability artifacts.
- `tests/` — automated regression tests.
- `docker-compose.yml` — container deployment configuration.

The exact contents depend on which datasets, checkpoints, and generated reports are present in the local working copy.

## Responsible use and limitations

This project is intended for educational, research, and prototype screening purposes.

- Do not use the model as the sole basis for pesticide, fungicide, or other treatment decisions.
- Do not assume the selected crop or organ has been independently verified from the uploaded image.
- Do not use the Pomegranate fruit model on leaves.
- Do not interpret model confidence as a calibrated probability of disease unless the relevant calibration evidence supports that interpretation.
- Obtain expert confirmation and conduct field validation before any operational agricultural deployment.

## Project status

V3 integrates six crop pathways into a common application and Docker deployment. The Potato/Tomato V2 baseline is retained, while the additional crop-specific pathways remain provisional and subject to further validation.

Contributions that improve dataset provenance, independent evaluation, calibration, out-of-distribution detection, agronomic review, and deployment reliability are welcome.