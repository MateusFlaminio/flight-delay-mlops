# Week 3 Work Plan (Checkpoint Week)

**Deadline Alert:** The Checkpoint presentation is on **November 10**. The primary goal this week is to finalize the baseline end-to-end pipeline, containerize the inference service, automate deployments, and successfully register the endpoint.

## Ulisses: Data & Feature Engineering Lead (Data/Pipeline Validation)

* **Pipeline Finalization:** Lock in the baseline data preprocessing and feature engineering pipeline. Double-check that absolutely no post-departure data (e.g., `ARR_DELAY`, `DEP_TIME`) leaks into the training set.
* **API Compatibility:** Work with Mateus and Daniel to ensure the `scikit-learn` pipeline correctly accepts the validated JSON input fields passed from the FastAPI service.
* **Checkpoint Prep:** Verify your personal Git commits and PRs reflect your work. Be prepared to present the data cleaning, feature engineering, and DVC strategy during the Nov 10 presentation.

## José: ML Modeling & Experiment Tracking Lead (MLflow & Model Validation)

* **End-to-End Validation:** Confirm the baseline model reliably predicts the three target classes (`on_time`, `moderate_delay`, `severe_delay`) and successfully loads into the FastAPI service from MLflow.
* **Registry Verification:** Ensure the MLflow server on VM1 correctly registers the production model and that experiment parameters/metrics are cleanly logged.
* **Checkpoint Prep:** Verify your personal Git commits and PRs. Be prepared to present the cross-validation strategy, model architecture, and MLflow tracking setup during the Nov 10 presentation.

## Mateus: MLOps Infra, Serving & CI/CD Lead (Docker & CI/CD Automation)

* **Containerization:** Write the `Dockerfile` to successfully package the FastAPI inference service. 
* **CI/CD Workflows:** Finalize the GitHub Actions workflows (`.github/workflows/ci.yml` and `cd.yml`). Ensure tests run automatically on PRs and merges to `main` trigger a deployment to VM2 via the self-hosted runners.
* **Endpoint Registration:** Successfully register the live VM2 `/classify` endpoint with the course evaluation server.
* **Checkpoint Prep:** Verify your personal Git commits and PRs. Be prepared to present the CI/CD architecture and VM deployment flow during the Nov 10 presentation.

## Daniel: Observability, Drift & CT Lead (Testing & Monitoring Prep)

* **Automated Testing:** Finalize the complete `pytest` suite for the CI pipeline. Ensure it covers valid payloads, malformed inputs (422 errors), and strictly validates the output array categories.
* **Endpoint Verification:** Assist Mateus in testing the deployed `/classify` endpoint on VM2 to ensure it handles the expected input and output formats exactly as required by the course guidelines.
* **Checkpoint Prep:** Verify your personal Git commits and PRs. Be prepared to explain the Pydantic schemas, testing strategy, and the planned Prometheus/Grafana architecture for Phase 2 during the Nov 10 presentation.

---
**Team Goal:** On November 10, all 4 members must participate in the class presentation, answer questions, and demonstrate their individual contributions.
