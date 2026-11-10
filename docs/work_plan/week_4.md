# Week 4 Work Plan (Observability & Delayed Labels)

**Focus:** Transitioning into Phase 2. The baseline is running, and the evaluation server is sending sequential rounds. Now, the team must build the infrastructure to monitor it and handle ground-truth labels that arrive late.

## Ulisses: Data & Feature Engineering Lead (DVC Ingestion)

* **Delayed-Label Ingestion:** Build the pipeline to handle new sequential ground-truth data when it is released by the professors.
* **DVC Versioning:** Automate the DVC tracking so that every time a new round of labels arrives, it is properly versioned and pushed to VM1 storage.

## José: ML Modeling & Experiment Tracking Lead (Historical Metrics)

* **Evaluation Scripts:** Write the logic to join the newly released ground-truth labels with the predictions your API previously made.
* **Metric Calculation:** Compute the historical performance (Macro-F1, accuracy) of the deployed model for the completed rounds.

## Mateus: MLOps Infra, Serving & CI/CD Lead (Request Logging)

* **Dockerized Training Pipeline:** Create `training/Dockerfile`. Update `.github/workflows/2_continuous_delivery.yml` to build this image, pull it on VM1, and execute `src.models.train` inside the container instead of running it natively via `uv run` on the runner OS.
* **API Instrumentation:** Update the FastAPI service in `app.py` to securely log every single incoming request batch (input features, timestamps, and the model's predicted classes).
* **Persistent Storage:** Ensure these logs are saved to a persistent volume on VM2 so José and Ulisses can retrieve them when the delayed labels arrive.

## Daniel: Observability, Drift & CT Lead (Prometheus & Grafana)

* **Observability Stack:** Deploy Prometheus and Grafana via `docker-compose.yml` on VM2.
* **Metrics Endpoint:** Expose a `/metrics` endpoint in FastAPI so Prometheus can start scraping basic system health and request rates.
* **Cross-Review:** Review Mateus's request logging PR to ensure the data format perfectly matches what you will need for drift detection next week.
