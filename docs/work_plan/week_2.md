# Week 2 Work Plan

## Ulisses: Data & Feature Engineering Lead (Pipeline & DVC Setup)
- **Reproducible Preprocessing:** Build the reproducible data preprocessing pipeline in `src/data/preprocess.py`.
- **Unseen Categories:** Ensure the pipeline safely handles previously unseen categorical values (e.g., new airports or airlines) by implementing fallback encoding or `handle_unknown='ignore'`.
- **DVC Configuration:** Configure the DVC remote storage on VM1 to securely manage dataset versioning and remote pulls.

## José: ML Modeling & Experiment Tracking Lead (Baseline & MLflow)
- **MLflow Deployment:** Deploy and configure the MLflow server and its backend database on VM1.
- **Baseline Model:** Train the initial baseline machine learning model using the pre-departure features.
- **Experiment Tracking:** Log the baseline model's parameters, metrics, and artifacts to the MLflow tracking server on VM1.
- **Model Registry:** Register the baseline model and transition its tag to the `Production` stage within the MLflow Model Registry.

## Mateus: MLOps Infra, Serving & CI/CD Lead (Infrastructure & API Serving)
- **VM Provisioning & Runners:** Provision the infrastructure for VM1 (MLflow/DVC) and VM2. Install and configure Docker and self-hosted GitHub Actions runners on VM2 to bypass university network restrictions.
- **FastAPI Implementation:** Implement the FastAPI `/classify` service in `serving/app.py` to handle batch inference requests.
- **Model Retrieval:** Write the logic inside the FastAPI service to dynamically pull the model currently tagged as `Production` directly from the MLflow server.

## Daniel: Observability, Drift & CT Lead (Testing & Observability Prep)
- **Unit Testing:** Write and expand the `pytest` unit test suite to validate the new preprocessing and pipeline components.
- **Cross-Review:** Serve as the mandatory cross-reviewer for Mateus's infrastructure and API Pull Requests. Ensure his FastAPI implementation correctly integrates the strict Pydantic schemas you built in Week 1.
- **Observability Mapping:** Begin drafting the `docker-compose.yml` configurations for Prometheus and Grafana on VM2, preparing for the primary observability deployment tasks in Phase 2.
