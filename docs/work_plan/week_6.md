# Week 6 Work Plan (Continuous Training Bonus & Final Models)

**Focus:** Finalizing the best possible model and securing the +10% Bonus by implementing automated Continuous Training (CT).

## Ulisses: Data & Feature Engineering Lead (Final Features & CT Data)

* **Finalize Feature Pipeline:** Wrap up the advanced feature engineering exploration and lock in the final `scikit-learn` pipeline.
* **CT Integration:** Ensure the DVC pipeline can be pulled seamlessly by GitHub Actions so the automated retraining workflow always has the latest evaluation round data.

## José: ML Modeling & Experiment Tracking Lead (Champion Model & CT Logic)

* **Finalize Champion Model:** Select the best performing model from your Week 5 exploration and register it.
* **Automated Promotion:** Write the evaluation script for the CT pipeline: if the newly retrained model performs better on the recent drift data than the current `Production` model, automatically tag the new one as `Production`.

## Mateus: MLOps Infra, Serving & CI/CD Lead (CT Pipeline Automation)

* **CT GitHub Action:** Co-author `.github/workflows/5_continuous_training.yml` with Daniel. Build the automation that spins up a training container, runs José's script, and redeploys the FastAPI service if a new model is promoted.

## Daniel: Observability, Drift & CT Lead (CT Trigger & Alert Webhooks)

* **Automated Trigger:** Co-author the CT pipeline. Configure Grafana to send a webhook directly to GitHub Actions whenever the drift or subgroup degradation alerts fire, automatically starting Mateus and José's retraining workflow.
* **End-to-End Monitoring:** Verify that when the API redeploys with a new model, Grafana correctly annotates the dashboard to show the model version change.
