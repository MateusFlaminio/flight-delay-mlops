# Week 6 Work Plan (Continuous Training Bonus & Final Models)

**Focus:** Finalizing the best possible model and securing the +10% Bonus by implementing automated Continuous Training (CT).

## Ulisses: Data & Feature Engineering Lead (Final Features & CT Data)

* **Finalize Feature Pipeline:** Wrap up the advanced feature engineering exploration and lock in the final `scikit-learn` pipeline.
* **CT Integration:** Ensure the DVC pipeline can be pulled seamlessly by GitHub Actions so the automated retraining workflow always has the latest evaluation round data.

## José: ML Modeling & Experiment Tracking Lead (Champion Model & CT Logic)

* **Finalize Champion Model:** Select the best performing model from your Week 5 exploration and register it.
* **Automated Promotion Integration:** Integrate the performance gating logic (from Week 5) directly into the automated CT workflow. The script must compare the newly retrained model against the active `@production` model using the newest ground-truth data.

## Mateus: MLOps Infra, Serving & CI/CD Lead (CT Pipeline Automation)

* **Dockerized CT Pipeline:** Co-author `.github/workflows/5_continuous_training.yml`. Ensure the automation spins up the *Docker training container* (built in Week 4), runs the gated promotion script, and only redeploys the API if the gate passes.

## Daniel: Observability, Drift & CT Lead (CT Trigger & Alert Webhooks)

* **Automated Trigger:** Co-author the CT pipeline. Configure Grafana to send a webhook directly to GitHub Actions whenever the drift or subgroup degradation alerts fire, automatically starting Mateus and José's retraining workflow.
* **End-to-End Monitoring:** Verify that when the API redeploys with a new model, Grafana correctly annotates the dashboard to show the model version change.
