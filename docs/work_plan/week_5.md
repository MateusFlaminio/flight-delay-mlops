# Week 5 Work Plan (Subgroup Monitoring, Drift & Model Upgrades)

**Focus:** Detecting silent failures (drift and subgroup degradation) and starting the push for a high-performing model. 

## Ulisses: Data & Feature Engineering Lead (Drift Stats & Advanced Features)

* **Temporal Feature Engineering:** Instead of just looking at flights independently, build features based on the relationship between them. (e.g., "Number of delayed flights at ORIGIN in the last 2 hours," "Average delay of OP_UNIQUE_CARRIER in the previous rolling window").
* **Advanced Feature Engineering:** Begin exploring better features to improve model accuracy (e.g., cyclical time features for hours/months, historical carrier delay rates). **Crucial:** Ensure these new features do not use leaked post-departure data.

## José: ML Modeling & Experiment Tracking Lead (Subgroups & Model Exploration)

* **Performance Gating Logic:** Write the script to evaluate model performance before promotion. The model should no longer automatically go to production on merge. It must beat a baseline threshold (or the current production model's score) on the validation set to earn the `@production` alias.
* **Model Exploration:** Start hyperparameter tuning and exploring stronger models (like LightGBM, XGBoost, or CatBoost) to beat the baseline. Log all experiments to MLflow.
* **Subgroup Logic:** Implement the evaluation scripts to compute Macro-F1 and recall explicitly sliced by `Operating Airline` and `Origin Airport` to detect localized performance degradation.

## Mateus: MLOps Infra, Serving & CI/CD Lead (Metrics Exporter)

* **Custom Exporters:** Build the bridging code that takes Daniel's drift statistics and José's subgroup metrics and exposes them to Prometheus.
* **Runner Maintenance:** Ensure the GitHub Actions runners on VM2 are handling the increased load from the model exploration and new PRs.

## Daniel: Observability, Drift & CT Lead (Dashboards & Alerts)

* **Grafana Dashboards:** Build the visualizations in Grafana for global model performance, subgroup degradation, and input feature drift.
* **Feature Drift Calculation:** Write the statistical scripts (e.g., PSI, KS-test, or Jensen-Shannon divergence) to detect if the distribution of incoming API data is drifting away from the 2022-2023 training data.
* **Alerting Rules:** Configure Prometheus/Grafana alerts to fire when drift exceeds a certain threshold or a specific airline's prediction accuracy plummets.
