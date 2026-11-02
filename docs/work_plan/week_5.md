# Week 5 Work Plan (Subgroup Monitoring, Drift & Model Upgrades)

**Focus:** Detecting silent failures (drift and subgroup degradation) and starting the push for a high-performing model. 

## Ulisses: Data & Feature Engineering Lead (Drift Stats & Advanced Features)

* **Advanced Feature Engineering:** Begin exploring better features to improve model accuracy (e.g., cyclical time features for hours/months, historical carrier delay rates). **Crucial:** Ensure these new features do not use leaked post-departure data.
* **Feature Drift Calculation:** Write the statistical scripts (e.g., PSI, KS-test, or Jensen-Shannon divergence) to detect if the distribution of incoming API data is drifting away from the 2022-2023 training data.

## José: ML Modeling & Experiment Tracking Lead (Subgroups & Model Exploration)

* **Model Exploration:** Start hyperparameter tuning and exploring stronger models (like LightGBM, XGBoost, or CatBoost) to beat the baseline. Log all experiments to MLflow.
* **Subgroup Logic:** Implement the evaluation scripts to compute Macro-F1 and recall explicitly sliced by `Operating Airline` and `Origin Airport` to detect localized performance degradation.

## Mateus: MLOps Infra, Serving & CI/CD Lead (Metrics Exporter)

* **Custom Exporters:** Build the bridging code that takes Ulisses's drift statistics and José's subgroup metrics and exposes them to Prometheus.
* **Runner Maintenance:** Ensure the GitHub Actions runners on VM2 are handling the increased load from the model exploration and new PRs.

## Daniel: Observability, Drift & CT Lead (Dashboards & Alerts)

* **Grafana Dashboards:** Build the visualizations in Grafana for global model performance, subgroup degradation, and input feature drift.
* **Alerting Rules:** Configure Prometheus/Grafana alerts to fire when drift exceeds a certain threshold or a specific airline's prediction accuracy plummets.
