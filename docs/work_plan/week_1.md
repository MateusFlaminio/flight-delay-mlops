# Week 1 Work Pan

## Ulisses: Data & Feature Engineering Lead (BTS Data Setup)

- **Data Acquisition**: Download the required 2022 and 2023 domestic flight records from the BTS database to your local machines.   
- **Initial Filtering**: Draft the first iteration of src/data/preprocess.py to systematically drop all cancelled flights, diverted flights, and records missing a valid arrival delay.
- **Leakage Prevention**: Audit the dataset columns and create a hardcoded whitelist of features that are strictly known before the scheduled departure. Any post-departure data (e.g., actual departure time, taxi-out time) must be aggressively stripped from the dataset to prevent evaluation invalidation.

## José: ML Modeling & Experiment Tracking Lead (EDA & Validation Splits)

- **Exploratory Data Analysis (EDA)**: Create the initial Jupyter notebook (notebooks/01_eda_and_features.ipynb) to analyze the distributions, missing values, and categorical cardinality of the pre-departure features isolated by Member 1.
- **Temporal Splitting Strategy**: Design the cross-validation setup. Because the evaluation will simulate future sequential time periods, the training and validation sets must strictly respect chronological order rather than relying on randomized shuffling.
- **Pipeline Coordination**: Work with Member 1 to ensure the data cleaning steps are structured so they can eventually be cleanly wrapped into a scikit-learn pipeline.

## Mateus: MLOps Infra, Serving & CI/CD Lead (VMs & Git Administration)

- **Infrastructure Provisioning**: Submit a request to the DEI Helpdesk (my.dei.uc.pt) on Day 1 for VM1 and VM2 to account for any provisioning delays by the university administrators.
- **Repository Initialization**: Create the flight-delay-mlops GitHub repository for team Pastel de Data and configure the main and develop branches.
- **Team Guardrails**: Set up GitHub branch protection rules requiring at least one teammate's approving review for pull requests, and configure the initial .github/workflows/ci.yml file to run a basic pytest suite and a Python linter.

## Daniel: Observability, Drift & CT Lead (API Schema Definition)

- **Pydantic Schema Creation**: Draft serving/schemas.py to define the strict JSON structure required for the FastAPI /classify endpoint.   
- **Input Validation**: Build the request model to exactly match the raw BTS feature names, ensuring the API can gracefully catch and reject malformed requests without crashing the underlying machine learning pipeline.
- **Output Validation**: Define the response schema to guarantee the API returns an exact classifications array containing only the strings on_time, moderate_delay, or severe_delay, while strictly preserving the input array's order.
