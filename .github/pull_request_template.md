## Pull Request Description

### Summary of Changes
<!-- Provide a brief description of the changes introduced by this PR -->

### PR Type
- [ ] `feat`: New feature or pipeline component
- [ ] `fix`: Bug fix
- [ ] `experiment`: Model or feature engineering experiment (logged to MLflow)
- [ ] `infra`: Infrastructure, Docker, or CI/CD configuration
- [ ] `docs`: Documentation updates
- [ ] `test`: Unit or integration test additions

---

### Ownership & Cross-Review
*Per project policy, every PR requires at least 1 approving review from an assigned teammate in an adjacent domain:*

- **Author (Primary Owner):** 
  - [ ] Member 1: Data & Feature Engineering Lead
  - [ ] Member 2: ML Modeling & Experiment Tracking Lead
  - [ ] Member 3: MLOps Infra, Serving & CI/CD Lead
  - [ ] Member 4: Observability, Drift & CT Lead
- **Required Reviewer (Cross-Review Role):**
  - [ ] Member 1 (reviews Member 2 - Model Training & Preprocessing Integration)
  - [ ] Member 2 (reviews Member 1 - Data/DVC & Retraining Logic)
  - [ ] Member 3 (reviews all PRs impacting repo structure, tests, Docker)
  - [ ] Member 4 (reviews Member 3 - API Instrumentation & Member 2 - Promotion Criteria)

---

### Quality Checklist
- [ ] **Data Leakage Check:** Features use strictly pre-departure information. No actual departure/arrival delay or post-departure metrics used.
- [ ] **Unseen Categories:** Categorical encoders handle unseen categories safely (`handle_unknown='ignore'` or fallback).
- [ ] **Tests:** Unit tests are added or updated (`pytest` passes locally).
- [ ] **Schemas:** Pydantic schemas are validated for batch inference requests and responses.
- [ ] **Conventional Commits:** Commit messages follow conventional commit guidelines (e.g. `feat: ...`, `fix: ...`).
- [ ] **Documentation:** Relevant markdown documentation or docstrings updated.
