# Wealth Client Retention Platform

Reference implementation for client-retention risk scoring and asset-consolidation analysis.

## Constraints and trade-offs

- Sample data is synthetic and does not establish performance on real client populations.
- Pandas paths make local development simple but load full datasets into memory; PySpark is reserved for distributed runs.
- Scores and explanations support advisor review and must not trigger customer actions automatically.

## Business Goal

Wealth management teams need early warning signals for clients likely to attrit, reduce assets under management, or move assets outside the firm. This platform combines CRM, AUM, transaction, advisor interaction, marketing, and demographic data to generate retention risk scores, churn drivers, and recommended advisor actions.

## Capabilities

- Multi-source financial data ingestion for CRM, AUM, transactions, advisor interactions, marketing engagement, and demographics
- PySpark ETL pipeline with AWS Glue-compatible job entrypoint
- Data quality validation for required columns, missingness, duplicates, ranges, and referential integrity
- Advanced retention features:
  - RFM-style transaction metrics
  - Behavioral and AUM trend indicators
  - Advisor engagement scores
  - Portfolio diversification metrics
  - Digital engagement signals
  - Asset consolidation opportunity scoring
- Model training:
  - Logistic Regression
  - Random Forest
  - XGBoost
  - LightGBM
- Hyperparameter optimization
- MLflow experiment tracking
- SHAP explainability adapter
- SageMaker deployment helper
- Real-time FastAPI scoring service
- Streamlit advisor dashboard
- Drift detection and monitoring
- Terraform deployment skeleton for AWS infrastructure
- CI/CD pipeline and unit tests

## Repository Layout

```text
wealth-client-retention-platform/
  advisor_dashboard/   Streamlit advisor experience
  airflow/             Scheduled DAG for production orchestration
  api/                 FastAPI real-time scoring API
  config/              Runtime configuration
  data/sample/         Synthetic financial datasets
  data_quality/        Data validation checks
  deployment/          SageMaker deployment utilities
  docs/                Architecture and operations documentation
  etl/                 PySpark and source ingestion logic
  explainability/      SHAP and fallback explainability utilities
  features/            Retention feature engineering
  glue/                AWS Glue job entrypoint
  infra/terraform/     AWS infrastructure-as-code
  monitoring/          Drift and model health monitoring
  scripts/             Local training and scoring workflows
  sql/                 Snowflake schema and feature view SQL
  tests/               Unit tests
  training/            Model training, evaluation, and tuning
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

Build features and train a model:

```bash
python scripts/run_training.py --data-dir data/sample --output-dir outputs
```

Run the API:

```bash
uvicorn api.main:app --reload --port 8000
```

Run the advisor dashboard:

```bash
streamlit run advisor_dashboard/app.py
```

Run with Docker:

```bash
docker compose up --build
```

## Model Outputs

The scoring layer returns:

- `retention_risk_score`: probability of attrition or major asset outflow
- `risk_tier`: low, medium, high, or critical
- `consolidation_opportunity_score`: likelihood that outside assets can be consolidated
- `top_drivers`: key factors contributing to the risk score
- `recommended_actions`: suggested advisor interventions

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for diagrams and component design.

## Production Notes

The repository uses optional integrations for PySpark, Snowflake, MLflow, SHAP, XGBoost, LightGBM, AWS Glue, and SageMaker. Core unit tests run on local Python with Pandas and Scikit-Learn, while production deployments can enable the full stack through the provided configuration and infrastructure templates.

