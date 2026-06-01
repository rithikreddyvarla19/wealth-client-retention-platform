# Architecture

## Platform Overview

```mermaid
flowchart LR
  CRM["CRM data"] --> ING["Ingestion layer"]
  AUM["AUM data"] --> ING
  TX["Transactions"] --> ING
  ADV["Advisor interactions"] --> ING
  MKT["Marketing engagement"] --> ING
  DEMO["Client demographics"] --> ING
  ING --> ETL["PySpark / AWS Glue ETL"]
  ETL --> DQ["Data quality validation"]
  DQ --> FEAT["Retention feature store"]
  FEAT --> TRAIN["Model training and tuning"]
  TRAIN --> REG["MLflow model registry"]
  REG --> SM["SageMaker endpoint"]
  SM --> API["FastAPI scoring service"]
  API --> DASH["Streamlit advisor dashboard"]
  FEAT --> MON["Drift and model monitoring"]
  MON --> DASH
```

## ML Lifecycle

```mermaid
sequenceDiagram
  participant Airflow
  participant Glue
  participant Snowflake
  participant Trainer
  participant MLflow
  participant SageMaker
  participant Advisor

  Airflow->>Glue: Run ETL job
  Glue->>Snowflake: Publish curated features
  Airflow->>Trainer: Train candidate models
  Trainer->>MLflow: Log metrics and model artifact
  Airflow->>SageMaker: Deploy approved model
  Advisor->>SageMaker: Request real-time risk score
```

## Components

- `etl`: source adapters and PySpark transformations
- `data_quality`: validation rules for enterprise data contracts
- `features`: retention feature engineering and scoring records
- `training`: model candidates, evaluation, and hyperparameter search
- `explainability`: SHAP integration and fallback driver calculations
- `monitoring`: PSI-based feature drift checks
- `api`: real-time advisor scoring service
- `advisor_dashboard`: advisor-facing portfolio risk dashboard
- `infra/terraform`: AWS infrastructure baseline

