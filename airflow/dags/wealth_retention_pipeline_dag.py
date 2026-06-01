from __future__ import annotations

from datetime import datetime

from airflow.operators.bash import BashOperator

from airflow import DAG

with DAG(
    dag_id="wealth_retention_ml_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["wealth", "ml", "retention"],
) as dag:
    validate_sources = BashOperator(
        task_id="validate_sources",
        bash_command="python scripts/run_scoring.py --data-dir data/sample --output outputs/precheck_scores.json",
    )

    train_model = BashOperator(
        task_id="train_model",
        bash_command="python scripts/run_training.py --data-dir data/sample --output-dir outputs --skip-optional-boosters",
    )

    score_clients = BashOperator(
        task_id="score_clients",
        bash_command="python scripts/run_scoring.py --data-dir data/sample --output outputs/client_scores.json",
    )

    validate_sources >> train_model >> score_clients

