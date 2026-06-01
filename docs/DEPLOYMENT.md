# Deployment

## Local

```bash
pip install -e ".[dev]"
python scripts/run_training.py --data-dir data/sample --output-dir outputs
uvicorn api.main:app --host 0.0.0.0 --port 8000
streamlit run advisor_dashboard/app.py
```

## Docker

```bash
docker compose up --build
```

## AWS

1. Upload raw source files to S3.
2. Run the Glue job in `glue/retention_glue_job.py`.
3. Train the model through Airflow or a SageMaker Processing job.
4. Register the model artifact in MLflow.
5. Deploy using `deployment/sagemaker_deploy.py`.
6. Serve advisor requests through FastAPI or directly through a SageMaker endpoint.

## Terraform

```bash
cd infra/terraform
terraform init
terraform plan
terraform apply
```

