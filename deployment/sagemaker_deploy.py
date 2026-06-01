from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class SageMakerDeploymentConfig:
    model_data: str
    role_arn: str
    endpoint_name: str
    image_uri: str
    instance_type: str = "ml.m5.large"
    initial_instance_count: int = 1
    region: str = "us-east-1"


def deploy_model_to_sagemaker(config: SageMakerDeploymentConfig) -> str:
    try:
        import boto3  # type: ignore
    except Exception as exc:
        raise RuntimeError("boto3 is required for SageMaker deployment.") from exc

    client = boto3.client("sagemaker", region_name=config.region)
    model_name = f"{config.endpoint_name}-model"
    endpoint_config_name = f"{config.endpoint_name}-config"

    client.create_model(
        ModelName=model_name,
        ExecutionRoleArn=config.role_arn,
        PrimaryContainer={"Image": config.image_uri, "ModelDataUrl": config.model_data},
    )
    client.create_endpoint_config(
        EndpointConfigName=endpoint_config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "InitialInstanceCount": config.initial_instance_count,
                "InstanceType": config.instance_type,
            }
        ],
    )
    client.create_endpoint(
        EndpointName=config.endpoint_name,
        EndpointConfigName=endpoint_config_name,
    )
    return config.endpoint_name

