variable "aws_region" {
  description = "AWS region for the wealth retention platform."
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Project name used for AWS resource naming."
  type        = string
  default     = "wealth-client-retention-platform"
}

variable "sagemaker_execution_role_arn" {
  description = "Existing SageMaker execution role ARN."
  type        = string
  default     = ""
}

