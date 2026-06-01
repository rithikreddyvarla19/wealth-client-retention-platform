resource "aws_s3_bucket" "ml_artifacts" {
  bucket_prefix = "${var.project_name}-artifacts-"
}

resource "aws_s3_bucket_versioning" "ml_artifacts" {
  bucket = aws_s3_bucket.ml_artifacts.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "ml_artifacts" {
  bucket = aws_s3_bucket.ml_artifacts.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_glue_catalog_database" "wealth_ml" {
  name = replace(var.project_name, "-", "_")
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/wealth-client-retention-platform/api"
  retention_in_days = 30
}

