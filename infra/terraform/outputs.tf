output "artifact_bucket_name" {
  value = aws_s3_bucket.ml_artifacts.bucket
}

output "glue_database_name" {
  value = aws_glue_catalog_database.wealth_ml.name
}

