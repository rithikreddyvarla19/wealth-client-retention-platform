from __future__ import annotations

import sys

from awsglue.context import GlueContext  # type: ignore
from awsglue.job import Job  # type: ignore
from awsglue.utils import getResolvedOptions  # type: ignore
from pyspark.context import SparkContext  # type: ignore

args = getResolvedOptions(
    sys.argv,
    ["JOB_NAME", "SOURCE_S3_PATH", "TARGET_S3_PATH"],
)

sc = SparkContext()
glue_context = GlueContext(sc)
spark = glue_context.spark_session
job = Job(glue_context)
job.init(args["JOB_NAME"], args)

source = args["SOURCE_S3_PATH"].rstrip("/")
target = args["TARGET_S3_PATH"].rstrip("/")

crm = spark.read.option("header", True).option("inferSchema", True).csv(f"{source}/crm_clients.csv")
aum = spark.read.option("header", True).option("inferSchema", True).csv(f"{source}/aum_accounts.csv")
marketing = spark.read.option("header", True).option("inferSchema", True).csv(f"{source}/marketing_engagement.csv")

feature_frame = (
    crm.join(aum, on="client_id", how="left")
    .join(marketing, on="client_id", how="left")
    .withColumnRenamed("attrition_90d", "label_attrition_90d")
)

feature_frame.write.mode("overwrite").parquet(f"{target}/retention_features")
job.commit()

