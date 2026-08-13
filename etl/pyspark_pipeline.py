from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class SparkETLConfig:
    input_dir: str
    output_dir: str
    as_of_date: str = "2026-06-01"


def create_spark_session(app_name: str = "wealth-client-retention-etl"):
    try:
        from pyspark.sql import SparkSession  # type: ignore
    except Exception as exc:
        raise RuntimeError("PySpark is required for the Spark ETL pipeline.") from exc
    return SparkSession.builder.appName(app_name).getOrCreate()


def run_pyspark_etl(config: SparkETLConfig) -> str:
    spark = create_spark_session()
    source = Path(config.input_dir)
    output = Path(config.output_dir)

    crm = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(str(source / "crm_clients.csv"))
    )
    aum = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(str(source / "aum_accounts.csv"))
    )
    transactions = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(str(source / "transactions.csv"))
    )
    interactions = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(str(source / "advisor_interactions.csv"))
    )
    marketing = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(str(source / "marketing_engagement.csv"))
    )
    demographics = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(str(source / "client_demographics.csv"))
    )

    crm.createOrReplaceTempView("crm")
    aum.createOrReplaceTempView("aum")
    transactions.createOrReplaceTempView("transactions")
    interactions.createOrReplaceTempView("interactions")
    marketing.createOrReplaceTempView("marketing")
    demographics.createOrReplaceTempView("demographics")

    feature_frame = spark.sql(
        """
        with tx as (
          select
            client_id,
            count(*) as transaction_count,
            sum(case when transaction_type = 'withdrawal' then amount else 0 end) as withdrawal_amount,
            sum(case when transaction_type = 'deposit' then amount else 0 end) as deposit_amount
          from transactions
          group by client_id
        ),
        advisor as (
          select
            client_id,
            count(*) as advisor_touch_count,
            avg(cast(sentiment_score as double)) as avg_sentiment_score,
            avg(case when follow_up_completed = true then 1.0 else 0.0 end) as follow_up_rate
          from interactions
          group by client_id
        )
        select
          crm.client_id,
          crm.advisor_id,
          crm.client_segment,
          crm.risk_profile,
          crm.attrition_90d,
          aum.total_aum,
          aum.external_assets_estimate,
          aum.accounts_count,
          aum.aum_90d_change_pct,
          aum.aum_365d_change_pct,
          demographics.age,
          demographics.household_income,
          demographics.region,
          marketing.email_open_rate,
          marketing.portal_login_30d,
          marketing.mobile_app_sessions_30d,
          coalesce(tx.transaction_count, 0) as transaction_count,
          coalesce(tx.withdrawal_amount, 0) as withdrawal_amount,
          coalesce(tx.deposit_amount, 0) as deposit_amount,
          coalesce(advisor.advisor_touch_count, 0) as advisor_touch_count,
          coalesce(advisor.avg_sentiment_score, 0.5) as avg_sentiment_score,
          coalesce(advisor.follow_up_rate, 0.0) as follow_up_rate
        from crm
        left join aum on crm.client_id = aum.client_id
        left join demographics on crm.client_id = demographics.client_id
        left join marketing on crm.client_id = marketing.client_id
        left join tx on crm.client_id = tx.client_id
        left join advisor on crm.client_id = advisor.client_id
        """
    )
    output_path = str(output / "retention_features")
    feature_frame.write.mode("overwrite").parquet(output_path)
    return output_path
