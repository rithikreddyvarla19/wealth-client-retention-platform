from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd


class FinancialDataSource(Protocol):
    def load_all(self) -> dict[str, pd.DataFrame]: ...


@dataclass(slots=True)
class LocalFinancialDataSource:
    data_dir: str | Path

    def load_all(self) -> dict[str, pd.DataFrame]:
        base = Path(self.data_dir)
        return {
            "crm": pd.read_csv(base / "crm_clients.csv"),
            "aum": pd.read_csv(base / "aum_accounts.csv"),
            "transactions": pd.read_csv(base / "transactions.csv"),
            "advisor_interactions": pd.read_csv(base / "advisor_interactions.csv"),
            "marketing_engagement": pd.read_csv(base / "marketing_engagement.csv"),
            "demographics": pd.read_csv(base / "client_demographics.csv"),
        }


@dataclass(slots=True)
class SnowflakeDataSource:
    account: str
    user: str
    password: str
    warehouse: str
    database: str
    schema: str

    def load_table(self, table_name: str) -> pd.DataFrame:
        try:
            import snowflake.connector  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "snowflake-connector-python is required for Snowflake ingestion."
            ) from exc

        connection = snowflake.connector.connect(
            account=self.account,
            user=self.user,
            password=self.password,
            warehouse=self.warehouse,
            database=self.database,
            schema=self.schema,
        )
        try:
            query = f"select * from {self.database}.{self.schema}.{table_name}"
            return pd.read_sql(query, connection)
        finally:
            connection.close()

    def load_all(self) -> dict[str, pd.DataFrame]:
        return {
            "crm": self.load_table("CRM_CLIENTS"),
            "aum": self.load_table("AUM_ACCOUNTS"),
            "transactions": self.load_table("TRANSACTIONS"),
            "advisor_interactions": self.load_table("ADVISOR_INTERACTIONS"),
            "marketing_engagement": self.load_table("MARKETING_ENGAGEMENT"),
            "demographics": self.load_table("CLIENT_DEMOGRAPHICS"),
        }
