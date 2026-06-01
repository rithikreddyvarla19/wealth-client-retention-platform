# Operations Guide

## Daily Workflow

1. Load CRM, AUM, transaction, advisor interaction, marketing, and demographic data.
2. Run PySpark or AWS Glue ETL.
3. Validate source and feature quality.
4. Score all active clients.
5. Refresh the advisor dashboard.
6. Monitor feature drift and model health.

## Alert Conditions

- High-value client with `retention_risk_score >= 0.75`
- Client with high retention risk and `consolidation_opportunity_score >= 0.45`
- Feature drift rate above 20%
- Data quality score below 95%
- Model ROC AUC degradation above agreed tolerance

## Advisor Actions

- Retention call with senior advisor
- Portfolio performance discussion
- Fee and service model review
- Asset consolidation conversation
- Digital engagement support
- Estate, tax, or retirement planning outreach

