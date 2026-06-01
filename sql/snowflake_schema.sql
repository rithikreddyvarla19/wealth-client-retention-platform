create schema if not exists WEALTH_ANALYTICS.RETENTION;

create or replace table WEALTH_ANALYTICS.RETENTION.CRM_CLIENTS (
  client_id string,
  advisor_id string,
  client_segment string,
  client_since date,
  risk_profile string,
  last_review_date date,
  attrition_90d number
);

create or replace table WEALTH_ANALYTICS.RETENTION.AUM_ACCOUNTS (
  client_id string,
  total_aum number(18,2),
  external_assets_estimate number(18,2),
  accounts_count number,
  equity_pct float,
  fixed_income_pct float,
  alternatives_pct float,
  cash_pct float,
  aum_90d_change_pct float,
  aum_365d_change_pct float
);

create or replace table WEALTH_ANALYTICS.RETENTION.TRANSACTIONS (
  transaction_id string,
  client_id string,
  transaction_date date,
  transaction_type string,
  amount number(18,2)
);

create or replace view WEALTH_ANALYTICS.RETENTION.CLIENT_RETENTION_FEATURES as
select
  c.client_id,
  c.advisor_id,
  c.client_segment,
  c.risk_profile,
  c.attrition_90d,
  a.total_aum,
  a.external_assets_estimate,
  a.external_assets_estimate / nullif(a.total_aum + a.external_assets_estimate, 0) as external_asset_ratio,
  a.aum_90d_change_pct,
  a.aum_365d_change_pct,
  count(t.transaction_id) as transaction_count_90d,
  sum(case when t.transaction_type = 'withdrawal' then t.amount else 0 end) as withdrawal_amount_90d
from WEALTH_ANALYTICS.RETENTION.CRM_CLIENTS c
left join WEALTH_ANALYTICS.RETENTION.AUM_ACCOUNTS a
  on c.client_id = a.client_id
left join WEALTH_ANALYTICS.RETENTION.TRANSACTIONS t
  on c.client_id = t.client_id
  and t.transaction_date >= dateadd(day, -90, current_date)
group by all;

