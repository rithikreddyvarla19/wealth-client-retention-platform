from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.scoring import RetentionScoringService  # noqa: E402
from etl.sources import LocalFinancialDataSource  # noqa: E402
from features.retention_features import as_scoring_record, build_feature_frame  # noqa: E402

st.set_page_config(page_title="Wealth Retention Advisor Dashboard", layout="wide")


@st.cache_data
def load_features() -> pd.DataFrame:
    data = LocalFinancialDataSource(ROOT / "data" / "sample").load_all()
    return build_feature_frame(data)


features = load_features()
service = RetentionScoringService()
scores = pd.DataFrame(
    [service.score(row["client_id"], as_scoring_record(row)) for _, row in features.iterrows()]
)
view = features.merge(scores, on="client_id", how="left")

st.title("Wealth Client Retention")

metrics = st.columns(4)
metrics[0].metric("Clients Monitored", len(view))
metrics[1].metric("High or Critical Risk", int(view["risk_tier"].isin(["high", "critical"]).sum()))
metrics[2].metric("Avg Retention Risk", f"{view['retention_risk_score'].mean():.1%}")
metrics[3].metric(
    "Avg Consolidation Opportunity", f"{view['consolidation_opportunity_score'].mean():.1%}"
)

left, right = st.columns([1.2, 1])
with left:
    st.subheader("Advisor Book Risk")
    advisor_summary = (
        view.groupby("advisor_id", as_index=False)
        .agg(
            avg_risk=("retention_risk_score", "mean"),
            total_aum=("total_aum", "sum"),
            clients=("client_id", "count"),
            consolidation_opportunity=("consolidation_opportunity_score", "mean"),
        )
        .sort_values("avg_risk", ascending=False)
    )
    st.dataframe(advisor_summary, use_container_width=True, hide_index=True)

with right:
    st.subheader("Risk by Segment")
    segment_summary = view.groupby("client_segment", as_index=False)["retention_risk_score"].mean()
    st.plotly_chart(
        px.bar(
            segment_summary, x="client_segment", y="retention_risk_score", color="client_segment"
        ),
        use_container_width=True,
    )

st.subheader("Client Prioritization")
priority_columns = [
    "client_id",
    "advisor_id",
    "client_segment",
    "total_aum",
    "retention_risk_score",
    "risk_tier",
    "consolidation_opportunity_score",
    "relationship_health_score",
]
st.dataframe(
    view[priority_columns].sort_values(
        ["retention_risk_score", "total_aum"], ascending=[False, False]
    ),
    use_container_width=True,
    hide_index=True,
)

selected_client = st.selectbox("Client", view["client_id"].tolist())
client = view[view["client_id"] == selected_client].iloc[0]
score = service.score(client["client_id"], as_scoring_record(client))

detail_cols = st.columns([1, 1])
with detail_cols[0]:
    st.subheader("Churn Drivers")
    st.dataframe(pd.DataFrame(score["top_drivers"]), use_container_width=True, hide_index=True)
with detail_cols[1]:
    st.subheader("Recommended Actions")
    for action in score["recommended_actions"]:
        st.write(f"- {action}")
