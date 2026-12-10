"""Minimal Streamlit app: reads precomputed artifacts from data/app/, never trains."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from fieldsignal.pipeline import load_app_data
from fieldsignal.viz import apply_theme, highlight_colors

st.set_page_config(page_title="Project template", layout="wide")


@st.cache_data
def get_data() -> pd.DataFrame:
    """Load the precomputed app table once per session."""
    return load_app_data()


def main() -> None:
    """Render the page."""
    st.title("Project template")
    st.markdown(
        "One-line value proposition. Data is precomputed by the pipeline; this app only reads it."
    )
    df = get_data()
    assets = sorted(df["asset_id"].unique())
    focus = st.selectbox("Asset to highlight", assets)

    fig = px.line(
        df,
        x="period",
        y="value",
        color="asset_id",
        color_discrete_map=highlight_colors(assets, focus),
        labels={"period": "Month", "value": "Value (units)", "asset_id": "Asset"},
        title=f"Monthly value per asset, {focus} highlighted",
    )
    st.plotly_chart(apply_theme(fig), width="stretch", theme=None)

    sub = df[df["asset_id"] == focus]
    st.markdown(
        f"**Summary:** {focus} averaged {sub['value'].mean():.1f} units over "
        f"{len(sub)} months (min {sub['value'].min():.1f}, max {sub['value'].max():.1f})."
    )
    with st.expander("Chart data (table)"):
        st.dataframe(sub, hide_index=True, width="stretch")


main()
