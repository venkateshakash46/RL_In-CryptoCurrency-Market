
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


st.set_page_config(
    page_title="NEXUS QUANT | AI Portfolio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)



st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at top left, #13283b 0%, transparent 45%),
        #080d18;
    color: #f1f5f9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

section[data-testid="stSidebar"] {
    background: #0b1422;
    border-right: 1px solid #1e3045;
}

section[data-testid="stSidebar"] * {
    color: #dbeafe;
}

h1, h2, h3 {
    color: #f1f5f9 !important;
    font-weight: 700 !important;
}

p, label {
    color: #94a3b8;
}

.metric-card {
    background: linear-gradient(135deg, #152438, #101a2a);
    border: 1px solid #263b52;
    border-radius: 16px;
    padding: 22px;
    min-height: 125px;
    box-shadow: 0 8px 30px rgba(0,0,0,.18);
    transition: all .25s ease;
}

.metric-card:hover {
    border-color: #37e6c2;
    transform: translateY(-3px);
}

.metric-label {
    color: #8da2ba;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1.2px;
}

.metric-value {
    color: #37e6c2;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-sub {
    color: #64748b;
    font-size: 11px;
    margin-top: 7px;
}

.hero {
    background: linear-gradient(120deg, #12283a, #172039);
    border: 1px solid #294158;
    border-radius: 20px;
    padding: 25px 28px;
    margin-bottom: 25px;
}

.hero-label {
    color: #37e6c2;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    font-size: 31px;
    font-weight: 800;
    color: #f8fafc;
    margin-top: 8px;
}

.hero-desc {
    color: #94a3b8;
    font-size: 13px;
    margin-top: 8px;
}

div[data-testid="stPlotlyChart"] {
    background: #101a2a;
    border: 1px solid #24374c;
    border-radius: 16px;
    padding: 10px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #263b52;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    color: #94a3b8;
}

.stTabs [aria-selected="true"] {
    color: #37e6c2 !important;
}

</style>
""", unsafe_allow_html=True)




BASE_DIR = Path(__file__).resolve().parent.parent
OUT = BASE_DIR / "outputs"

metrics_file = OUT / "metrics.csv"
equity_file = OUT / "equity_curves.csv"
alloc_file = OUT / "allocations.csv"

if not metrics_file.exists():
    st.error("Metrics file not found. Run your training script first.")
    st.stop()

metrics = pd.read_csv(metrics_file)

equity = (
    pd.read_csv(equity_file)
    if equity_file.exists()
    else pd.DataFrame()
)

alloc = (
    pd.read_csv(alloc_file)
    if alloc_file.exists()
    else pd.DataFrame()
)




with st.sidebar:

    st.markdown("## ⚡ NEXUS QUANT")
    st.caption("AI PORTFOLIO INTELLIGENCE")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Performance Analytics",
            "Asset Allocation",
            "RL Intelligence"
        ]
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    st.success("Data loaded")

    st.markdown(
        "**ENGINE**  \n"
        "Deep Q-Network"
    )

    st.markdown(
        "**ENVIRONMENT**  \n"
        "Historical Backtesting"
    )

    st.divider()

    st.caption("NEXUS QUANT v1.0")




st.markdown("""
<div class="hero">
    <div class="hero-label">
        AI-POWERED QUANTITATIVE RESEARCH PLATFORM
    </div>
    <div class="hero-title">
        Portfolio Intelligence
    </div>
    <div class="hero-desc">
        Deep Reinforcement Learning · DQN Agent ·
        Multi-Asset Portfolio Analytics
    </div>
</div>
""", unsafe_allow_html=True)




m = metrics.set_index("strategy")

if "dqn" in m.index:

    row = m.loc["dqn"]

    metric_values = [
        ("TOTAL RETURN", f"{row['total_return']:.2%}", "DQN Strategy"),
        ("SHARPE RATIO", f"{row['sharpe']:.2f}", "Risk-adjusted return"),
        (
            "ANNUAL VOLATILITY",
            f"{row['annualized_volatility']:.2%}",
            "Annualized risk"
        ),
        ("MAX DRAWDOWN", f"{row['max_drawdown']:.2%}", "Peak-to-trough loss")
    ]

    cols = st.columns(4)

    for col, (label, value, sub) in zip(cols, metric_values):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

else:
    st.warning("DQN strategy metrics are not available.")


st.write("")



if page == "Overview":

    st.subheader("◈ Portfolio Performance")

    if not equity.empty:

        returns = equity.copy()

        date_col = None

        # Identify date column if present
        for col in returns.columns:
            if col.lower() in ("date", "test_day", "index"):
                date_col = col
                break

        if date_col:
            dates = returns.pop(date_col)
        else:
            dates = pd.RangeIndex(len(returns))

        returns = returns.apply(
            pd.to_numeric,
            errors="coerce"
        ).fillna(0)

        growth = (1 + returns).cumprod()

        growth.insert(0, "date", dates)

        curve = growth.melt(
            id_vars="date",
            var_name="strategy",
            value_name="growth"
        )

        fig = px.line(
            curve,
            x="date",
            y="growth",
            color="strategy",
            template="plotly_dark",
            color_discrete_sequence=[
                "#37e6c2",
                "#a78bfa",
                "#60a5fa",
                "#fb7185"
            ],
            title="Growth of $1"
        )

        fig.update_layout(
            paper_bgcolor="#101a2a",
            plot_bgcolor="#101a2a",
            font_color="#cbd5e1",
            height=430,
            hovermode="x unified",
            margin=dict(l=20, r=20, t=60, b=20),
            legend=dict(orientation="h", y=1.12)
        )

        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(gridcolor="#26374a")

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Equity curve data is unavailable.")

    st.subheader("◈ Strategy Comparison")

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )




elif page == "Performance Analytics":

    st.subheader("Performance Analytics")

    st.markdown(
        "Detailed comparison of your portfolio strategies."
    )

    numeric_cols = metrics.select_dtypes(
        include="number"
    ).columns.tolist()

    if numeric_cols:

        selected_metric = st.selectbox(
            "Select performance metric",
            numeric_cols,
            index=(
                numeric_cols.index("total_return")
                if "total_return" in numeric_cols
                else 0
            )
        )

        fig = px.bar(
            metrics,
            x="strategy",
            y=selected_metric,
            color="strategy",
            template="plotly_dark",
            color_discrete_sequence=[
                "#37e6c2",
                "#a78bfa",
                "#60a5fa"
            ],
            title=f"Strategy Comparison: {selected_metric}"
        )

        fig.update_layout(
            paper_bgcolor="#101a2a",
            plot_bgcolor="#101a2a",
            font_color="#cbd5e1",
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(metrics, use_container_width=True)



elif page == "Asset Allocation":

    st.subheader("Asset Allocation Intelligence")

    if not alloc.empty:

        weight_cols = [
            c for c in alloc.columns
            if c not in ("date", "turnover")
        ]

        if weight_cols:

            melted = alloc.melt(
                id_vars=["date"] if "date" in alloc.columns else [],
                value_vars=weight_cols,
                var_name="asset",
                value_name="weight"
            )

            fig = px.area(
                melted,
                x="date" if "date" in melted.columns else melted.index,
                y="weight",
                color="asset",
                template="plotly_dark",
                color_discrete_sequence=[
                    "#37e6c2",
                    "#a78bfa",
                    "#60a5fa",
                    "#fb7185",
                    "#fbbf24"
                ],
                title="Portfolio Weights Over Time"
            )

            fig.update_layout(
                paper_bgcolor="#101a2a",
                plot_bgcolor="#101a2a",
                font_color="#cbd5e1",
                height=450
            )

            st.plotly_chart(fig, use_container_width=True)

            latest = alloc[weight_cols].iloc[-1]

            fig2 = px.pie(
                values=latest.values,
                names=latest.index,
                hole=0.65,
                template="plotly_dark",
                title="Latest Portfolio Allocation"
            )

            fig2.update_layout(
                paper_bgcolor="#101a2a",
                font_color="#cbd5e1"
            )

            st.plotly_chart(fig2, use_container_width=True)

        else:
            st.warning("No asset weights found.")

    else:
        st.warning("Allocation data is unavailable.")




elif page == "RL Intelligence":

    st.subheader("Reinforcement Learning Intelligence")

    st.markdown("""
    Monitor your Deep Q-Network portfolio agent's
    historical backtesting performance.
    """)

    st.info(
        "Training reward history is not available in the "
        "current dashboard unless it is exported during training."
    )

    st.markdown("### Available strategy metrics")

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )


st.divider()

st.caption(
    "NEXUS QUANT © 2026 | Deep Reinforcement Learning "
    "| Historical simulations only. Demo data is not "
    "evidence of real-world market performance."
)
