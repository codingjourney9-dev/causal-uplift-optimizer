import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data.load_data import load_hillstrom
from eval.metrics import auuc_score, qini_coefficient, qini_curve, simulate_budget, uplift_by_decile
from models.uplift_models import PropensityModel, SLearner, TLearner, XLearner, segment_users

st.set_page_config(page_title="Causal Uplift & Budget Optimizer", layout="wide")


@st.cache_resource
def train_all():
    d = load_hillstrom()
    models = {
        "Propensity": PropensityModel(),
        "S-Learner": SLearner(),
        "T-Learner": TLearner(),
        "X-Learner": XLearner(),
    }
    scores = {}
    for name, m in models.items():
        m.fit(d["X_train"], d["t_train"], d["y_train"])
        scores[name] = m.predict(d["X_test"])
    p_ctrl = models["T-Learner"].predict_control_prob(d["X_test"])
    return d, scores, p_ctrl


d, scores, p_ctrl = train_all()
y_test = d["y_test"]
t_test = d["t_test"]

st.title("Causal Uplift Modeling & Promo Budget Optimizer")
st.caption("Hillstrom Email Marketing Dataset (64k users) | LightGBM Meta-Learners (S, T, X) vs Propensity Baseline")

with st.sidebar:
    st.header("Campaign Parameters")
    top_pct = st.slider("Target Top % of Users", 5, 100, 20, 5) / 100.0
    val_conv = st.number_input("Value per Conversion ($)", min_value=5.0, max_value=200.0, value=25.0, step=5.0)
    promo_cost = st.number_input("Promo Cost per User ($)", min_value=0.1, max_value=20.0, value=1.0, step=0.5)
    selected_model = st.selectbox("Model for Segmentation & Deciles", ["X-Learner", "S-Learner", "T-Learner"])

tab1, tab2, tab3 = st.tabs(["Model Comparison & Qini", "Budget ROI Simulator", "User Segmentation"])

with tab1:
    rows = []
    fig_qini = go.Figure()
    for name, s in scores.items():
        q = qini_coefficient(y_test, t_test, s)
        a = auuc_score(y_test, t_test, s)
        sim = simulate_budget(y_test, t_test, s, top_pct=top_pct, value_per_conv=val_conv, promo_cost=promo_cost)
        rows.append({
            "Model": name,
            "Qini": round(q, 4),
            "AUUC": round(a, 4),
            "Inc. Conversions": sim["inc_conversions"],
            "Net Profit ($)": sim["net_profit"],
            "ROI (%)": sim["roi_pct"],
        })
        frac, gain = qini_curve(y_test, t_test, s)
        step = max(1, len(frac) // 200)
        fig_qini.add_trace(go.Scatter(x=frac[::step] * 100, y=gain[::step], mode="lines", name=name))

    fig_qini.add_trace(go.Scatter(
        x=[0, 100], y=[0, gain[-1]], mode="lines", name="Random", line=dict(dash="dash", color="gray")
    ))
    fig_qini.update_layout(
        title="Qini Curve (Cumulative Incremental Visits)",
        xaxis_title="Population Targeted (%)",
        yaxis_title="Incremental Visits",
        height=450,
    )
    st.plotly_chart(fig_qini, use_container_width=True)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab2:
    x_sim = simulate_budget(y_test, t_test, scores["X-Learner"], top_pct, val_conv, promo_cost)
    p_sim = simulate_budget(y_test, t_test, scores["Propensity"], top_pct, val_conv, promo_cost)
    rng = np.random.default_rng(42)
    r_sim = simulate_budget(y_test, t_test, rng.random(len(y_test)), top_pct, val_conv, promo_cost)

    c1, c2, c3 = st.columns(3)
    c1.metric("X-Learner Net Profit", f"${x_sim['net_profit']:,.2f}", f"{x_sim['roi_pct']}% ROI")
    c2.metric("Propensity Net Profit", f"${p_sim['net_profit']:,.2f}", f"{p_sim['roi_pct']}% ROI")
    c3.metric("Random Targeting Profit", f"${r_sim['net_profit']:,.2f}", f"{r_sim['roi_pct']}% ROI")

    pcts = [p / 100.0 for p in range(5, 101, 5)]
    fig_roi = go.Figure()
    for name in ["X-Learner", "S-Learner", "Propensity"]:
        profits = [simulate_budget(y_test, t_test, scores[name], p, val_conv, promo_cost)["net_profit"] for p in pcts]
        fig_roi.add_trace(go.Scatter(x=[p * 100 for p in pcts], y=profits, mode="lines+markers", name=name))
    fig_roi.update_layout(
        title="Net Profit vs. Target Budget (%)",
        xaxis_title="Top % of Users Targeted",
        yaxis_title="Net Profit ($)",
        height=420,
    )
    st.plotly_chart(fig_roi, use_container_width=True)

with tab3:
    segs = segment_users(scores[selected_model], p_ctrl)
    seg_counts = pd.Series(segs).value_counts().reset_index()
    seg_counts.columns = ["Segment", "Users"]
    seg_counts["Share (%)"] = (seg_counts["Users"] / len(segs) * 100).round(1)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"User Segments ({selected_model})")
        st.dataframe(seg_counts, use_container_width=True, hide_index=True)

    with col2:
        dec = uplift_by_decile(y_test, t_test, scores[selected_model])
        fig_dec = go.Figure(go.Bar(x=dec["decile"], y=dec["uplift"] * 100))
        fig_dec.update_layout(
            title=f"Observed Uplift by Decile ({selected_model})",
            xaxis_title="Uplift Decile (1 = Highest Predicted Uplift)",
            yaxis_title="Observed Lift (%)",
            height=380,
        )
        st.plotly_chart(fig_dec, use_container_width=True)