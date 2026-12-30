"""
Telecom Customer Churn Prediction — Frontend Dashboard (Streamlit).

Clean enterprise white & blue interface wired strictly to the existing
`predict_churn()` function in `backend.py` without modifying any backend or ML files.
"""

from __future__ import annotations

from datetime import datetime
import html
import math
import os
from pathlib import Path
from typing import Any

import altair as alt  # pyrefly: ignore[missing-import]
import pandas as pd  # pyrefly: ignore[missing-import]
import streamlit as st  # pyrefly: ignore[missing-import]

PROJECT_DIR = Path(__file__).resolve().parent
# Ensure backend.py's relative joblib.load("churn_model.pkl") resolves from any launch cwd
if not (Path.cwd() / "churn_model.pkl").exists() and (PROJECT_DIR / "churn_model.pkl").exists():
    os.chdir(PROJECT_DIR)

try:
    from backend import predict_churn
except Exception as exc:  # pragma: no cover - deployment safeguard
    st.error(
        f"Failed to load backend model (`backend.py` / `churn_model.pkl`). "
        f"Verify all project files are present in `{PROJECT_DIR}`.\n\nDetails: {exc}"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Page configuration & stylesheet loading
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Telecom Churn Analytics",
    page_icon="TC",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = PROJECT_DIR / "styles.css"


def load_styles() -> None:
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


load_styles()

# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------
CONTRACT_OPTIONS = ["Month-to-month", "One year", "Two year"]

NAV_PAGES = [
    "Overview Dashboard",
    "Customer Churn Prediction",
    "Prediction Results",
    "Customer Information",
]

CONTRACT_COLORS = {
    "Month-to-month": "#dc2626",
    "One year": "#2563eb",
    "Two year": "#059669",
}

BENCHMARK_PROFILES: list[dict[str, Any]] = [
    {
        "profile": "New Month-to-Month",
        "name": "Aarav Mehta",
        "customer_id": "TC-10428",
        "region": "West Metro",
        "monthly_charges": 70.70,
        "tenure": 2,
        "contract": "Month-to-month",
    },
    {
        "profile": "High-Spend New Fiber",
        "name": "Priya Nair",
        "customer_id": "TC-10891",
        "region": "South Hub",
        "monthly_charges": 98.50,
        "tenure": 4,
        "contract": "Month-to-month",
    },
    {
        "profile": "Mid-Tenure Annual",
        "name": "Daniel Brooks",
        "customer_id": "TC-11205",
        "region": "North Zone",
        "monthly_charges": 64.20,
        "tenure": 18,
        "contract": "One year",
    },
    {
        "profile": "Premium Annual",
        "name": "Sofia Chen",
        "customer_id": "TC-11673",
        "region": "Central City",
        "monthly_charges": 89.90,
        "tenure": 30,
        "contract": "One year",
    },
    {
        "profile": "Loyal Two-Year Saver",
        "name": "Marcus Rivera",
        "customer_id": "TC-12014",
        "region": "East Bay",
        "monthly_charges": 38.40,
        "tenure": 56,
        "contract": "Two year",
    },
    {
        "profile": "Enterprise Two-Year",
        "name": "Elena Novak",
        "customer_id": "TC-12490",
        "region": "West Metro",
        "monthly_charges": 94.00,
        "tenure": 68,
        "contract": "Two year",
    },
]


def inr(amount: float) -> str:
    """Format Indian Rupee safely inside HTML blocks."""
    return f"&#8377;{amount:,.2f}"


def inr_plain(amount: float) -> str:
    return f"₹{amount:,.2f}"


def risk_tier(probability: float) -> dict[str, str]:
    if probability >= 50.0:
        return {
            "label": "High Risk",
            "badge_class": "badge-red",
            "verdict_class": "verdict-high",
            "color": "#dc2626",
            "summary": "Immediate retention outreach is recommended before the next billing cycle.",
        }
    if probability >= 25.0:
        return {
            "label": "Moderate Risk",
            "badge_class": "badge-amber",
            "verdict_class": "verdict-moderate",
            "color": "#d97706",
            "summary": "Elevated churn sensitivity; consider targeted loyalty or term-upgrade offers.",
        }
    return {
        "label": "Low Risk",
        "badge_class": "badge-green",
        "verdict_class": "verdict-low",
        "color": "#059669",
        "summary": "Low predicted churn risk. Maintain standard service quality and account check-ins.",
    }


def lifecycle_stage(tenure: int) -> str:
    if tenure <= 6:
        return "Onboarding (0–6 mo)"
    if tenure <= 18:
        return "Early Growth (7–18 mo)"
    if tenure <= 36:
        return "Established (19–36 mo)"
    return "Long-Term (37+ mo)"


def make_svg_gauge(probability: float, size: int = 172, uid: str = "g1") -> str:
    """Render a clean, flat enterprise SVG progress ring on white background."""
    clamped = max(0.0, min(100.0, float(probability)))
    tier = risk_tier(clamped)
    radius = 66
    stroke = 12
    cx = cy = 86
    circumference = 2 * math.pi * radius
    offset = circumference * (1.0 - clamped / 100.0)
    color = tier["color"]
    label = html.escape(tier["label"])
    return (
        f'<div class="gauge-wrap">'
        f'<svg id="ring-{uid}" width="{size}" height="{size}" viewBox="0 0 172 172" role="img" '
        f'aria-label="Churn probability {clamped:.2f} percent">'
        f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="#e2e8f0" stroke-width="{stroke}"/>'
        f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="{color}" '
        f'stroke-width="{stroke}" stroke-linecap="round" '
        f'stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}" '
        f'transform="rotate(-90 {cx} {cy})"/>'
        f'<text x="{cx}" y="{cy - 2}" text-anchor="middle" fill="#0f172a" '
        f'font-family="Inter, sans-serif" font-size="27" font-weight="700">{clamped:.1f}%</text>'
        f'<text x="{cx}" y="{cy + 18}" text-anchor="middle" fill="{color}" '
        f'font-family="Inter, sans-serif" font-size="11" font-weight="600">{label}</text>'
        f'<text x="{cx}" y="{cy + 34}" text-anchor="middle" fill="#64748b" '
        f'font-family="Inter, sans-serif" font-size="10">Churn probability</text>'
        f'</svg></div>'
    )


def render_kpi_card(
    label: str,
    value: str,
    badge: str,
    subtitle: str,
    badge_class: str = "badge-blue",
    accent_color: str = "#2563eb",
) -> str:
    return (
        f'<div class="kpi-card" style="--kpi-accent:{accent_color};">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-meta">'
        f'<span class="badge {badge_class}">{html.escape(badge)}</span>'
        f'<span>{html.escape(subtitle)}</span>'
        f'</div>'
        f'</div>'
    )


def configure_light_chart(chart: Any) -> Any:
    """Apply crisp enterprise white & blue styling to Altair charts."""
    return (
        chart.configure(background="#ffffff")
        .configure_view(strokeWidth=0, fill="#ffffff")
        .configure_axis(
            domainColor="#cbd5e1",
            gridColor="#e2e8f0",
            tickColor="#cbd5e1",
            labelColor="#475569",
            titleColor="#334155",
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
            titleFontSize=11.5,
            titleFontWeight=600,
        )
        .configure_legend(
            labelColor="#334155",
            titleColor="#0f172a",
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            orient="top",
            symbolType="circle",
            labelFontSize=11,
        )
        .configure_title(
            color="#0f172a",
            font="Inter, sans-serif",
            fontSize=13,
            fontWeight=600,
        )
    )


# ---------------------------------------------------------------------------
# Backend-powered helpers (strictly read-only via backend.predict_churn)
# ---------------------------------------------------------------------------
def run_prediction(monthly_charges: float, tenure: int, contract: str) -> dict[str, Any]:
    """Call existing backend `predict_churn()` and record the result."""
    result_text, raw_prob = predict_churn(float(monthly_charges), int(tenure), str(contract))
    probability = float(raw_prob)
    record = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "monthly_charges": round(float(monthly_charges), 2),
        "tenure": int(tenure),
        "contract": str(contract),
        "result": str(result_text),
        "probability": round(probability, 2),
        "risk_tier": risk_tier(probability)["label"],
    }
    st.session_state["latest_prediction"] = record
    st.session_state["prediction_history"].insert(0, record)
    st.session_state["prediction_history"] = st.session_state["prediction_history"][:50]
    return record


@st.cache_data(show_spinner=False)
def simulate_model_grid() -> pd.DataFrame:
    """Evaluate predict_churn() across a standardized grid for Overview charts."""
    charges_grid = [25, 40, 55, 70, 85, 100, 115]
    tenure_grid = [1, 6, 12, 24, 36, 48, 60, 72]
    rows = []
    for contract in CONTRACT_OPTIONS:
        for tenure in tenure_grid:
            for charge in charges_grid:
                res, prob = predict_churn(float(charge), int(tenure), contract)
                rows.append(
                    {
                        "Contract": contract,
                        "Tenure": int(tenure),
                        "MonthlyCharges": float(charge),
                        "Probability": float(prob),
                        "Result": str(res),
                        "HighRisk": 1 if "YES" in str(res) else 0,
                    }
                )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def simulate_tenure_curve(monthly_charges: float, contract: str) -> pd.DataFrame:
    points = [1, 3, 6, 9, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72]
    rows = []
    for t in points:
        res, prob = predict_churn(float(monthly_charges), int(t), contract)
        rows.append({"Tenure": t, "Probability": float(prob), "Result": str(res)})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def simulate_contract_comparison(monthly_charges: float, tenure: int) -> pd.DataFrame:
    rows = []
    for c in CONTRACT_OPTIONS:
        res, prob = predict_churn(float(monthly_charges), int(tenure), c)
        rows.append(
            {
                "Contract": c,
                "Probability": float(prob),
                "Retention": round(100.0 - float(prob), 2),
                "Result": str(res),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def score_benchmark_profiles() -> pd.DataFrame:
    rows = []
    for item in BENCHMARK_PROFILES:
        res, prob = predict_churn(item["monthly_charges"], item["tenure"], item["contract"])
        rows.append(
            {
                "Profile": item["profile"],
                "Customer ID": item["customer_id"],
                "Name": item["name"],
                "Region": item["region"],
                "Monthly Charges": item["monthly_charges"],
                "Tenure (mo)": item["tenure"],
                "Contract": item["contract"],
                "Churn Probability (%)": float(prob),
                "Prediction": str(res),
                "Risk Tier": risk_tier(float(prob))["label"],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Session state initialization & callbacks
# ---------------------------------------------------------------------------
def init_state() -> None:
    st.session_state.setdefault("active_page", "Overview Dashboard")
    st.session_state.setdefault("form_monthly_charges", 70.70)
    st.session_state.setdefault("form_tenure", 2)
    st.session_state.setdefault("form_contract", "Month-to-month")
    st.session_state.setdefault("latest_prediction", None)
    st.session_state.setdefault("prediction_history", [])
    st.session_state.setdefault(
        "customer_meta",
        {
            "name": "Aarav Mehta",
            "customer_id": "TC-10428",
            "region": "West Metro",
            "notes": "Default sample customer aligned with test_backend.py.",
        },
    )


def navigate_to(page: str) -> None:
    st.session_state["active_page"] = page


def apply_preset(
    monthly_charges: float,
    tenure: int,
    contract: str,
    meta: dict[str, str] | None = None,
) -> None:
    st.session_state["form_monthly_charges"] = float(monthly_charges)
    st.session_state["form_tenure"] = int(tenure)
    st.session_state["form_contract"] = contract
    if meta:
        st.session_state["customer_meta"] = dict(meta)


def score_and_open_results(monthly_charges: float, tenure: int, contract: str) -> None:
    run_prediction(monthly_charges, tenure, contract)
    st.session_state["active_page"] = "Prediction Results"


def load_benchmark_and_predict(row: dict[str, Any]) -> None:
    st.session_state["form_monthly_charges"] = float(row["Monthly Charges"])
    st.session_state["form_tenure"] = int(row["Tenure (mo)"])
    st.session_state["form_contract"] = str(row["Contract"])
    st.session_state["customer_meta"] = {
        "name": str(row["Name"]),
        "customer_id": str(row["Customer ID"]),
        "region": str(row["Region"]),
        "notes": f"Loaded from benchmark profile: {row['Profile']}.",
    }
    run_prediction(row["Monthly Charges"], row["Tenure (mo)"], row["Contract"])
    st.session_state["active_page"] = "Prediction Results"


def retention_recommendations(
    monthly_charges: float,
    tenure: int,
    contract: str,
    probability: float,
) -> list[dict[str, str]]:
    recs: list[dict[str, str]] = []
    if contract == "Month-to-month":
        comp = simulate_contract_comparison(monthly_charges, tenure)
        two_yr = float(comp.loc[comp["Contract"] == "Two year", "Probability"].iloc[0])
        drop = max(0.0, probability - two_yr)
        recs.append(
            {
                "color": "#2563eb",
                "title": "Offer an annual or two-year contract upgrade",
                "body": f"Moving this profile to a Two year contract lowers predicted churn by {drop:.1f} pts (to {two_yr:.2f}%).",
            }
        )
    if tenure <= 12:
        recs.append(
            {
                "color": "#0284c7",
                "title": "Prioritize early-tenure onboarding check-ins",
                "body": f"At {tenure} months tenure, proactive service reviews reduce drop-off during the highest-risk window.",
            }
        )
    if monthly_charges >= 80.0:
        recs.append(
            {
                "color": "#d97706",
                "title": "Review plan value and pricing fit",
                "body": f"Monthly charges of {inr_plain(monthly_charges)} are in the upper tier; consider bundled benefits or loyalty credits.",
            }
        )
    if probability >= 50.0:
        recs.append(
            {
                "color": "#dc2626",
                "title": "Assign to retention queue",
                "body": "High predicted risk — schedule direct outreach before the upcoming renewal/billing date.",
            }
        )
    else:
        recs.append(
            {
                "color": "#059669",
                "title": "Maintain standard retention cadence",
                "body": "Below high-risk threshold. Continue monitoring usage and billing satisfaction.",
            }
        )
    return recs


init_state()

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<div class="brand-mark">'
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#1d4ed8" '
        'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 12h4l3-7 4 14 3-7h4"/>'
        '</svg>'
        '</div>'
        '<div>'
        '<div class="brand-title">Telecom Churn</div>'
        '<div class="brand-sub">Analytics Portal</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section-label">Workspace</div>', unsafe_allow_html=True)
    active_page = st.radio(
        "Navigation",
        options=NAV_PAGES,
        key="active_page",
        label_visibility="collapsed",
    )

    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="sidebar-box">'
        '<div class="sidebar-box-title"><span class="status-dot"></span>Model Connected</div>'
        '<div class="sidebar-box-text">'
        'Scoring via <code>backend.predict_churn()</code><br>'
        'Read-only inference mode.'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    latest_sb = st.session_state["latest_prediction"]
    if latest_sb is not None:
        t_sb = risk_tier(latest_sb["probability"])
        sb_prob = max(0.0, min(100.0, float(latest_sb["probability"])))
        st.markdown(
            f'<div class="sidebar-latest">'
            f'<div class="sidebar-latest-top">'
            f'<span class="sidebar-latest-label">Latest Score</span>'
            f'<span class="badge {t_sb["badge_class"]}">{html.escape(t_sb["label"])}</span>'
            f'</div>'
            f'<div class="sidebar-latest-val" style="color:{t_sb["color"]};">'
            f'{sb_prob:.2f}%</div>'
            f'<div class="sidebar-progress-track">'
            f'<div class="sidebar-progress-fill" style="width:{max(3.0, sb_prob):.1f}%;background:{t_sb["color"]};"></div>'
            f'</div>'
            f'<div class="sidebar-latest-sub">'
            f'{inr(latest_sb["monthly_charges"])}/mo · {latest_sb["tenure"]} mo · {html.escape(latest_sb["contract"])}'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sidebar-latest">'
            '<div class="sidebar-latest-top">'
            '<span class="sidebar-latest-label">Latest Score</span>'
            '<span class="badge badge-slate">Idle</span>'
            '</div>'
            '<div class="sidebar-latest-val" style="font-size:1.02rem;color:#0f172a;">No prediction yet</div>'
            '<div class="sidebar-latest-sub">Open Customer Churn Prediction to score a customer.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    runs_sb = len(st.session_state["prediction_history"])
    st.markdown(
        f'<div class="sidebar-meta-grid">'
        f'<div class="sidebar-meta-tile">'
        f'<div class="sidebar-meta-k">Predictions</div>'
        f'<div class="sidebar-meta-v">{runs_sb}</div>'
        f'</div>'
        f'<div class="sidebar-meta-tile">'
        f'<div class="sidebar-meta-k">Currency</div>'
        f'<div class="sidebar-meta-v">INR (&#8377;)</div>'
        f'</div>'
        f'</div>'
        f'<div class="sidebar-footer">Telecom Churn Analytics · Ready to Deploy</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 1: Overview Dashboard
# ---------------------------------------------------------------------------
def render_overview_page() -> None:
    grid_df = simulate_model_grid()
    avg_prob = float(grid_df["Probability"].mean())
    mtm_avg = float(grid_df.loc[grid_df["Contract"] == "Month-to-month", "Probability"].mean())
    two_yr_avg = float(grid_df.loc[grid_df["Contract"] == "Two year", "Probability"].mean())
    flagged_pct = float(grid_df["HighRisk"].mean() * 100.0)
    runs_count = len(st.session_state["prediction_history"])

    # Clean compact header row with direct action button
    hdr_l, hdr_r = st.columns([3.2, 1.0])
    with hdr_l:
        st.markdown(
            '<div class="page-header" style="border-bottom:none;padding-bottom:0;margin-bottom:0.4rem;">'
            '<h1 class="page-title">Overview Dashboard</h1>'
            '<p class="page-subtitle">'
            'Model-simulated churn behavior across billing tiers, tenure, and contract types via '
            '<code>predict_churn()</code>.'
            '</p>'
            '</div>',
            unsafe_allow_html=True,
        )
    with hdr_r:
        st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)
        st.button(
            "New Prediction",
            type="primary",
            width="stretch",
            on_click=navigate_to,
            args=("Customer Churn Prediction",),
        )
    st.markdown(
        '<div style="border-bottom:1px solid #e2e8f0;margin-bottom:1.1rem;"></div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            render_kpi_card(
                label="Average Churn Risk",
                value=f"{avg_prob:.1f}%",
                badge=f"{len(grid_df)} profiles",
                subtitle="simulated grid mean",
                badge_class="badge-blue",
                accent_color="#2563eb",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            render_kpi_card(
                label="Month-to-Month Avg",
                value=f"{mtm_avg:.1f}%",
                badge="Highest risk",
                subtitle="short-term contracts",
                badge_class="badge-red",
                accent_color="#dc2626",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            render_kpi_card(
                label="Two-Year Contract Avg",
                value=f"{two_yr_avg:.1f}%",
                badge=f"-{(mtm_avg - two_yr_avg):.1f} pts",
                subtitle="vs month-to-month",
                badge_class="badge-green",
                accent_color="#059669",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            render_kpi_card(
                label="Flagged Profiles (YES)",
                value=f"{flagged_pct:.1f}%",
                badge=f"{runs_count} scored",
                subtitle="in current session",
                badge_class="badge-slate",
                accent_color="#1d4ed8",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    # Row 1: Tenure curve + Contract comparison
    col_l, col_r = st.columns([1.45, 1.0], gap="medium")

    with col_l:
        with st.container(border=True):
            st.markdown(
                '<div class="card-header">'
                '<div>'
                '<div class="card-title">Churn Probability by Tenure &amp; Contract</div>'
                '<div class="card-subtitle">Mean model score across monthly charges (&#8377;25–&#8377;115)</div>'
                '</div>'
                '<span class="badge badge-blue">Model Output</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            tenure_agg = grid_df.groupby(["Tenure", "Contract"], as_index=False)["Probability"].mean()
            line_chart = (
                alt.Chart(tenure_agg)
                .mark_line(point=alt.OverlayMarkDef(filled=True, size=50), strokeWidth=2.4)
                .encode(
                    x=alt.X("Tenure:Q", title="Tenure (months)", scale=alt.Scale(domain=[0, 74])),
                    y=alt.Y("Probability:Q", title="Churn Probability (%)", scale=alt.Scale(domain=[0, 80])),
                    color=alt.Color(
                        "Contract:N",
                        scale=alt.Scale(
                            domain=CONTRACT_OPTIONS,
                            range=[CONTRACT_COLORS[c] for c in CONTRACT_OPTIONS],
                        ),
                        title="Contract Type",
                    ),
                    tooltip=[
                        alt.Tooltip("Contract:N", title="Contract"),
                        alt.Tooltip("Tenure:Q", title="Tenure (mo)"),
                        alt.Tooltip("Probability:Q", title="Avg Churn (%)", format=".2f"),
                    ],
                )
                .properties(height=270)
            )
            st.altair_chart(configure_light_chart(line_chart), width="stretch", theme=None)

    with col_r:
        with st.container(border=True):
            st.markdown(
                '<div class="card-header">'
                '<div>'
                '<div class="card-title">Mean Risk by Contract Type</div>'
                '<div class="card-subtitle">Comparison across all 3 contract terms</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            contract_agg = grid_df.groupby("Contract", as_index=False)["Probability"].mean()
            bars = (
                alt.Chart(contract_agg)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=52)
                .encode(
                    x=alt.X("Contract:N", sort=CONTRACT_OPTIONS, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Probability:Q", title="Mean Churn (%)", scale=alt.Scale(domain=[0, 55])),
                    color=alt.Color(
                        "Contract:N",
                        scale=alt.Scale(
                            domain=CONTRACT_OPTIONS,
                            range=[CONTRACT_COLORS[c] for c in CONTRACT_OPTIONS],
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Contract:N", title="Contract"),
                        alt.Tooltip("Probability:Q", title="Mean Churn (%)", format=".2f"),
                    ],
                )
            )
            labels = bars.mark_text(dy=-9, color="#0f172a", fontWeight=600, fontSize=11.5).encode(
                text=alt.Text("Probability:Q", format=".1f")
            )
            st.altair_chart(
                configure_light_chart((bars + labels).properties(height=270)),
                width="stretch",
                theme=None,
            )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Row 2: Blue sequential heatmap + Quick summary table
    col_hm, col_tb = st.columns([1.45, 1.0], gap="medium")

    with col_hm:
        with st.container(border=True):
            hc1, hc2 = st.columns([1.5, 1.0])
            with hc1:
                st.markdown(
                    '<div class="card-title">Risk Matrix: Monthly Charges vs. Tenure</div>'
                    '<div class="card-subtitle">Each cell is computed directly via <code>predict_churn()</code></div>',
                    unsafe_allow_html=True,
                )
            with hc2:
                hm_contract = st.selectbox(
                    "Contract filter",
                    options=CONTRACT_OPTIONS,
                    index=0,
                    key="overview_hm_contract",
                    label_visibility="collapsed",
                )
            hm_df = grid_df[grid_df["Contract"] == hm_contract]
            heat = (
                alt.Chart(hm_df)
                .mark_rect(cornerRadius=3, stroke="#ffffff", strokeWidth=2)
                .encode(
                    x=alt.X("Tenure:O", title="Tenure (months)", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("MonthlyCharges:O", title="Monthly Charges (₹)", sort="descending"),
                    color=alt.Color(
                        "Probability:Q",
                        title="Churn %",
                        scale=alt.Scale(
                            range=["#eff6ff", "#bfdbfe", "#60a5fa", "#2563eb", "#1e3a8a"],
                            domain=[0, 75],
                        ),
                    ),
                    tooltip=[
                        alt.Tooltip("Contract:N", title="Contract"),
                        alt.Tooltip("Tenure:O", title="Tenure (mo)"),
                        alt.Tooltip("MonthlyCharges:O", title="Monthly Charges (₹)"),
                        alt.Tooltip("Probability:Q", title="Churn Prob (%)", format=".2f"),
                        alt.Tooltip("Result:N", title="Prediction"),
                    ],
                )
                .properties(height=255)
            )
            st.altair_chart(configure_light_chart(heat), width="stretch", theme=None)

    with col_tb:
        with st.container(border=True):
            st.markdown(
                '<div class="card-header">'
                '<div>'
                '<div class="card-title">Sample Benchmark Scores</div>'
                '<div class="card-subtitle">Quick reference scored live by the model</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            bench_df = score_benchmark_profiles()
            st.dataframe(
                bench_df[["Profile", "Tenure (mo)", "Contract", "Churn Probability (%)"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "Churn Probability (%)": st.column_config.ProgressColumn(
                        "Churn %", min_value=0.0, max_value=100.0, format="%.1f%%"
                    ),
                },
            )
            st.button(
                "View All Customer Profiles",
                type="secondary",
                width="stretch",
                on_click=navigate_to,
                args=("Customer Information",),
            )


# ---------------------------------------------------------------------------
# PAGE 2: Customer Churn Prediction
# ---------------------------------------------------------------------------
def render_prediction_page() -> None:
    st.markdown(
        '<div class="page-header">'
        '<h1 class="page-title">Customer Churn Prediction</h1>'
        '<p class="page-subtitle">'
        'Enter customer billing and contract details to run <code>backend.predict_churn()</code> '
        'and view immediate risk scoring.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Compact quick-fill presets
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.button(
            "Sample: ₹70.70 / 2 mo",
            width="stretch",
            on_click=apply_preset,
            args=(70.70, 2, "Month-to-month", {"name": "Aarav Mehta", "customer_id": "TC-10428", "region": "West Metro", "notes": "Default sample aligned with test_backend.py."}),
        )
    with p2:
        st.button(
            "High Spend: ₹98.50 / 4 mo",
            width="stretch",
            on_click=apply_preset,
            args=(98.50, 4, "Month-to-month", {"name": "Priya Nair", "customer_id": "TC-10891", "region": "South Hub", "notes": "High monthly bill with short tenure."}),
        )
    with p3:
        st.button(
            "Mid-Tenure: ₹64.20 / 18 mo",
            width="stretch",
            on_click=apply_preset,
            args=(64.20, 18, "One year", {"name": "Daniel Brooks", "customer_id": "TC-11205", "region": "North Zone", "notes": "One-year contract renewal candidate."}),
        )
    with p4:
        st.button(
            "Long-Term: ₹38.40 / 56 mo",
            width="stretch",
            on_click=apply_preset,
            args=(38.40, 56, "Two year", {"name": "Marcus Rivera", "customer_id": "TC-12014", "region": "East Bay", "notes": "Long-tenured two-year subscriber."}),
        )

    st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)

    col_form, col_result = st.columns([1.05, 1.15], gap="large")

    with col_form:
        with st.form("churn_prediction_form", clear_on_submit=False):
            st.markdown(
                '<div class="card-title" style="margin-bottom:0.15rem;">Input Parameters</div>'
                '<div class="card-subtitle" style="margin-bottom:0.95rem;">'
                'Values passed directly to <code>predict_churn(monthly_charges, tenure, contract)</code>.'
                '</div>',
                unsafe_allow_html=True,
            )

            monthly_charges = st.number_input(
                "Monthly Charges (₹)",
                min_value=10.0,
                max_value=200.0,
                step=0.50,
                format="%.2f",
                key="form_monthly_charges",
                help="Recurring monthly telecom charge in Indian Rupees (₹).",
            )

            tenure = st.slider(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                step=1,
                key="form_tenure",
                help="Number of months the customer has remained subscribed.",
            )

            contract = st.selectbox(
                "Contract Type",
                options=CONTRACT_OPTIONS,
                key="form_contract",
                help="Active service agreement term.",
            )

            st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Predict Churn", type="primary", width="stretch")

        st.markdown(
            '<div class="info-note">'
            'Predictions are returned directly by <code>backend.predict_churn()</code> without modifying model logic.'
            '</div>',
            unsafe_allow_html=True,
        )

    if submitted:
        run_prediction(monthly_charges, tenure, contract)
        st.rerun()

    record = st.session_state["latest_prediction"]

    with col_result:
        with st.container(border=True):
            if record is not None:
                t_info = risk_tier(record["probability"])
                st.markdown(
                    f'<div class="card-header">'
                    f'<div>'
                    f'<div class="card-title">Prediction Output</div>'
                    f'<div class="card-subtitle">Updated at {html.escape(record["timestamp"])}</div>'
                    f'</div>'
                    f'<span class="badge {t_info["badge_class"]}">{html.escape(t_info["label"])}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                r_left, r_right = st.columns([0.95, 1.3])
                with r_left:
                    st.markdown(make_svg_gauge(record["probability"], size=164, uid="pred"), unsafe_allow_html=True)
                with r_right:
                    st.markdown(
                        f'<div class="verdict-panel {t_info["verdict_class"]}" style="margin-top:0.35rem;">'
                        f'<div class="verdict-eyebrow">Model Verdict</div>'
                        f'<div class="verdict-title" style="font-size:1.18rem;">{html.escape(record["result"])}</div>'
                        f'<p class="verdict-desc">Probability: <strong>{record["probability"]:.2f}%</strong><br>'
                        f'{inr(record["monthly_charges"])}/mo · {record["tenure"]} mo · {html.escape(record["contract"])}</p>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                # Instant inline contract comparison bars for fast decision-making
                comp_df = simulate_contract_comparison(record["monthly_charges"], record["tenure"])
                bars_html = ['<div style="margin-top:0.85rem;padding-top:0.75rem;border-top:1px solid #e2e8f0;">']
                bars_html.append('<div class="card-title" style="font-size:0.84rem;margin-bottom:0.55rem;">Same Customer Across Contract Terms</div>')
                for _, row in comp_df.iterrows():
                    c_name = str(row["Contract"])
                    c_prob = float(row["Probability"])
                    c_color = CONTRACT_COLORS[c_name]
                    bars_html.append(
                        f'<div class="mini-bar-row">'
                        f'<div class="mini-bar-top">'
                        f'<span class="mini-bar-label">{html.escape(c_name)}</span>'
                        f'<span class="mini-bar-val">{c_prob:.2f}%</span>'
                        f'</div>'
                        f'<div class="mini-bar-track">'
                        f'<div class="mini-bar-fill" style="width:{max(2.0, min(100.0, c_prob)):.1f}%;background-color:{c_color};"></div>'
                        f'</div>'
                        f'</div>'
                    )
                bars_html.append("</div>")
                st.markdown("".join(bars_html), unsafe_allow_html=True)

                st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
                st.button(
                    "Open Full Prediction Results",
                    type="secondary",
                    width="stretch",
                    on_click=navigate_to,
                    args=("Prediction Results",),
                )
            else:
                annual = float(monthly_charges) * 12.0
                ltv = float(monthly_charges) * int(tenure)
                st.markdown(
                    f'<div class="card-header">'
                    f'<div>'
                    f'<div class="card-title">Current Input Summary</div>'
                    f'<div class="card-subtitle">Click Predict Churn to calculate risk score</div>'
                    f'</div>'
                    f'<span class="badge badge-slate">Waiting</span>'
                    f'</div>'
                    f'<div class="kv-grid">'
                    f'<div class="kv-item"><div class="kv-key">Monthly Charges</div><div class="kv-val">{inr(monthly_charges)}</div></div>'
                    f'<div class="kv-item"><div class="kv-key">Tenure</div><div class="kv-val">{tenure} months</div></div>'
                    f'<div class="kv-item"><div class="kv-key">Contract Type</div><div class="kv-val">{html.escape(contract)}</div></div>'
                    f'<div class="kv-item"><div class="kv-key">Lifecycle Stage</div><div class="kv-val" style="font-size:0.88rem;">{html.escape(lifecycle_stage(tenure))}</div></div>'
                    f'<div class="kv-item"><div class="kv-key">Annualized Spend</div><div class="kv-val">{inr(annual)}</div></div>'
                    f'<div class="kv-item"><div class="kv-key">Cumulative Revenue</div><div class="kv-val">{inr(ltv)}</div></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# PAGE 3: Prediction Results
# ---------------------------------------------------------------------------
def render_results_page() -> None:
    st.markdown(
        '<div class="page-header">'
        '<h1 class="page-title">Prediction Results</h1>'
        '<p class="page-subtitle">'
        'Probability breakdown, contract comparison, tenure risk curve, and session history.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    latest = st.session_state["latest_prediction"]
    if latest is None:
        with st.container(border=True):
            st.markdown(
                '<div style="text-align:center;padding:1.8rem 1rem;">'
                '<div class="card-title" style="font-size:1.1rem;margin-bottom:0.35rem;">No prediction available yet</div>'
                '<p class="card-subtitle" style="max-width:460px;margin:0 auto 1rem auto;font-size:0.86rem;">'
                'Submit the form on Customer Churn Prediction or run the default sample '
                '(&#8377;70.70/mo, 2 months, Month-to-month).'
                '</p>'
                '</div>',
                unsafe_allow_html=True,
            )
            _, c2, _ = st.columns([1, 1.1, 1])
            with c2:
                if st.button("Score Default Sample", type="primary", width="stretch"):
                    run_prediction(70.70, 2, "Month-to-month")
                    st.rerun()
                st.button(
                    "Open Prediction Form",
                    type="secondary",
                    width="stretch",
                    on_click=navigate_to,
                    args=("Customer Churn Prediction",),
                )
        return

    prob = float(latest["probability"])
    retention_prob = round(100.0 - prob, 2)
    annual_rev = float(latest["monthly_charges"]) * 12.0
    expected_rev_at_risk = annual_rev * (prob / 100.0)
    t_info = risk_tier(prob)

    # Verdict row + ring gauge
    v_col, g_col = st.columns([1.7, 0.9], gap="medium")
    with v_col:
        st.markdown(
            f'<div class="verdict-panel {t_info["verdict_class"]}" style="height:100%;">'
            f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:0.45rem;">'
            f'<span class="badge {t_info["badge_class"]}">{html.escape(t_info["label"])}</span>'
            f'<span style="font-size:0.78rem;color:#64748b;">Scored at {html.escape(latest["timestamp"])}</span>'
            f'</div>'
            f'<div class="verdict-eyebrow">Returned Prediction</div>'
            f'<div class="verdict-title">{html.escape(latest["result"])}</div>'
            f'<p class="verdict-desc">{html.escape(t_info["summary"])}</p>'
            f'<div class="kv-grid-3" style="margin-top:0.95rem;">'
            f'<div class="kv-item"><div class="kv-key">Monthly Charges</div><div class="kv-val">{inr(latest["monthly_charges"])}</div></div>'
            f'<div class="kv-item"><div class="kv-key">Tenure</div><div class="kv-val">{latest["tenure"]} mo</div></div>'
            f'<div class="kv-item"><div class="kv-key">Contract</div><div class="kv-val" style="font-size:0.9rem;">{html.escape(latest["contract"])}</div></div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with g_col:
        with st.container(border=True):
            st.markdown(make_svg_gauge(prob, size=174, uid="res"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    # 3 crisp KPI cards
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(
            render_kpi_card(
                label="Churn Probability",
                value=f"{prob:.2f}%",
                badge=t_info["label"],
                subtitle="predict_churn() output",
                badge_class=t_info["badge_class"],
                accent_color=t_info["color"],
            ),
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            render_kpi_card(
                label="Retention Probability",
                value=f"{retention_prob:.2f}%",
                badge="Implied stay",
                subtitle="100% − churn probability",
                badge_class="badge-green",
                accent_color="#059669",
            ),
            unsafe_allow_html=True,
        )
    with r3:
        st.markdown(
            render_kpi_card(
                label="12-Mo Revenue at Risk",
                value=inr(expected_rev_at_risk),
                badge=f"of {inr(annual_rev)}",
                subtitle="annualized revenue",
                badge_class="badge-blue",
                accent_color="#2563eb",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    # What-If Contract Comparison + Tenure Trajectory
    c_left, c_right = st.columns(2, gap="medium")

    with c_left:
        with st.container(border=True):
            st.markdown(
                '<div class="card-header">'
                '<div>'
                '<div class="card-title">Contract What-If Comparison</div>'
                f'<div class="card-subtitle">Same profile ({inr(latest["monthly_charges"])}/mo, {latest["tenure"]} mo) across contracts</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            comp_df = simulate_contract_comparison(latest["monthly_charges"], latest["tenure"])
            comp_bars = (
                alt.Chart(comp_df)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=54)
                .encode(
                    x=alt.X("Contract:N", sort=CONTRACT_OPTIONS, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Probability:Q", title="Churn Probability (%)", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color(
                        "Contract:N",
                        scale=alt.Scale(
                            domain=CONTRACT_OPTIONS,
                            range=[CONTRACT_COLORS[c] for c in CONTRACT_OPTIONS],
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Contract:N", title="Contract"),
                        alt.Tooltip("Probability:Q", title="Churn Prob (%)", format=".2f"),
                        alt.Tooltip("Result:N", title="Verdict"),
                    ],
                )
            )
            comp_text = comp_bars.mark_text(dy=-9, color="#0f172a", fontWeight=600, fontSize=11.5).encode(
                text=alt.Text("Probability:Q", format=".2f")
            )
            st.altair_chart(
                configure_light_chart((comp_bars + comp_text).properties(height=255)),
                width="stretch",
                theme=None,
            )

    with c_right:
        with st.container(border=True):
            st.markdown(
                '<div class="card-header">'
                '<div>'
                '<div class="card-title">Tenure Risk Trajectory</div>'
                f'<div class="card-subtitle">{html.escape(latest["contract"])} · {inr(latest["monthly_charges"])}/mo across 1–72 months</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            curve_df = simulate_tenure_curve(latest["monthly_charges"], latest["contract"])
            area = (
                alt.Chart(curve_df)
                .mark_area(
                    line={"color": "#2563eb", "strokeWidth": 2.4},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[
                            alt.GradientStop(color="rgba(37, 99, 235, 0.20)", offset=0),
                            alt.GradientStop(color="rgba(37, 99, 235, 0.02)", offset=1),
                        ],
                        x1=1, x2=1, y1=0, y2=1,
                    ),
                )
                .encode(
                    x=alt.X("Tenure:Q", title="Tenure (months)", scale=alt.Scale(domain=[0, 72])),
                    y=alt.Y("Probability:Q", title="Churn Probability (%)", scale=alt.Scale(domain=[0, 100])),
                    tooltip=[
                        alt.Tooltip("Tenure:Q", title="Tenure (mo)"),
                        alt.Tooltip("Probability:Q", title="Churn Prob (%)", format=".2f"),
                        alt.Tooltip("Result:N", title="Verdict"),
                    ],
                )
            )
            marker_df = pd.DataFrame([{"Tenure": latest["tenure"], "Probability": prob}])
            marker = (
                alt.Chart(marker_df)
                .mark_point(filled=True, size=115, color=t_info["color"], stroke="#ffffff", strokeWidth=2)
                .encode(
                    x="Tenure:Q",
                    y="Probability:Q",
                    tooltip=[
                        alt.Tooltip("Tenure:Q", title="Current Tenure (mo)"),
                        alt.Tooltip("Probability:Q", title="Current Churn (%)", format=".2f"),
                    ],
                )
            )
            st.altair_chart(
                configure_light_chart((area + marker).properties(height=255)),
                width="stretch",
                theme=None,
            )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Recommendations + Session History
    rec_col, hist_col = st.columns([0.95, 1.3], gap="medium")

    with rec_col:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title" style="margin-bottom:0.15rem;">Retention Actions</div>'
                '<div class="card-subtitle" style="margin-bottom:0.75rem;">Based on current input profile and score</div>',
                unsafe_allow_html=True,
            )
            recs = retention_recommendations(
                latest["monthly_charges"], latest["tenure"], latest["contract"], prob
            )
            items_html = "".join(
                f'<div class="action-item" style="--bar-color:{r["color"]};">'
                f'<div class="action-title">{html.escape(r["title"])}</div>'
                f'<p class="action-body">{html.escape(r["body"])}</p>'
                f'</div>'
                for r in recs
            )
            st.markdown(items_html, unsafe_allow_html=True)

    with hist_col:
        with st.container(border=True):
            hist = st.session_state["prediction_history"]
            h1, h2 = st.columns([1.6, 0.9])
            with h1:
                st.markdown(
                    '<div class="card-title">Session Prediction History</div>'
                    f'<div class="card-subtitle">{len(hist)} evaluation(s) in this session</div>',
                    unsafe_allow_html=True,
                )
            with h2:
                hist_df = pd.DataFrame(hist).rename(
                    columns={
                        "timestamp": "Time",
                        "monthly_charges": "Monthly Charges",
                        "tenure": "Tenure",
                        "contract": "Contract",
                        "probability": "Probability (%)",
                        "risk_tier": "Risk Tier",
                        "result": "Prediction",
                    }
                )
                csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Export CSV",
                    data=csv_bytes,
                    file_name="churn_predictions_session.csv",
                    mime="text/csv",
                    width="stretch",
                )
            st.dataframe(
                hist_df[["Time", "Monthly Charges", "Tenure", "Contract", "Probability (%)", "Risk Tier"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "Monthly Charges": st.column_config.NumberColumn(format="₹%.2f"),
                    "Probability (%)": st.column_config.ProgressColumn(
                        min_value=0.0, max_value=100.0, format="%.2f%%"
                    ),
                },
            )


# ---------------------------------------------------------------------------
# PAGE 4: Customer Information
# ---------------------------------------------------------------------------
def render_customer_info_page() -> None:
    st.markdown(
        '<div class="page-header">'
        '<h1 class="page-title">Customer Information</h1>'
        '<p class="page-subtitle">'
        'Active customer summary, exact model feature encoding, and benchmark profiles.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    latest = st.session_state["latest_prediction"]
    active_mc = float(latest["monthly_charges"]) if latest else float(st.session_state["form_monthly_charges"])
    active_tenure = int(latest["tenure"]) if latest else int(st.session_state["form_tenure"])
    active_contract = str(latest["contract"]) if latest else str(st.session_state["form_contract"])
    meta = st.session_state["customer_meta"]

    annual_spend = active_mc * 12.0
    est_ltv = active_mc * active_tenure
    stage = lifecycle_stage(active_tenure)

    top_l, top_r = st.columns([1.3, 1.0], gap="medium")

    with top_l:
        with st.container(border=True):
            safe_name = html.escape(meta.get("name", "Customer Profile"))
            safe_id = html.escape(meta.get("customer_id", "TC-00000"))
            safe_region = html.escape(meta.get("region", "N/A"))
            safe_notes = html.escape(meta.get("notes", ""))
            initials = "".join([part[0] for part in meta.get("name", "CP").split()[:2]]).upper() or "CP"
            status_badge = (
                f'<span class="badge {risk_tier(latest["probability"])["badge_class"]}">'
                f'{html.escape(risk_tier(latest["probability"])["label"])} ({latest["probability"]:.2f}%)</span>'
                if latest
                else '<span class="badge badge-slate">Not Scored</span>'
            )

            st.markdown(
                f'<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:0.95rem;">'
                f'<div style="display:flex;align-items:center;gap:12px;">'
                f'<div style="width:44px;height:44px;border-radius:8px;background:#eff6ff;'
                f'border:1px solid #bfdbfe;display:flex;align-items:center;justify-content:center;'
                f'font-weight:700;font-size:0.95rem;color:#1d4ed8;">{html.escape(initials)}</div>'
                f'<div>'
                f'<div style="font-size:1.08rem;font-weight:700;color:#0f172a;">{safe_name}</div>'
                f'<div style="font-size:0.8rem;color:#64748b;">ID: {safe_id} · {safe_region}</div>'
                f'</div>'
                f'</div>'
                f'{status_badge}'
                f'</div>'
                f'<div class="kv-grid-3">'
                f'<div class="kv-item"><div class="kv-key">Monthly Charges</div><div class="kv-val">{inr(active_mc)}</div></div>'
                f'<div class="kv-item"><div class="kv-key">Tenure</div><div class="kv-val">{active_tenure} mo</div></div>'
                f'<div class="kv-item"><div class="kv-key">Contract Term</div><div class="kv-val">{html.escape(active_contract)}</div></div>'
                f'<div class="kv-item"><div class="kv-key">Lifecycle Stage</div><div class="kv-val" style="font-size:0.86rem;">{html.escape(stage)}</div></div>'
                f'<div class="kv-item"><div class="kv-key">Annualized Spend</div><div class="kv-val">{inr(annual_spend)}</div></div>'
                f'<div class="kv-item"><div class="kv-key">Cumulative Revenue</div><div class="kv-val">{inr(est_ltv)}</div></div>'
                f'</div>'
                f'<div class="info-note" style="margin-top:0.8rem;">Notes: {safe_notes}</div>',
                unsafe_allow_html=True,
            )

        with st.expander("Edit Display-Only Notes (not sent to ML model)", expanded=False):
            with st.form("edit_meta_form"):
                mc1, mc2 = st.columns(2)
                with mc1:
                    new_name = st.text_input("Display Name", value=meta.get("name", ""))
                    new_region = st.text_input("Region", value=meta.get("region", ""))
                with mc2:
                    new_id = st.text_input("Account ID", value=meta.get("customer_id", ""))
                new_notes = st.text_area("Notes", value=meta.get("notes", ""), height=68)
                if st.form_submit_button("Save Notes", type="secondary"):
                    st.session_state["customer_meta"] = {
                        "name": new_name.strip() or "Customer Profile",
                        "customer_id": new_id.strip() or "TC-00000",
                        "region": new_region.strip() or "Unassigned",
                        "notes": new_notes.strip(),
                    }
                    st.rerun()

    with top_r:
        with st.container(border=True):
            one_yr_flag = 1 if active_contract == "One year" else 0
            two_yr_flag = 1 if active_contract == "Two year" else 0
            st.markdown(
                '<div class="card-title">Model Feature Vector</div>'
                '<div class="card-subtitle" style="margin-bottom:0.7rem;">'
                'Encoded inside <code>backend.predict_churn()</code>'
                '</div>'
                '<div style="border:1px solid #e2e8f0;border-radius:6px;background:#f8fafc;">'
                f'<div class="vector-row"><span class="vector-key">"MonthlyCharges"</span><span class="vector-val">{active_mc:.2f}</span></div>'
                f'<div class="vector-row"><span class="vector-key">"tenure"</span><span class="vector-val">{active_tenure}</span></div>'
                f'<div class="vector-row"><span class="vector-key">"Contract_One year"</span><span class="vector-val">{one_yr_flag}</span></div>'
                f'<div class="vector-row"><span class="vector-key">"Contract_Two year"</span><span class="vector-val">{two_yr_flag}</span></div>'
                '</div>'
                '<div class="info-note" style="margin-top:0.75rem;">'
                '<code>Month-to-month</code> is the baseline when both contract flags are <code>0</code>.'
                '</div>',
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
            st.button(
                "Score This Profile",
                type="primary",
                width="stretch",
                on_click=score_and_open_results,
                args=(active_mc, active_tenure, active_contract),
            )

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    # Benchmark profiles table
    with st.container(border=True):
        st.markdown(
            '<div class="card-header">'
            '<div>'
            '<div class="card-title">Benchmark Customer Profiles</div>'
            '<div class="card-subtitle">Illustrative records scored live via <code>predict_churn()</code></div>'
            '</div>'
            '<span class="badge badge-blue">6 Records</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        bench_df = score_benchmark_profiles()
        st.dataframe(
            bench_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Monthly Charges": st.column_config.NumberColumn(format="₹%.2f"),
                "Churn Probability (%)": st.column_config.ProgressColumn(
                    min_value=0.0, max_value=100.0, format="%.2f%%"
                ),
            },
        )
        sel_l, sel_r = st.columns([2.3, 1.0])
        with sel_l:
            chosen_label = st.selectbox(
                "Select benchmark profile",
                options=bench_df["Profile"].tolist(),
                label_visibility="collapsed",
            )
        with sel_r:
            chosen_row = bench_df.loc[bench_df["Profile"] == chosen_label].iloc[0].to_dict()
            st.button(
                "Load & Score",
                type="primary",
                width="stretch",
                on_click=load_benchmark_and_predict,
                args=(chosen_row,),
            )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if active_page == "Overview Dashboard":
    render_overview_page()
elif active_page == "Customer Churn Prediction":
    render_prediction_page()
elif active_page == "Prediction Results":
    render_results_page()
elif active_page == "Customer Information":
    render_customer_info_page()
