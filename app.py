# app.py
# Streamlit MD-level dashboard for "ABU DHABI 2025.xlsx"
# Features:
# - Explore mode with togglable filters
# - Compare mode: 4 scenarios with different filter combinations + overlapped charts
# - Sales velocity (transactions/month, value/month, rolling averages)
# - Pricing KPIs (Mean PSF, Weighted PSF, Median PSF, Mode PSF, Avg Txn Price)
# - Reliability flags (n thresholds), outlier controls, exports

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

SQM_TO_SQFT = 10.763910416709722

# -----------------------------
# Config
# -----------------------------
st.set_page_config(
    page_title="Abu Dhabi Market Dashboard (Pricing + Velocity)",
    layout="wide",
    initial_sidebar_state="expanded"
)

# A reasonable default for "confidence"
MIN_N_OK = 30

# -----------------------------
# Helpers
# -----------------------------
def safe_mode_psf(s: pd.Series) -> float:
    """Mode is unstable for continuous variables. We stabilize by rounding to whole AED/SQFT."""
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return np.nan
    vc = s.round(0).value_counts()
    return float(vc.index[0]) if not vc.empty else np.nan

def kpi_pack(g: pd.DataFrame) -> Dict[str, Any]:
    """Compute KPIs exactly + add defensible metrics."""
    n = len(g)
    total_value = g["Property Sale Price (AED)"].sum()

    # User spec "Mean PSF Rate" (as defined by user): sum(price)/n (avg transaction price)
    avg_txn_price = total_value / n if n else np.nan

    mean_psf = g["Rate (AED per SQft)"].mean()
    median_psf = g["Rate (AED per SQft)"].median()
    mode_psf = safe_mode_psf(g["Rate (AED per SQft)"])

    total_area = g["Property Sold Area (SQFT)"].sum()
    weighted_psf = (total_value / total_area) if total_area else np.nan

    return {
        "Transactions (n)": n,
        "Total Value (AED)": total_value,
        "Avg Txn Price (AED)": avg_txn_price,   # your definition
        "Mean PSF (AED/SQFT)": mean_psf,
        "Weighted PSF (AED/SQFT)": weighted_psf,
        "Median PSF (AED/SQFT)": median_psf,
        "Mode PSF (AED/SQFT)": mode_psf,
        "Avg Area (SQFT)": g["Property Sold Area (SQFT)"].mean(),
        "P10 PSF": g["Rate (AED per SQft)"].quantile(0.10),
        "P90 PSF": g["Rate (AED per SQft)"].quantile(0.90),
        "IQR PSF": g["Rate (AED per SQft)"].quantile(0.75) - g["Rate (AED per SQft)"].quantile(0.25),
    }

def fmt_aed(x):
    return "—" if pd.isna(x) else f"{x:,.0f}"

def fmt_psf(x):
    return "—" if pd.isna(x) else f"{x:,.0f}"

def fmt_n(x):
    return "—" if pd.isna(x) else f"{x:,.0f}"

def make_area_band(series_sqft: pd.Series) -> pd.Categorical:
    bins = [0, 500, 750, 1000, 1250, 1500, 2000, 3000, 5000, 1e12]
    labels = ["<500", "500–749", "750–999", "1000–1249", "1250–1499",
              "1500–1999", "2000–2999", "3000–4999", "5000+"]
    return pd.cut(series_sqft, bins=bins, labels=labels, right=False)

def apply_filters(df: pd.DataFrame, f: Dict[str, Any]) -> pd.DataFrame:
    out = df.copy()

    # Multi-select filters
    for col in ["Property Type", "Property Layout", "District", "Community", "Developer", "Project Name", "Sale Sequence"]:
        vals = f.get(col)
        if vals and "ALL" not in vals:
            out = out[out[col].isin(vals)]

    # Area band
    band_vals = f.get("Area Band (SQFT)")
    if band_vals and "ALL" not in band_vals:
        out = out[out["Area Band (SQFT)"].isin(band_vals)]

    # Date range
    d1, d2 = f.get("Date Range", (None, None))
    if d1 is not None and d2 is not None:
        out = out[(out["Sale Application Date"] >= pd.to_datetime(d1)) & (out["Sale Application Date"] <= pd.to_datetime(d2))]

    # PSF range
    psf_min, psf_max = f.get("PSF Range", (None, None))
    if psf_min is not None and psf_max is not None:
        out = out[(out["Rate (AED per SQft)"] >= psf_min) & (out["Rate (AED per SQft)"] <= psf_max)]

    # Outlier cap for visuals only (optional)
    cap_pctl = f.get("Visual Cap Percentile", None)
    if cap_pctl is not None:
        cap_val = out["Rate (AED per SQft)"].quantile(cap_pctl)
        out = out.assign(_PSF_VIS=np.minimum(out["Rate (AED per SQft)"], cap_val))
    else:
        out = out.assign(_PSF_VIS=out["Rate (AED per SQft)"])

    return out

def monthly_velocity(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Month", "Transactions", "Value", "AvgPSF", "WeightedPSF"])
    m = df.copy()
    m["Month"] = m["Sale Application Date"].dt.to_period("M").dt.to_timestamp()
    g = m.groupby("Month", as_index=False)
    out = g.agg(
        Transactions=("Property Sale Price (AED)", "size"),
        Value=("Property Sale Price (AED)", "sum"),
        AvgPSF=("Rate (AED per SQft)", "mean"),
        TotalArea=("Property Sold Area (SQFT)", "sum"),
    )
    out["WeightedPSF"] = out["Value"] / out["TotalArea"]
    out = out.drop(columns=["TotalArea"]).sort_values("Month")
    out["Txns_Rolling_3M"] = out["Transactions"].rolling(3).mean()
    out["Txns_Rolling_6M"] = out["Transactions"].rolling(6).mean()
    out["Value_Rolling_3M"] = out["Value"].rolling(3).mean()
    out["Value_Rolling_6M"] = out["Value"].rolling(6).mean()
    return out

def leaderboard_projects(df: pd.DataFrame, min_n: int = MIN_N_OK) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Top projects by transactions and by median PSF (with n threshold)."""
    if df.empty:
        empty = pd.DataFrame(columns=["Project Name", "Transactions (n)", "Total Value (AED)", "Median PSF (AED/SQFT)", "Weighted PSF (AED/SQFT)"])
        return empty, empty

    grp = df.groupby("Project Name", as_index=False).apply(lambda g: pd.Series(kpi_pack(g))).reset_index(drop=True)
    top_txn = grp.sort_values(["Transactions (n)", "Total Value (AED)"], ascending=[False, False]).head(20)

    grp_ok = grp[grp["Transactions (n)"] >= min_n].copy()
    top_psf = grp_ok.sort_values(["Median PSF (AED/SQFT)", "Transactions (n)"], ascending=[False, False]).head(20)
    return top_txn, top_psf

def reliability_badge(n: int) -> str:
    if pd.isna(n):
        return "UNKNOWN"
    if n < MIN_N_OK:
        return f"LOW (n<{MIN_N_OK})"
    if n < 100:
        return "OK (n<100)"
    return "STRONG"

# -----------------------------
# Data Load
# -----------------------------
@st.cache_data(show_spinner=True)
def load_data(uploaded=None, path=None) -> pd.DataFrame:
    if uploaded is not None:
        df = pd.read_excel(uploaded, sheet_name=0)
    elif path is not None:
        df = pd.read_excel(path, sheet_name=0)
    else:
        raise ValueError("No data source provided.")

    # Standardize + types
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Parse dates
    df["Sale Application Date"] = pd.to_datetime(df["Sale Application Date"], errors="coerce")

    # Numeric coercions
    for c in ["Property Sold Area (SQM)", "Land Plot Ground Area (SQM)", "Property Sale Price (AED)", "Property Sold Share", "Rate (AED per SQM)"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Derived sqft + psf
    df["Property Sold Area (SQFT)"] = df["Property Sold Area (SQM)"] * SQM_TO_SQFT
    df["Rate (AED per SQft)"] = df["Rate (AED per SQM)"] / SQM_TO_SQFT

    # Trim text columns
    for c in ["Property Type", "Property Layout", "District", "Community", "Project Name", "Sale Sequence", "Developer", "Sale Application Type"]:
        df[c] = df[c].astype(str).str.strip()

    # Area band
    df["Area Band (SQFT)"] = make_area_band(df["Property Sold Area (SQFT)"])

    # Pricing validity (keep a flag; we’ll filter for analytics)
    df["__valid_pricing__"] = (
        df["Property Sale Price (AED)"].notna() & (df["Property Sale Price (AED)"] > 0) &
        df["Rate (AED per SQft)"].notna() & (df["Rate (AED per SQft)"] > 0) &
        df["Property Sold Area (SQFT)"].notna() & (df["Property Sold Area (SQFT)"] > 0) &
        df["Sale Application Date"].notna()
    )

    return df

# -----------------------------
# Sidebar: Data source
# -----------------------------
st.sidebar.title("Data Source")
uploaded = st.sidebar.file_uploader("Upload ABU DHABI 2025.xlsx", type=["xlsx"])
use_demo_path = st.sidebar.checkbox("Use local path (if running where file exists)", value=False)

path = None
if use_demo_path:
    path = st.sidebar.text_input("Local path to Excel", value="ABU DHABI 2025.xlsx")

if uploaded is None and not (use_demo_path and path):
    st.info("Upload your Excel file to begin (ABU DHABI 2025.xlsx).")
    st.stop()

df_raw = load_data(uploaded=uploaded, path=path)

# Filter to valid pricing rows for analytics
df = df_raw[df_raw["__valid_pricing__"]].copy()

# -----------------------------
# Top Header
# -----------------------------
st.title("Abu Dhabi Market Intelligence Dashboard")
st.caption("Pricing + Sales Velocity + Competitor View (Developer/Project/District) | Built from your dataset")

# -----------------------------
# High-level dataset health
# -----------------------------
with st.expander("Dataset Health & Coverage (click to expand)", expanded=True):
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Rows (raw)", f"{len(df_raw):,}")
    c2.metric("Rows (valid pricing)", f"{len(df):,}")
    c3.metric("Projects", f"{df['Project Name'].nunique():,}")
    c4.metric("Communities", f"{df['Community'].nunique():,}")
    c5.metric("Developers", f"{df['Developer'].nunique():,}")
    c6.metric("Districts", f"{df['District'].nunique():,}")

    st.write(
        f"- **Primary vs Secondary:** "
        f"{(df['Sale Sequence'].str.lower()=='primary').sum():,} Primary | "
        f"{(df['Sale Sequence'].str.lower()=='secondary').sum():,} Secondary"
    )
    st.write(
        "- **Reliability rule-of-thumb:** any slice with **n < 30** is flagged **LOW confidence** "
        "and should not be used for strong conclusions."
    )

# -----------------------------
# Global filter options (shared lists)
# -----------------------------
def options_with_all(series: pd.Series) -> List[str]:
    vals = sorted([v for v in series.dropna().unique().tolist() if v != "nan"])
    return ["ALL"] + vals

OPT_TYPE = options_with_all(df["Property Type"])
OPT_LAYOUT = options_with_all(df["Property Layout"])
OPT_DIST = options_with_all(df["District"])
OPT_COMM = options_with_all(df["Community"])
OPT_DEV = options_with_all(df["Developer"])
OPT_PROJ = options_with_all(df["Project Name"])
OPT_SEQ = options_with_all(df["Sale Sequence"])
OPT_BAND = ["ALL"] + [str(x) for x in df["Area Band (SQFT)"].cat.categories.tolist()]

date_min = df["Sale Application Date"].min()
date_max = df["Sale Application Date"].max()
psf_min_global = float(df["Rate (AED per SQft)"].quantile(0.01))
psf_max_global = float(df["Rate (AED per SQft)"].quantile(0.99))

# -----------------------------
# Modes
# -----------------------------
mode = st.sidebar.radio("Mode", ["Explore (1 scenario)", "Compare (up to 4 scenarios)"])

# -----------------------------
# Scenario builder UI
# -----------------------------
def scenario_controls(title: str, key_prefix: str) -> Dict[str, Any]:
    st.subheader(title)

    colA, colB = st.columns(2)
    with colA:
        f_type = st.multiselect("Property Type", OPT_TYPE, default=["ALL"], key=f"{key_prefix}_type")
        f_layout = st.multiselect("Layout (BHK)", OPT_LAYOUT, default=["ALL"], key=f"{key_prefix}_layout")
        f_dist = st.multiselect("District", OPT_DIST, default=["ALL"], key=f"{key_prefix}_dist")
        f_dev = st.multiselect("Developer", OPT_DEV, default=["ALL"], key=f"{key_prefix}_dev")
    with colB:
        f_comm = st.multiselect("Community", OPT_COMM, default=["ALL"], key=f"{key_prefix}_comm")
        f_proj = st.multiselect("Project Name", OPT_PROJ, default=["ALL"], key=f"{key_prefix}_proj")
        f_seq = st.multiselect("Sale Sequence", OPT_SEQ, default=["ALL"], key=f"{key_prefix}_seq")
        f_band = st.multiselect("Area Band (SQFT)", OPT_BAND, default=["ALL"], key=f"{key_prefix}_band")

    d1, d2 = st.date_input("Date Range", value=(date_min.date(), date_max.date()), key=f"{key_prefix}_date")
    psf_min, psf_max = st.slider(
        "PSF Range (AED/SQFT) (for filtering)",
        min_value=float(df["Rate (AED per SQft)"].min()),
        max_value=float(df["Rate (AED per SQft)"].max()),
        value=(float(psf_min_global), float(psf_max_global)),
        key=f"{key_prefix}_psf"
    )

    cap = st.selectbox(
        "Visual cap for PSF distribution charts (keeps charts readable; does NOT change KPIs unless you choose to filter PSF range)",
        options=[None, 0.995, 0.99, 0.98],
        format_func=lambda x: "No cap" if x is None else f"Cap at P{int(x*1000)/10:.1f}",
        key=f"{key_prefix}_cap"
    )

    return {
        "Property Type": f_type,
        "Property Layout": f_layout,
        "District": f_dist,
        "Developer": f_dev,
        "Community": f_comm,
        "Project Name": f_proj,
        "Sale Sequence": f_seq,
        "Area Band (SQFT)": f_band,
        "Date Range": (d1, d2),
        "PSF Range": (psf_min, psf_max),
        "Visual Cap Percentile": cap
    }

# -----------------------------
# Explore mode
# -----------------------------
if mode == "Explore (1 scenario)":
    st.sidebar.markdown("---")
    st.sidebar.write("### Explore Filters")

    # Put controls in sidebar (compact)
    f = {
        "Property Type": st.sidebar.multiselect("Property Type", OPT_TYPE, default=["ALL"]),
        "Property Layout": st.sidebar.multiselect("Layout (BHK)", OPT_LAYOUT, default=["ALL"]),
        "District": st.sidebar.multiselect("District", OPT_DIST, default=["ALL"]),
        "Developer": st.sidebar.multiselect("Developer", OPT_DEV, default=["ALL"]),
        "Community": st.sidebar.multiselect("Community", OPT_COMM, default=["ALL"]),
        "Project Name": st.sidebar.multiselect("Project Name", OPT_PROJ, default=["ALL"]),
        "Sale Sequence": st.sidebar.multiselect("Sale Sequence", OPT_SEQ, default=["ALL"]),
        "Area Band (SQFT)": st.sidebar.multiselect("Area Band (SQFT)", OPT_BAND, default=["ALL"]),
        "Date Range": st.sidebar.date_input("Date Range", value=(date_min.date(), date_max.date())),
        "PSF Range": st.sidebar.slider(
            "PSF Range (AED/SQFT)",
            min_value=float(df["Rate (AED per SQft)"].min()),
            max_value=float(df["Rate (AED per SQft)"].max()),
            value=(float(psf_min_global), float(psf_max_global))
        ),
        "Visual Cap Percentile": st.sidebar.selectbox(
            "Visual cap for PSF charts",
            options=[None, 0.995, 0.99, 0.98],
            format_func=lambda x: "No cap" if x is None else f"Cap at P{int(x*1000)/10:.1f}",
        )
    }

    dff = apply_filters(df, f)
    kpi = kpi_pack(dff)

    # KPI row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Transactions (n)", fmt_n(kpi["Transactions (n)"]))
    c2.metric("Total Value (AED)", fmt_aed(kpi["Total Value (AED)"]))
    c3.metric("Median PSF", fmt_psf(kpi["Median PSF (AED/SQFT)"]))
    c4.metric("Weighted PSF", fmt_psf(kpi["Weighted PSF (AED/SQFT)"]))
    c5.metric("Mean PSF", fmt_psf(kpi["Mean PSF (AED/SQFT)"]))
    c6.metric("Confidence", reliability_badge(kpi["Transactions (n)"]))

    st.markdown("#### Sales Velocity (Monthly)")
    vel = monthly_velocity(dff)

    left, right = st.columns(2)
    with left:
        if not vel.empty:
            fig = px.line(vel, x="Month", y=["Transactions", "Txns_Rolling_3M", "Txns_Rolling_6M"], markers=False)
            fig.update_layout(legend_title_text="Velocity", height=380)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No data after filters.")

    with right:
        if not vel.empty:
            fig = px.line(vel, x="Month", y=["Value", "Value_Rolling_3M", "Value_Rolling_6M"])
            fig.update_layout(legend_title_text="Value Velocity", height=380)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Pricing Distributions & Mix")
    c1, c2 = st.columns(2)
    with c1:
        if not dff.empty:
            fig = px.histogram(dff, x="_PSF_VIS", color="District", nbins=60)
            fig.update_layout(height=380, title="PSF Distribution (visual cap optional)")
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        if not dff.empty:
            fig = px.box(dff, x="District", y="_PSF_VIS", points=False)
            fig.update_layout(height=380, title="PSF Spread by District (visual)")
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Competitor Lens (Developer / Project)")
    t1, t2 = st.columns(2)

    by_dev = dff.groupby("Developer", as_index=False).apply(lambda g: pd.Series(kpi_pack(g))).reset_index(drop=True)
    by_dev = by_dev.sort_values("Transactions (n)", ascending=False)

    with t1:
        fig = px.bar(by_dev, x="Developer", y="Transactions (n)", title="Transactions by Developer")
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)
    with t2:
        fig = px.bar(by_dev, x="Developer", y="Median PSF (AED/SQFT)", title="Median PSF by Developer")
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

    top_txn, top_psf = leaderboard_projects(dff, min_n=MIN_N_OK)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Top Projects by Transactions**")
        st.dataframe(
            top_txn[["Project Name", "Transactions (n)", "Total Value (AED)", "Median PSF (AED/SQFT)", "Weighted PSF (AED/SQFT)"]],
            use_container_width=True,
            height=420
        )
    with c2:
        st.markdown(f"**Top Projects by Median PSF (n ≥ {MIN_N_OK})**")
        st.dataframe(
            top_psf[["Project Name", "Transactions (n)", "Total Value (AED)", "Median PSF (AED/SQFT)", "Weighted PSF (AED/SQFT)"]],
            use_container_width=True,
            height=420
        )

    st.markdown("#### Export")
    export_cols = [
        "Property Type","Sale Application Date","Property Sold Area (SQM)","Property Sold Area (SQFT)","Property Layout",
        "District","Community","Project Name","Developer","Sale Sequence",
        "Property Sale Price (AED)","Rate (AED per SQM)","Rate (AED per SQft)"
    ]
    csv = dff[export_cols].to_csv(index=False).encode("utf-8")
    st.download_button("Download filtered data (CSV)", data=csv, file_name="abu_dhabi_filtered.csv", mime="text/csv")

# -----------------------------
# Compare mode (4 scenarios)
# -----------------------------
else:
    st.markdown("### Compare Mode: Build up to 4 scenarios, then overlap charts")
    st.info("Tip: Create 4 different filter combinations (e.g., Saadiyat vs Yas vs Fahid vs Hudayriyat) and press Compare.")

    # Layout: 4 scenario panels
    s1, s2 = st.columns(2)
    s3, s4 = st.columns(2)

    with s1:
        f1 = scenario_controls("Scenario A", "A")
    with s2:
        f2 = scenario_controls("Scenario B", "B")
    with s3:
        f3 = scenario_controls("Scenario C", "C")
    with s4:
        f4 = scenario_controls("Scenario D", "D")

    compare = st.button("COMPARE (lock scenarios + update charts)", type="primary")

    # If user hasn’t clicked, still compute live (no need to “wait”)
    filters = [("A", f1), ("B", f2), ("C", f3), ("D", f4)]

    scen_data = []
    for label, flt in filters:
        dff = apply_filters(df, flt)
        kpi = kpi_pack(dff)
        scen_data.append((label, dff, kpi))

    # KPI cards row
    st.markdown("#### Scenario KPI Summary (side-by-side)")
    cols = st.columns(4)
    for col, (label, dff, kpi) in zip(cols, scen_data):
        with col:
            st.subheader(f"Scenario {label}")
            st.metric("Transactions (n)", fmt_n(kpi["Transactions (n)"]))
            st.metric("Total Value (AED)", fmt_aed(kpi["Total Value (AED)"]))
            st.metric("Median PSF", fmt_psf(kpi["Median PSF (AED/SQFT)"]))
            st.metric("Weighted PSF", fmt_psf(kpi["Weighted PSF (AED/SQFT)"]))
            st.metric("Mean PSF", fmt_psf(kpi["Mean PSF (AED/SQFT)"]))
            st.metric("Confidence", reliability_badge(kpi["Transactions (n)"]))

    # Overlapped velocity
    st.markdown("#### Sales Velocity Comparison (Overlapped)")
    vel_frames = []
    for label, dff, _kpi in scen_data:
        v = monthly_velocity(dff)
        if not v.empty:
            v["Scenario"] = label
            vel_frames.append(v)

    if vel_frames:
        vel_all = pd.concat(vel_frames, ignore_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.line(vel_all, x="Month", y="Transactions", color="Scenario")
            fig.update_layout(height=380, title="Transactions per Month (Overlapped)")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = px.line(vel_all, x="Month", y="Value", color="Scenario")
            fig.update_layout(height=380, title="Value per Month (AED) (Overlapped)")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No velocity data available (check date parsing / filters).")

    st.markdown("#### Pricing Comparison (Overlapped Distributions + Trend)")
    # Overlapped histograms: make a long frame
    dist_frames = []
    for label, dff, _kpi in scen_data:
        if not dff.empty:
            temp = dff[["_PSF_VIS", "Sale Application Date"]].copy()
            temp["Scenario"] = label
            dist_frames.append(temp)

    if dist_frames:
        dist_all = pd.concat(dist_frames, ignore_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(dist_all, x="_PSF_VIS", color="Scenario", nbins=60, opacity=0.55)
            fig.update_layout(height=380, title="PSF Distribution (Overlapped, visual cap may apply)")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            # Monthly median PSF trend per scenario
            trend_frames = []
            for label, dff, _kpi in scen_data:
                if not dff.empty:
                    tmp = dff.copy()
                    tmp["Month"] = tmp["Sale Application Date"].dt.to_period("M").dt.to_timestamp()
                    tr = tmp.groupby("Month", as_index=False)["Rate (AED per SQft)"].median()
                    tr["Scenario"] = label
                    trend_frames.append(tr)
            if trend_frames:
                tr_all = pd.concat(trend_frames, ignore_index=True)
                fig = px.line(tr_all, x="Month", y="Rate (AED per SQft)", color="Scenario")
                fig.update_layout(height=380, title="Monthly Median PSF Trend (Overlapped)")
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No distribution data available for the selected scenarios.")

    st.markdown("#### Competitor / Project Comparison")
    # Bubble scatter per scenario: median PSF vs transactions (size = value)
    bubble_frames = []
    for label, dff, _kpi in scen_data:
        if not dff.empty:
            grp = dff.groupby("Project Name", as_index=False).apply(lambda g: pd.Series(kpi_pack(g))).reset_index(drop=True)
            grp["Scenario"] = label
            bubble_frames.append(grp)

    if bubble_frames:
        bub = pd.concat(bubble_frames, ignore_index=True)
        bub = bub[bub["Transactions (n)"] >= 10]  # mild threshold to reduce clutter

        fig = px.scatter(
            bub,
            x="Median PSF (AED/SQFT)",
            y="Transactions (n)",
            size="Total Value (AED)",
            color="Scenario",
            hover_name="Project Name",
            title="Project Positioning: Median PSF vs Transactions (bubble size = Total Value)",
        )
        fig.update_layout(height=520)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Exports (Scenario Outputs)")
    exp_cols = [
        "Property Type","Sale Application Date","Property Sold Area (SQM)","Property Sold Area (SQFT)","Property Layout",
        "District","Community","Project Name","Developer","Sale Sequence",
        "Property Sale Price (AED)","Rate (AED per SQM)","Rate (AED per SQft)"
    ]

    colA, colB, colC, colD = st.columns(4)
    for col, (label, dff, _kpi) in zip([colA, colB, colC, colD], scen_data):
        with col:
            csv = dff[exp_cols].to_csv(index=False).encode("utf-8") if not dff.empty else b""
            st.download_button(
                f"Download Scenario {label} (CSV)",
                data=csv,
                file_name=f"abu_dhabi_scenario_{label}.csv",
                mime="text/csv",
                disabled=dff.empty
            )

# -----------------------------
# Footer: metric definitions (MD-proofing)
# -----------------------------
with st.expander("Metric Definitions", expanded=False):
    st.markdown(
        f"""
**Your requested metrics**
- **Avg/Mean (your spec)** = SUM(**Property Sale Price (AED)**) / COUNT(Transactions)  
  *This is an average transaction price, not PSF. Kept exactly because you asked for it.*

- **Median PSF** = MEDIAN(**Rate (AED per SQft)**)

- **Mode PSF** = MODE(**Rate (AED per SQft)**)  
  *Implemented as most frequent PSF after rounding to whole AED/SQFT for stability.*

**Defensible market metrics (recommended)**
- **Mean PSF** = Average of **Rate (AED per SQft)**
- **Weighted PSF** = SUM(**Property Sale Price (AED)**) / SUM(**Property Sold Area (SQFT)**)  
  *Best for market benchmarking because it weights by size and value.*

**Reliability**
- **LOW confidence:** n < {MIN_N_OK}
- Use P10/P90/IQR to detect dispersion (wide spreads → inconsistent pricing / mixed product / noisy sample).
"""
    )
