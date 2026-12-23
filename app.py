import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="UAC Care Pipeline & Placement Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 HHS Unaccompanied Children: Care Pipeline & Placement Dashboard")
st.caption(
    "Analytical decision-support tool tracking movement from **CBP Custody** → **HHS Care** → **Sponsor Placement**. "
    "All thresholds shown are **configurable analytical benchmarks** (not official government SLAs)."
)

# --- DATA LOADING & RIGOROUS VALIDATION ---
@st.cache_data
def load_and_audit_data(file_source):
    raw_df = pd.read_csv(file_source)
    df = raw_df.copy()

    df.columns = [
        "Date",
        "Daily_Intake",       # Apprehended & placed in CBP custody
        "CBP_Custody",        # Active CBP care load
        "Transfers_to_HHS",   # Transferred out of CBP custody
        "HHS_Care",           # Active HHS care load
        "Discharges"          # Discharged from HHS care to sponsors
    ]

    audit = {"raw_rows": len(df)}

    # 1. Date Validation
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    audit["invalid_dates"] = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"])

    # 2. Duplicate Date Check
    audit["duplicate_dates"] = int(df["Date"].duplicated().sum())
    df = df.drop_duplicates(subset=["Date"], keep="first")
    df = df.sort_values("Date").reset_index(drop=True)

    # 3. Missing Calendar Days
    full_range = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
    audit["missing_calendar_days"] = int(len(full_range) - len(df))

    # 4. Numeric Cleaning & Negative Value Check
    num_cols = ["Daily_Intake", "CBP_Custody", "Transfers_to_HHS", "HHS_Care", "Discharges"]
    neg_count, missing_num = 0, 0
    for col in num_cols:
        df[col] = df[col].astype(str).str.replace(",", "").str.strip()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        missing_num += int(df[col].isna().sum())
        neg_count += int((df[col] < 0).sum())
        df[col] = df[col].fillna(0).clip(lower=0)

    audit["missing_numeric_cells"] = missing_num
    audit["negative_values_clipped"] = neg_count

    # 5. Logical Anomaly Check
    audit["transfers_gt_cbp"] = int((df["Transfers_to_HHS"] > df["CBP_Custody"]).sum())
    audit["discharges_gt_hhs"] = int((df["Discharges"] > df["HHS_Care"]).sum())

    # 6. Core KPI Calculations
    df["Transfer_Efficiency_Ratio"] = np.where(df["CBP_Custody"] > 0, df["Transfers_to_HHS"] / df["CBP_Custody"], 0)
    df["Discharge_Effectiveness"] = np.where(df["HHS_Care"] > 0, df["Discharges"] / df["HHS_Care"], 0)
    df["Pipeline_Throughput"] = np.where(df["Daily_Intake"] > 0, df["Discharges"] / df["Daily_Intake"], 0)
    df["Daily_Backlog_Change"] = df["Daily_Intake"] - df["Discharges"]
    df["Cumulative_Backlog"] = df["Daily_Backlog_Change"].cumsum()

    # Temporal Columns
    df["Day_Name"] = df["Date"].dt.day_name()
    df["Day_Type"] = np.where(df["Date"].dt.dayofweek >= 5, "Weekend", "Weekday")
    df["Month_Year"] = df["Date"].dt.to_period("M").astype(str)

    # 7. Statistical Outlier Detection (IQR Method)
    for col in ["Daily_Intake", "Discharges"]:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        df[f"{col}_Outlier"] = (df[col] < lower) | (df[col] > upper)

    audit["intake_outliers"] = int(df["Daily_Intake_Outlier"].sum())
    audit["discharge_outliers"] = int(df["Discharges_Outlier"].sum())
    audit["clean_rows"] = len(df)

    return df, audit

DATA_PATH = "HHS_Unaccompanied_Alien_Children_Program.csv"

try:
    df, audit = load_and_audit_data(DATA_PATH)
except FileNotFoundError:
    st.sidebar.warning("⚠️ Default CSV not found. Please upload the dataset.")
    uploaded_file = st.sidebar.file_uploader("Upload HHS CSV", type=["csv"])
    if uploaded_file is not None:
        df, audit = load_and_audit_data(uploaded_file)
    else:
        st.info("Place `HHS_Unaccompanied_Alien_Children_Program.csv` in this folder or upload it in the sidebar.")
        st.stop()

# --- SIDEBAR CONTROLS ---
st.sidebar.header("🎛️ Dashboard Controls")
min_date, max_date = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.date_input("Select Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

if len(date_range) == 2:
    start_date, end_date = date_range
    filtered_df = df[(df["Date"].dt.date >= start_date) & (df["Date"].dt.date <= end_date)].copy()
else:
    filtered_df = df.copy()

if filtered_df.empty:
    st.error("No data available for the selected date range.")
    st.stop()

view_mode = st.sidebar.radio("Metric Display Mode", ["Ratio / Percentage (%)", "Raw Volume (Children)"])

st.sidebar.subheader("🚨 Configurable Benchmarks")
st.sidebar.caption("Analytical benchmarks — not official government SLAs.")
transfer_thresh = st.sidebar.slider("Min Transfer Efficiency Benchmark (%)", 10, 100, 50) / 100
backlog_thresh = st.sidebar.slider("Max Daily Backlog Spike Benchmark", 5, 100, 20)

# --- PRE-CALCULATE SUMMARY METRICS ---
avg_transfer_eff = filtered_df["Transfer_Efficiency_Ratio"].mean()
weighted_transfer_eff = (
    filtered_df["Transfers_to_HHS"].sum() / filtered_df["CBP_Custody"].sum()
    if filtered_df["CBP_Custody"].sum() > 0 else 0
)
avg_discharge_eff = filtered_df["Discharge_Effectiveness"].mean()
weighted_discharge_eff = (
    filtered_df["Discharges"].sum() / filtered_df["HHS_Care"].sum()
    if filtered_df["HHS_Care"].sum() > 0 else 0
)
avg_throughput = filtered_df["Pipeline_Throughput"].mean()
net_backlog = filtered_df["Daily_Backlog_Change"].sum()
discharge_mean = filtered_df["Discharges"].mean()
discharge_std = filtered_df["Discharges"].std()
discharge_cv = (discharge_std / discharge_mean) * 100 if discharge_mean > 0 else 0
stagnation_thresh = filtered_df["Discharges"].quantile(0.25)
stagnation_days = int((filtered_df["Discharges"] < stagnation_thresh).sum())

# --- TABS ---
tab_overview, tab_stats, tab_recs, tab_audit = st.tabs([
    "📈 Pipeline & KPIs",
    "📊 Temporal & Statistical Tests",
    "💡 Recommendations",
    "🔍 Data Quality & Audit"
])

# ================= TAB 1: PIPELINE & KPIs =================
with tab_overview:
    # Alert Banners
    a1, a2 = st.columns(2)
    with a1:
        if weighted_transfer_eff < transfer_thresh:
            st.error(f"🚨 **Transfer Bottleneck:** Volume-weighted Transfer Efficiency ({weighted_transfer_eff:.1%}) is below the {transfer_thresh:.0%} analytical benchmark.")
        else:
            st.success(f"✅ **Transfer Flow Healthy:** Volume-weighted Transfer Efficiency ({weighted_transfer_eff:.1%}) meets the {transfer_thresh:.0%} benchmark.")
    with a2:
        max_spike = filtered_df["Daily_Backlog_Change"].max()
        if max_spike > backlog_thresh:
            st.warning(f"⚠️ **Backlog Spike:** Peak daily backlog added **{max_spike:.0f} children** (above {backlog_thresh} benchmark).")
        else:
            st.success(f"✅ **Backlog Stable:** Peak daily increase ({max_spike:.0f}) is within the {backlog_thresh} benchmark.")

    st.subheader("Key Transition Performance Indicators (KPIs)")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Transfer Efficiency", f"{weighted_transfer_eff:.1%}", f"Daily Avg: {avg_transfer_eff:.1%}", help="Volume-weighted: Total Transfers ÷ Total CBP Custody")
    k2.metric("Discharge Effectiveness", f"{weighted_discharge_eff:.1%}", f"Daily Avg: {avg_discharge_eff:.1%}", help="Volume-weighted: Total Discharges ÷ Total HHS Care")
    k3.metric("Pipeline Throughput", f"{avg_throughput:.1%}", help="Avg (Discharges ÷ Daily Intake). >100% shrinks backlog.")
    k4.metric("Net Backlog Change", f"{net_backlog:+.0f}", help="Total Intake − Total Discharges")
    k5.metric("Outcome Stability (CV)", f"{discharge_cv:.1f}%", f"Std Dev: {discharge_std:.1f}", help="Coefficient of Variation (lower = more predictable placements)")

    st.markdown("---")
    if view_mode == "Ratio / Percentage (%)":
        fig_eff = go.Figure()
        fig_eff.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["Transfer_Efficiency_Ratio"] * 100, mode="lines+markers", name="Transfer Efficiency (%)"))
        fig_eff.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["Discharge_Effectiveness"] * 100, mode="lines", name="Discharge Effectiveness (%)"))
        fig_eff.add_hline(y=transfer_thresh * 100, line_dash="dash", line_color="red", annotation_text="Analytical Benchmark")
        fig_eff.update_layout(title="Transition Efficiency Ratios Over Time (%)", yaxis_title="Percentage (%)", hovermode="x unified")
        st.plotly_chart(fig_eff, use_container_width=True)
    else:
        fig_flow = go.Figure()
        fig_flow.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["Daily_Intake"], mode="lines", name="Daily Intake (CBP)"))
        fig_flow.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["Transfers_to_HHS"], mode="lines", name="Transfers to HHS"))
        fig_flow.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["Discharges"], mode="lines", name="Discharges (Sponsor)"))
        fig_flow.update_layout(title="Daily Volume Across the Care Pipeline", yaxis_title="Children", hovermode="x unified")
        st.plotly_chart(fig_flow, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        filtered_df["Backlog_Status"] = np.where(filtered_df["Daily_Backlog_Change"] > 0, "Backlog Grew", "Backlog Shrank")
        fig_b = px.bar(
            filtered_df, x="Date", y="Daily_Backlog_Change", color="Backlog_Status",
            color_discrete_map={"Backlog Grew": "#E74C3C", "Backlog Shrank": "#2ECC71"},
            title="Daily Backlog Change (Intake − Discharges)"
        )
        fig_b.add_hline(y=0, line_color="black", line_width=1)
        st.plotly_chart(fig_b, use_container_width=True)
    with c2:
        fig_cum = px.area(
            filtered_df, x="Date", y="Cumulative_Backlog",
            title="Cumulative Net Backlog Over Selected Period",
            color_discrete_sequence=["#E67E22"]
        )
        st.plotly_chart(fig_cum, use_container_width=True)

    st.caption(f"ℹ️ **Stagnation Benchmark:** **{stagnation_days} days** fell below the 25th percentile ({stagnation_thresh:.1f} discharges/day).")

    with st.expander("📄 View Processed Dataset & Download CSV"):
        st.dataframe(filtered_df, use_container_width=True)
        st.download_button(
            "⬇️ Download Processed KPI Report (CSV)",
            filtered_df.to_csv(index=False).encode("utf-8"),
            "UAC_Processed_KPI_Report.csv",
            "text/csv"
        )

# ================= TAB 2: TEMPORAL & STATISTICAL TESTS =================
with tab_stats:
    st.subheader("Weekday vs. Weekend Statistical Comparison")
    wd = filtered_df[filtered_df["Day_Type"] == "Weekday"]["Discharges"]
    we = filtered_df[filtered_df["Day_Type"] == "Weekend"]["Discharges"]

    if len(wd) > 1 and len(we) > 1:
        t_stat, p_val = stats.ttest_ind(wd, we, equal_var=False)
        s1, s2, s3 = st.columns(3)
        s1.metric("Weekday Avg Discharges", f"{wd.mean():.1f}")
        s2.metric("Weekend Avg Discharges", f"{we.mean():.1f}")
        s3.metric("Welch's t-test p-value", f"{p_val:.4f}", "Significant (p<0.05)" if p_val < 0.05 else "Not Significant")

        if p_val < 0.05:
            st.info("📌 **Statistical Finding:** The difference between Weekday and Weekend sponsor discharges is **statistically significant** (p < 0.05).")
        else:
            st.info("📌 **Statistical Finding:** There is **no statistically significant** difference between Weekday and Weekend discharges in this selected period (p ≥ 0.05).")
    else:
        st.warning("Expand the date range to include both weekdays and weekends to run statistical tests.")

    t1, t2 = st.columns(2)
    with t1:
        fig_box = px.box(
            filtered_df, x="Day_Type", y="Discharges", color="Day_Type",
            color_discrete_map={"Weekday": "#3498DB", "Weekend": "#9B59B6"},
            title="Distribution of Daily Discharges: Weekday vs. Weekend"
        )
        st.plotly_chart(fig_box, use_container_width=True)
    with t2:
        monthly = filtered_df.groupby("Month_Year")[["Daily_Intake", "Transfers_to_HHS", "Discharges"]].sum().reset_index()
        fig_m = px.bar(
            monthly, x="Month_Year", y=["Daily_Intake", "Transfers_to_HHS", "Discharges"],
            barmode="group", title="Month-over-Month Pipeline Volumes"
        )
        st.plotly_chart(fig_m, use_container_width=True)

# ================= TAB 3: ACTIONABLE RECOMMENDATIONS =================
with tab_recs:
    st.subheader("💡 Data-Driven Policy & Operational Recommendations")
    st.markdown("Dynamically tailored recommendations based on your currently selected date range:")

    recs = []
    if weighted_transfer_eff < transfer_thresh:
        recs.append(("🔴 Prioritize CBP-to-HHS Transfer Capacity", f"Volume-weighted transfer efficiency ({weighted_transfer_eff:.1%}) is below the {transfer_thresh:.0%} benchmark. Add weekend transport scheduling and pre-transfer intake processing to reduce border custody dwell times."))
    if net_backlog > 0:
        recs.append(("🟠 Address Net Care Backlog Growth", f"Intake exceeded discharges by **{net_backlog:.0f} children** over this period. Expand sponsor vetting caseworker capacity to keep exits matched with inflows."))
    if discharge_cv > 30:
        recs.append(("🟡 Stabilize Placement Variability", f"Discharge variability (CV = **{discharge_cv:.1f}%**) indicates uneven placement speed. Smooth out staffing schedules and automate routine sponsor background check milestones."))
    if len(wd) > 1 and len(we) > 1 and p_val < 0.05 and we.mean() < wd.mean():
        recs.append(("🔵 Close the Weekend Processing Gap", f"Weekend discharges ({we.mean():.1f}/day) are statistically lower than weekday discharges ({wd.mean():.1f}/day). Pilot staggered weekend shifts for HHS discharge coordinators."))

    if not recs:
        recs.append(("🟢 Maintain Current Operating Cadence", "All monitored KPIs are meeting analytical benchmarks in this date range. Continue weekly monitoring of IQR outliers to catch emerging surges early."))

    for title, desc in recs:
        st.markdown(f"**{title}**\n\n{desc}")
        st.markdown("---")

# ================= TAB 4: DATA QUALITY & AUDIT =================
with tab_audit:
    st.subheader("Data Hygiene, Validation & Outlier Audit")
    st.markdown(
        "Rather than silently dropping rows, this audit transparently validates dates, "
        "numeric integrity, logical constraints, and IQR-based statistical outliers."
    )

    au1, au2, au3, au4 = st.columns(4)
    au1.metric("Raw Rows Loaded", audit["raw_rows"])
    au2.metric("Clean Rows Used", audit["clean_rows"])
    au3.metric("Invalid / Duplicate Dates", audit["invalid_dates"] + audit["duplicate_dates"])
    au4.metric("Missing Calendar Days", audit["missing_calendar_days"])

    bu1, bu2, bu3, bu4 = st.columns(4)
    bu1.metric("Missing Numeric Cells", audit["missing_numeric_cells"])
    bu2.metric("Negative Values Clipped", audit["negative_values_clipped"])
    bu3.metric("Intake Outliers (IQR Flag)", audit["intake_outliers"])
    bu4.metric("Discharge Outliers (IQR Flag)", audit["discharge_outliers"])

    if audit["transfers_gt_cbp"] > 0 or audit["discharges_gt_hhs"] > 0:
        st.warning(
            f"⚠️ **Logical Note:** {audit['transfers_gt_cbp']} day(s) had Transfers > CBP Custody, and "
            f"{audit['discharges_gt_hhs']} day(s) had Discharges > HHS Care. This can occur naturally "
            "due to daily reporting cut-off timing."
        )
    else:
        st.success("✅ All logical pipeline checks passed.")

    with st.expander("View Flagged Outlier Rows"):
        outliers = df[df["Daily_Intake_Outlier"] | df["Discharges_Outlier"]][
            ["Date", "Daily_Intake", "Daily_Intake_Outlier", "Discharges", "Discharges_Outlier"]
        ]
        st.dataframe(outliers, use_container_width=True)
