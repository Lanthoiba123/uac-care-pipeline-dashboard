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
    
    # Standardize column names
    df.columns = [
        "Date",
        "Daily_Intake",       # Apprehended & placed in CBP custody
        "CBP_Custody",        # Active CBP care load
        "Transfers_to_HHS",   # Transferred out of CBP custody
        "HHS_Care",           # Active HHS care load
        "Discharges"          # Discharged from HHS care to sponsors
    ]

    # Audit dictionary to report data hygiene transparently
    audit = {}
    audit["raw_rows"] = len(df)

    # 1. Date Validation
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    audit["invalid_dates"] = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"])

    # 2. Duplicate Date Check
    audit["duplicate_dates"] = int(df["Date"].duplicated().sum())
    df = df.drop_duplicates(subset=["Date"], keep="first")
    df = df.sort_values("Date").reset_index(drop=True)

    # 3. Gap Detection (missing calendar days)
    full_range = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
    audit["missing_calendar_days"] = int(len(full_range) - len(df))

    # 4. Numeric Cleaning & Negative Value Check
    num_cols = ["Daily_Intake", "CBP_Custody", "Transfers_to_HHS", "HHS_Care", "Discharges"]
    neg_count = 0
    missing_num = 0
    for col in num_cols:
        df[col] = df[col].astype(str).str.replace(",", "").str.strip()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        missing_num += int(df[col].isna().sum())
        neg_count += int((df[col] < 0).sum())
        df[col] = df[col].fillna(0).clip(lower=0)

    audit["missing_numeric_cells"] = missing_num
    audit["negative_values_clipped"] = neg_count

    # 5. Logical Anomaly Check (e.g., Transfers > CBP Custody or Discharges > HHS Care)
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

    # 7. Statistical Outlier Detection (IQR Method) — Flagged, NOT silently deleted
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

# --- TAB STRUCTURE (CLEAN & ORGANIZED) ---
tab_overview, tab_stats, tab_recs, tab_audit = st.tabs([
    "📈 Pipeline & KPIs",
    "📊 Temporal & Statistical Tests",
    "💡 Recommendations",
    "🔍 Data Quality & Audit"
])

# --- POPULATE TAB 4: DATA QUALITY & AUDIT ---
with tab_audit:
    st.subheader("Data Hygiene, Validation & Outlier Audit")
    st.markdown(
        "Rather than silently dropping rows, this audit transparently validates dates, "
        "numeric integrity, logical constraints, and IQR-based statistical outliers."
    )

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Raw Rows Loaded", audit["raw_rows"])
    a2.metric("Clean Rows Used", audit["clean_rows"])
    a3.metric("Invalid / Duplicate Dates", audit["invalid_dates"] + audit["duplicate_dates"])
    a4.metric("Missing Calendar Days", audit["missing_calendar_days"])

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Missing Numeric Cells", audit["missing_numeric_cells"])
    b2.metric("Negative Values Clipped", audit["negative_values_clipped"])
    b3.metric("Intake Outliers (IQR Flag)", audit["intake_outliers"])
    b4.metric("Discharge Outliers (IQR Flag)", audit["discharge_outliers"])

    if audit["transfers_gt_cbp"] > 0 or audit["discharges_gt_hhs"] > 0:
        st.warning(
            f"⚠️ **Logical Note:** {audit['transfers_gt_cbp']} day(s) had Transfers > CBP Custody, and "
            f"{audit['discharges_gt_hhs']} day(s) had Discharges > HHS Care. This can occur naturally "
            "due to daily reporting cut-off timing (intake/transfer recorded at different hours)."
        )
    else:
        st.success("✅ All logical pipeline checks passed (Transfers ≤ CBP Custody and Discharges ≤ HHS Care).")

    with st.expander("View Flagged Outlier Rows"):
        outliers = df[df["Daily_Intake_Outlier"] | df["Discharges_Outlier"]][
            ["Date", "Daily_Intake", "Daily_Intake_Outlier", "Discharges", "Discharges_Outlier"]
        ]
        st.dataframe(outliers, use_container_width=True)
