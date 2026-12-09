from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# 1. PAGE & THEME
# ============================================================
st.set_page_config(
    page_title="Healthcare Intelligence",
    page_icon="✚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Light, high-contrast palette. Category colors remain consistent across sections.
C = {
    "bg": "#F4F7FB",
    "panel": "#FFFFFF",
    "panel_2": "#EEF3F8",
    "border": "#DCE4ED",
    "text": "#1D2B3A",
    "muted": "#64748B",
    "blue": "#2563EB",
    "cyan": "#0891B2",
    "teal": "#059669",
    "amber": "#D97706",
    "coral": "#DC2626",
    "purple": "#7C3AED",
    "pink": "#DB2777",
    "lime": "#65A30D",
}
CONDITION_COLORS = {
    "Arthritis": "#2563EB",
    "Diabetes": "#D97706",
    "Hypertension": "#059669",
    "Obesity": "#DC2626",
    "Cancer": "#7C3AED",
    "Asthma": "#0891B2",
}
TEST_COLORS = {
    "Abnormal": C["coral"],
    "Inconclusive": C["amber"],
    "Normal": C["teal"],
}
ADMISSION_COLORS = {
    "Elective": C["blue"],
    "Urgent": C["amber"],
    "Emergency": C["coral"],
}
GENDER_COLORS = {"Male": "#2563EB", "Female": "#DB2777"}
INSURANCE_COLORS = {
    "Aetna": "#2563EB",
    "Blue Cross": "#059669",
    "Cigna": "#D97706",
    "Medicare": "#7C3AED",
    "UnitedHealthcare": "#DC2626",
}
AGE_ORDER = ["13–17", "18–34", "35–49", "50–64", "65–79", "80–89"]
TEST_ORDER = ["Abnormal", "Inconclusive", "Normal"]
NAV_OPTIONS = ["Overview", "Demographics", "Clinical", "Financial"]

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "healthcare_dataset_cleaned.csv"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #F4F7FB; color: #1D2B3A; }
    [data-testid="stHeader"] { background: rgba(244,247,251,0.94); }
    [data-testid="stSidebar"] { display: none; }
    .block-container { max-width: 1600px; padding-top: 2.0rem; padding-bottom: 2rem; }
    h1, h2, h3, h4, p, label { color: #1D2B3A; }
    .brand { display:flex; align-items:center; gap:12px; margin:0 0 0.55rem 0; opacity:1 !important; }
    .brand-mark { width:42px; height:42px; flex:0 0 42px; border-radius:12px; display:flex;
        align-items:center; justify-content:center; color:white; font-size:22px;
        font-weight:800; background:linear-gradient(135deg,#2563EB,#0F8B9D); }
    .brand-title { font-size:1.16rem; font-weight:800; letter-spacing:-0.02em; color:#17324D !important; opacity:1 !important; line-height:1.25; }
    .brand-sub { color:#526579 !important; opacity:1 !important; font-size:0.74rem; margin-top:3px; line-height:1.35; }
    .page-title { font-size:1.62rem; font-weight:800; letter-spacing:-0.03em; color:#17324D; margin:0.45rem 0 0.1rem 0; }
    .page-sub { color:#64748B; font-size:0.82rem; margin:0 0 0.8rem 0; }
    .section-label { color:#356D9B; text-transform:uppercase; letter-spacing:0.13em;
        font-weight:800; font-size:0.66rem; margin:0.25rem 0 0.25rem 0; }
    .section-title { font-size:1.02rem; font-weight:750; color:#17324D; margin:0 0 0.15rem 0; }
    .section-note { color:#64748B; font-size:0.74rem; margin:0 0 0.6rem 0; }
    .insight-card { background:#FFFFFF; border:1px solid #DCE4ED; border-top:3px solid #2563EB;
        border-radius:12px; padding:0.78rem 0.9rem; min-height:96px; box-shadow:0 2px 10px rgba(23,50,77,0.045); }
    .insight-k { font-size:0.66rem; color:#64748B; text-transform:uppercase; letter-spacing:0.08em; font-weight:700; }
    .insight-v { color:#17324D; font-size:1.06rem; font-weight:800; margin:0.24rem 0; }
    .insight-d { color:#526779; font-size:0.73rem; line-height:1.35; }
    .quality-strip { background:#FFF7E6; border:1px solid #F2D69A; color:#805B13;
        padding:0.55rem 0.75rem; border-radius:10px; font-size:0.75rem; }
    .tiny-muted { color:#718096; font-size:0.70rem; }
    div[data-testid="stMetric"] { background:#FFFFFF; border:1px solid #DCE4ED;
        border-radius:12px; padding:0.76rem 0.88rem; box-shadow:0 2px 9px rgba(23,50,77,0.035); }
    div[data-testid="stMetricLabel"] { color:#64748B !important; font-weight:600; }
    div[data-testid="stMetricValue"] { color:#17324D !important; font-weight:800; }
    div[data-testid="stPlotlyChart"] { background:#FFFFFF; border:1px solid #DCE4ED;
        border-radius:12px; padding:0.25rem 0.3rem 0.05rem 0.3rem; box-shadow:0 2px 9px rgba(23,50,77,0.025); }
    div[data-testid="stVerticalBlockBorderWrapper"] { border-color:#DCE4ED !important; border-radius:12px; background:#FFFFFF; }
    div[data-testid="stPopover"] button { border-radius:9px; }
    div[data-testid="stSegmentedControl"] { margin:0.15rem 0 0.35rem 0; }
    div[data-testid="stSegmentedControl"] button {
        border-radius:9px !important; font-weight:650 !important;
        border:1px solid #DCE4ED !important; color:#334155 !important;
        background:#FFFFFF !important; padding:0.42rem 1rem !important;
    }
    div[data-testid="stSegmentedControl"] button[aria-pressed="true"] {
        background:#E8F1FF !important; border-color:#8AB4F8 !important;
        color:#174EA6 !important;
    }
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div,
    div[data-testid="stDateInput"] input { background:#FFFFFF; border-color:#DCE4ED; color:#1D2B3A; }
    div[data-testid="stPopover"] div[data-baseweb="popover"] { background:#FFFFFF; }
    .stButton button, .stDownloadButton button { border-radius:9px; }
    hr { border-color:#DCE4ED; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 2. DATA
# ============================================================
@st.cache_data(show_spinner="Loading healthcare dataset...")
def load_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path, low_memory=False)

    required = [
        "Age", "Gender", "Blood Type", "Medical Condition",
        "Date of Admission", "Insurance Provider", "Billing Amount",
        "Admission Type", "Discharge Date", "Medication", "Test Results",
    ]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    data["Date of Admission"] = pd.to_datetime(data["Date of Admission"], errors="coerce")
    data["Discharge Date"] = pd.to_datetime(data["Discharge Date"], errors="coerce")
    data["Age"] = pd.to_numeric(data["Age"], errors="coerce")
    data["Billing Amount"] = pd.to_numeric(data["Billing Amount"], errors="coerce")

    if "Billing Amount Invalid" in data.columns:
        invalid = (
            data["Billing Amount Invalid"].astype("string").str.lower()
            .isin(["true", "1", "yes"])
        )
    else:
        invalid = pd.Series(False, index=data.index)

    invalid = invalid | data["Billing Amount"].lt(0)
    data["Billing Amount Invalid"] = invalid
    data.loc[data["Billing Amount"] < 0, "Billing Amount"] = np.nan

    if "Length of Stay (Days)" in data.columns:
        los = pd.to_numeric(data["Length of Stay (Days)"], errors="coerce")
    else:
        los = (data["Discharge Date"] - data["Date of Admission"]).dt.days
    calculated_los = (data["Discharge Date"] - data["Date of Admission"]).dt.days
    data["Length of Stay"] = los.fillna(calculated_los)
    data.loc[data["Length of Stay"] < 0, "Length of Stay"] = np.nan

    # Dataset age range is 13–89; right-closed bins preserve the intended labels.
    data["Age Group"] = pd.cut(
        data["Age"], bins=[12, 17, 34, 49, 64, 79, 89],
        labels=AGE_ORDER, include_lowest=True, right=True,
    ).astype("string")

    data["Year-Month"] = data["Date of Admission"].dt.to_period("M").dt.to_timestamp()

    text_cols = [
        "Gender", "Blood Type", "Medical Condition", "Insurance Provider",
        "Admission Type", "Medication", "Test Results",
    ]
    for col in text_cols:
        data[col] = data[col].astype("string").str.strip()

    return data


if not DATA_PATH.exists():
    st.error(f"CSV not found: {DATA_PATH.name}. Place the cleaned CSV beside app.py.")
    st.stop()

try:
    df = load_data(str(DATA_PATH))
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

valid_dates = df["Date of Admission"].dropna()
if valid_dates.empty:
    st.error("No valid admission dates found.")
    st.stop()

MIN_DATE, MAX_DATE = valid_dates.min().date(), valid_dates.max().date()


def opts(col):
    return sorted(df[col].dropna().astype(str).unique().tolist())


CONDITIONS = opts("Medical Condition")
GENDERS = opts("Gender")
AGES = [x for x in AGE_ORDER if x in set(df["Age Group"].dropna())]
ADMISSIONS = opts("Admission Type")
INSURERS = opts("Insurance Provider")
TESTS = [x for x in TEST_ORDER if x in set(df["Test Results"].dropna())]
MEDICATIONS = opts("Medication")
BLOOD_TYPES = opts("Blood Type")


# ============================================================
# 3. HELPERS
# ============================================================
def fmt_num(value, decimals=0):
    if pd.isna(value):
        return "—"
    raw = f"{value:,.{decimals}f}"
    return raw.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_compact(value):
    if pd.isna(value):
        return "—"
    if abs(value) >= 1_000_000_000:
        return f"{fmt_num(value / 1_000_000_000, 2)}B"
    if abs(value) >= 1_000_000:
        return f"{fmt_num(value / 1_000_000, 2)}M"
    if abs(value) >= 1_000:
        return f"{fmt_num(value / 1_000, 1)}K"
    return fmt_num(value, 0)


def section(kicker, title, note=None):
    st.markdown(f'<div class="section-label">{kicker}</div><div class="section-title">{title}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="section-note">{note}</div>', unsafe_allow_html=True)


def insight(label, value, detail, accent="#4C9AFF"):
    st.markdown(
        f'<div class="insight-card" style="border-top:3px solid {accent}">'
        f'<div class="insight-k">{label}</div><div class="insight-v">{value}</div>'
        f'<div class="insight-d">{detail}</div></div>',
        unsafe_allow_html=True,
    )


def style_fig(fig, height=330, legend=True):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=18, r=22, t=24, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#334155", size=11),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1) if legend else dict(visible=False),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#DCE4ED", font_color="#1D2B3A"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E8EEF4", zeroline=False, linecolor="#D4DEE8")
    fig.update_yaxes(showgrid=False, zeroline=False, linecolor="#D4DEE8")
    return fig


def chart(fig, height=330, key=None):
    st.plotly_chart(
        style_fig(fig, height),
        use_container_width=True,
        config={"displayModeBar": False, "displaylogo": False},
        key=key,
    )


def apply_multiselect(frame, column, selection):
    return frame if not selection else frame[frame[column].astype(str).isin(selection)]


# ============================================================
# 4. TOP BRAND / NAVIGATION
# ============================================================
# Use native Streamlit text components for the header.
# This avoids clipping caused by the previous custom HTML flex container.
brand_col, meta_col = st.columns([2.5, 1], vertical_alignment="center")

with brand_col:
    st.markdown("### 🏥 HEALTHCARE INTELLIGENCE")
    st.caption("Admission  ·  Demographics  ·  Clinical  ·  Financial")

with meta_col:
    st.markdown(f"**{len(df):,} records**")
    st.caption(f"{MIN_DATE:%d %b %Y} – {MAX_DATE:%d %b %Y}")

view = st.segmented_control(
    "Navigation",
    options=NAV_OPTIONS,
    default="Overview",
    selection_mode="single",
    label_visibility="collapsed",
    key="active_view",
) or "Overview"

st.markdown("<hr style='margin:0.35rem 0 0.9rem 0'>", unsafe_allow_html=True)


# 5. TOP FILTER BAR
# ============================================================
if "date_filter" not in st.session_state:
    st.session_state["date_filter"] = (MIN_DATE, MAX_DATE)
for key in ["condition_filter", "gender_filter", "age_filter",
            "admission_filter", "insurance_filter", "test_filter",
            "medication_filter", "blood_filter"]:
    if key not in st.session_state:
        st.session_state[key] = []


def reset_filters():
    st.session_state["date_filter"] = (MIN_DATE, MAX_DATE)
    for key in ["condition_filter", "gender_filter", "age_filter",
                "admission_filter", "insurance_filter", "test_filter",
                "medication_filter", "blood_filter"]:
        st.session_state[key] = []


with st.container(border=True):
    top = st.columns([1.45, 1.3, 1.0, 1.15, 0.8])
    with top[0]:
        selected_date = st.date_input(
            "Admission period", value=(MIN_DATE, MAX_DATE),
            min_value=MIN_DATE, max_value=MAX_DATE,
            format="DD/MM/YYYY", key="date_filter",
        )
    with top[1]:
        st.multiselect("Medical condition", CONDITIONS, key="condition_filter", placeholder="All conditions")
    with top[2]:
        st.multiselect("Gender", GENDERS, key="gender_filter", placeholder="All genders")
    with top[3]:
        st.multiselect("Age group", AGES, key="age_filter", placeholder="All age groups")
    with top[4]:
        st.button("↺ Reset", on_click=reset_filters, use_container_width=True)

    with st.popover("More filters", icon="⚙️"):
        extra1, extra2 = st.columns(2)
        with extra1:
            st.multiselect("Admission type", ADMISSIONS, key="admission_filter", placeholder="All types")
            st.multiselect("Test results", TESTS, key="test_filter", placeholder="All results")
            st.multiselect("Blood type", BLOOD_TYPES, key="blood_filter", placeholder="All blood types")
        with extra2:
            st.multiselect("Insurance provider", INSURERS, key="insurance_filter", placeholder="All providers")
            st.multiselect("Medication", MEDICATIONS, key="medication_filter", placeholder="All medications")

# date_input can return a date or a tuple/list depending on user interaction.
if isinstance(selected_date, (tuple, list)):
    if len(selected_date) == 2:
        date_start, date_end = selected_date
    elif len(selected_date) == 1:
        date_start = date_end = selected_date[0]
    else:
        date_start, date_end = MIN_DATE, MAX_DATE
else:
    date_start = date_end = selected_date
if date_start is None or date_end is None:
    date_start, date_end = MIN_DATE, MAX_DATE

filtered = df[df["Date of Admission"].dt.date.between(date_start, date_end)].copy()
for col, key in [
    ("Medical Condition", "condition_filter"), ("Gender", "gender_filter"),
    ("Age Group", "age_filter"), ("Admission Type", "admission_filter"),
    ("Insurance Provider", "insurance_filter"), ("Test Results", "test_filter"),
    ("Medication", "medication_filter"), ("Blood Type", "blood_filter"),
]:
    filtered = apply_multiselect(filtered, col, st.session_state[key])

filter_count = sum(bool(st.session_state[k]) for k in [
    "condition_filter", "gender_filter", "age_filter", "admission_filter",
    "insurance_filter", "test_filter", "medication_filter", "blood_filter",
])
st.caption(f"Showing **{len(filtered):,} / {len(df):,}** admission records · {filter_count} filters active")

if filtered.empty:
    st.warning("No records match the selected filters. Reset or adjust the filters.")
    st.stop()


# ============================================================
# 6. COMMON AGGREGATES
# ============================================================
n_records = len(filtered)
bill_valid = filtered.dropna(subset=["Billing Amount"])
los_valid = filtered.dropna(subset=["Length of Stay"])
invalid_bill = int(filtered["Billing Amount Invalid"].fillna(False).astype(bool).sum())
invalid_share = invalid_bill / n_records * 100 if n_records else 0
avg_los = los_valid["Length of Stay"].mean()
avg_bill = bill_valid["Billing Amount"].mean()
median_bill = bill_valid["Billing Amount"].median()
total_bill = bill_valid["Billing Amount"].sum()
valid_test_rows = filtered["Test Results"].notna().sum()
abnormal_share = (filtered["Test Results"].eq("Abnormal").sum() / valid_test_rows * 100) if valid_test_rows else np.nan


def kpi_row(show_clinical=True):
    values = [
        ("Admission records", fmt_num(n_records), "Records after exact deduplication"),
        ("Avg. length of stay", f"{fmt_num(avg_los, 1)} days", "Calendar days"),
        ("Avg. valid billing", fmt_num(avg_bill, 2), "Dataset units"),
        ("Total valid billing", fmt_compact(total_bill), "Dataset units"),
    ]
    if show_clinical:
        values.append(("Abnormal test share", f"{fmt_num(abnormal_share, 1)}%", "Share of selected records"))
    cols = st.columns(len(values))
    for col, (label, value, help_text) in zip(cols, values):
        col.metric(label, value, help=help_text)


def no_data(message="No data available for this selection."):
    st.info(message)


# ============================================================
# 7. OVERVIEW
# ============================================================
if view == "Overview":
    st.markdown('<div class="page-title">Overview</div><div class="page-sub">A concise view of admission patterns and healthcare activity.</div>', unsafe_allow_html=True)
    kpi_row()
    if invalid_bill:
        st.markdown(
            f'<div class="quality-strip">⚠ {invalid_bill:,} billing values ({invalid_share:.2f}%) are invalid or missing and excluded from billing calculations.</div>',
            unsafe_allow_html=True,
        )
    st.write("")

    left, right = st.columns([1.65, 1], gap="large")
    with left:
        with st.container(border=True):
            section("ADMISSION TREND", "Monthly admission records")
            month_series = filtered.dropna(subset=["Date of Admission"]).groupby(
                pd.Grouper(key="Date of Admission", freq="MS")
            ).size()
            if not month_series.empty:
                month_index = pd.date_range(month_series.index.min(), month_series.index.max(), freq="MS")
                month_series = month_series.reindex(month_index, fill_value=0)
                monthly = month_series.rename_axis("Month").rename("Records").reset_index()
                fig = px.area(monthly, x="Month", y="Records", markers=True,
                              color_discrete_sequence=[C["blue"]])
                fig.update_traces(line=dict(width=2.5, color=C["blue"]), fillcolor="rgba(37,99,235,0.13)")
                fig.update_xaxes(dtick="M3", tickformat="%b %Y")
                fig.update_layout(yaxis_title="Admission records", xaxis_title="", showlegend=False, hovermode="x unified")
                chart(fig, 340, "overview_monthly")
                if date_start.day != 1 or date_end != (pd.Timestamp(date_end) + pd.offsets.MonthEnd(0)).date():
                    st.caption("Boundary months may be partial based on the selected date range.")
            else:
                no_data()
    with right:
        with st.container(border=True):
            section("CONDITION MIX", "Admission by medical condition")
            cdf = filtered["Medical Condition"].value_counts().rename_axis("Condition").reset_index(name="Records").sort_values("Records")
            fig = px.bar(cdf, x="Records", y="Condition", orientation="h", color="Condition",
                         color_discrete_map=CONDITION_COLORS, text="Records")
            fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
            fig.update_layout(xaxis_title="Records", yaxis_title="", showlegend=False, margin=dict(r=55))
            chart(fig, 340, "overview_conditions")

    a, b, c = st.columns(3, gap="large")
    with a:
        with st.container(border=True):
            section("AGE PROFILE", "Admission by age group")
            adf = filtered["Age Group"].value_counts().reindex(AGE_ORDER, fill_value=0).rename_axis("Age group").reset_index(name="Records")
            adf = adf[adf["Age group"].isin(st.session_state["age_filter"] or AGE_ORDER)]
            fig = px.bar(adf, x="Age group", y="Records", color="Age group",
                         color_discrete_sequence=[C["blue"], C["cyan"], C["teal"], C["amber"], C["purple"], C["pink"]])
            fig.update_layout(xaxis_title="", yaxis_title="Records", showlegend=False)
            chart(fig, 285, "overview_age")
    with b:
        with st.container(border=True):
            section("ADMISSION TYPE", "Admission composition")
            adf = filtered["Admission Type"].value_counts().rename_axis("Type").reset_index(name="Records")
            fig = px.pie(adf, names="Type", values="Records", hole=0.66, color="Type",
                         color_discrete_map=ADMISSION_COLORS)
            fig.update_traces(textinfo="percent+label", textposition="inside")
            fig.update_layout(showlegend=False)
            chart(fig, 285, "overview_admission_type")
    with c:
        with st.container(border=True):
            section("GENDER PROFILE", "Gender composition")
            gdf = filtered["Gender"].value_counts().rename_axis("Gender").reset_index(name="Records")
            fig = px.pie(gdf, names="Gender", values="Records", hole=0.66, color="Gender",
                         color_discrete_map=GENDER_COLORS)
            fig.update_traces(textinfo="percent+label", textposition="inside")
            fig.update_layout(showlegend=False)
            chart(fig, 285, "overview_gender")

    with st.container(border=True):
        section("CLINICAL SNAPSHOT", "Test result mix by medical condition")
        ctab = pd.crosstab(filtered["Medical Condition"], filtered["Test Results"], normalize="index").mul(100)
        long = ctab.reindex(columns=TEST_ORDER, fill_value=0).reset_index().melt(
            id_vars="Medical Condition", var_name="Result", value_name="Share"
        )
        fig = px.bar(long, x="Medical Condition", y="Share", color="Result", barmode="stack",
                     color_discrete_map=TEST_COLORS, category_orders={"Result": TEST_ORDER})
        fig.update_layout(xaxis_title="", yaxis_title="Share of test results", yaxis=dict(range=[0, 100], ticksuffix="%"))
        chart(fig, 330, "overview_test_mix")

    st.markdown("")
    insights = st.columns(3)
    top_cond = filtered["Medical Condition"].value_counts()
    top_age = filtered["Age Group"].value_counts().reindex(AGE_ORDER).dropna()
    top_adm = filtered["Admission Type"].value_counts()
    with insights[0]:
        insight("Most frequent condition", top_cond.index[0] if len(top_cond) else "—",
                f"{top_cond.iloc[0]:,} records · {top_cond.iloc[0]/n_records*100:.1f}%" if len(top_cond) else "—",
                CONDITION_COLORS.get(top_cond.index[0], C["blue"]) if len(top_cond) else C["blue"])
    with insights[1]:
        insight("Largest age group", str(top_age.idxmax()) if not top_age.empty else "—",
                f"{top_age.max():,.0f} records · {top_age.max()/n_records*100:.1f}%" if not top_age.empty else "—", C["teal"])
    with insights[2]:
        insight("Most common admission type", top_adm.index[0] if len(top_adm) else "—",
                f"{top_adm.iloc[0]:,} records · {top_adm.iloc[0]/n_records*100:.1f}%" if len(top_adm) else "—",
                ADMISSION_COLORS.get(top_adm.index[0], C["amber"]) if len(top_adm) else C["amber"])


# ============================================================
# 8. DEMOGRAPHICS
# ============================================================
elif view == "Demographics":
    st.markdown('<div class="page-title">Demographics</div><div class="page-sub">Explore age, gender, and blood-type composition in admission records.</div>', unsafe_allow_html=True)
    kpi_row(show_clinical=False)

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            section("AGE DISTRIBUTION", "Admission by age group")
            age_df = filtered["Age Group"].value_counts().reindex(AGE_ORDER, fill_value=0).rename_axis("Age group").reset_index(name="Records")
            fig = px.bar(age_df, x="Age group", y="Records", color="Age group",
                         color_discrete_sequence=[C["blue"], C["cyan"], C["teal"], C["amber"], C["purple"], C["pink"]],
                         text="Records")
            fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
            fig.update_layout(xaxis_title="Age group (years)", yaxis_title="Admission records", showlegend=False)
            chart(fig, 350, "demo_age")
    with right:
        with st.container(border=True):
            section("GENDER", "Gender distribution")
            gdf = filtered["Gender"].value_counts().rename_axis("Gender").reset_index(name="Records")
            fig = px.pie(gdf, names="Gender", values="Records", hole=0.62, color="Gender", color_discrete_map=GENDER_COLORS)
            fig.update_traces(textinfo="percent+label", textposition="inside")
            fig.update_layout(showlegend=False)
            chart(fig, 350, "demo_gender")

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            section("BLOOD TYPE", "Admission by blood type")
            bdf = filtered["Blood Type"].value_counts().rename_axis("Blood type").reset_index(name="Records").sort_values("Records")
            palette = px.colors.qualitative.Bold
            color_map = {name: palette[i % len(palette)] for i, name in enumerate(sorted(bdf["Blood type"].unique()))}
            fig = px.bar(bdf, x="Records", y="Blood type", orientation="h", color="Blood type", color_discrete_map=color_map)
            fig.update_layout(xaxis_title="Admission records", yaxis_title="", showlegend=False)
            chart(fig, 350, "demo_blood")
    with right:
        with st.container(border=True):
            section("AGE × CONDITION", "Condition mix across age groups")
            ctab = pd.crosstab(filtered["Age Group"], filtered["Medical Condition"], normalize="index").reindex(AGE_ORDER).dropna(how="all") * 100
            fig = px.imshow(ctab, text_auto=".1f", aspect="auto",
                            color_continuous_scale=["#162238", "#246B9B", "#54D3E5"],
                            labels=dict(x="Medical condition", y="Age group", color="Share (%)"))
            fig.update_layout(xaxis_title="", yaxis_title="Age group", coloraxis_colorbar_title="Share (%)")
            chart(fig, 350, "demo_age_condition_heatmap")

    with st.container(border=True):
        section("AGE SUMMARY", "Age distribution statistics")
        age_stats = filtered["Age"].describe().rename(index={
            "count": "Records", "mean": "Mean", "std": "Std. deviation",
            "min": "Minimum", "25%": "Q1", "50%": "Median", "75%": "Q3", "max": "Maximum"
        }).to_frame("Age (years)")
        st.dataframe(age_stats.round(2), use_container_width=True)


# ============================================================
# 9. CLINICAL & OPERATIONS
# ============================================================
elif view == "Clinical":
    st.markdown('<div class="page-title">Clinical & Operations</div><div class="page-sub">Compare test outcomes, medication patterns, and length of stay.</div>', unsafe_allow_html=True)
    kpi_row(show_clinical=True)

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            section("TEST OUTCOMES", "Test result composition by condition")
            ct = pd.crosstab(filtered["Medical Condition"], filtered["Test Results"], normalize="index").mul(100)
            long = ct.reindex(columns=TEST_ORDER, fill_value=0).reset_index().melt(
                id_vars="Medical Condition", var_name="Test result", value_name="Share"
            )
            fig = px.bar(long, x="Medical Condition", y="Share", color="Test result",
                         barmode="stack", color_discrete_map=TEST_COLORS,
                         category_orders={"Test result": TEST_ORDER})
            fig.update_layout(xaxis_title="", yaxis_title="Share (%)", yaxis=dict(range=[0, 100], ticksuffix="%"))
            chart(fig, 365, "clinical_test_condition")
    with right:
        with st.container(border=True):
            section("LENGTH OF STAY", "Length of stay by admission type")
            los = filtered.dropna(subset=["Length of Stay", "Admission Type"])
            fig = px.box(los, x="Admission Type", y="Length of Stay", color="Admission Type",
                         color_discrete_map=ADMISSION_COLORS, points=False)
            fig.update_layout(xaxis_title="", yaxis_title="Length of stay (days)", showlegend=False)
            chart(fig, 365, "clinical_los_admission")

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            section("MEDICATION", "Admission records by medication")
            mdf = filtered["Medication"].value_counts().rename_axis("Medication").reset_index(name="Records")
            mdf = mdf.sort_values("Records")
            med_palette = px.colors.qualitative.Bold
            med_map = {name: med_palette[i % len(med_palette)] for i, name in enumerate(mdf["Medication"])}
            fig = px.bar(mdf, x="Records", y="Medication", orientation="h", color="Medication", color_discrete_map=med_map)
            fig.update_layout(xaxis_title="Admission records", yaxis_title="", showlegend=False)
            chart(fig, 340, "clinical_medication")
    with right:
        with st.container(border=True):
            section("RESULT × AGE", "Test results across age groups")
            ct = pd.crosstab(filtered["Age Group"], filtered["Test Results"], normalize="index").reindex(AGE_ORDER).dropna(how="all") * 100
            fig = px.bar(ct.reset_index().melt(id_vars="Age Group", var_name="Test result", value_name="Share"),
                         x="Age Group", y="Share", color="Test result", barmode="group",
                         color_discrete_map=TEST_COLORS, category_orders={"Test result": TEST_ORDER})
            fig.update_layout(xaxis_title="Age group", yaxis_title="Share (%)", yaxis=dict(ticksuffix="%"))
            chart(fig, 340, "clinical_test_age")


# ============================================================
# 10. FINANCIAL
# ============================================================
elif view == "Financial":
    st.markdown('<div class="page-title">Financial</div><div class="page-sub">Explore valid billing totals, averages, and differences across conditions and insurers.</div>', unsafe_allow_html=True)
    financial_kpis = st.columns(4)
    for col, label, value, help_text in [
        (financial_kpis[0], "Valid billing records", fmt_num(len(bill_valid)), "Records with a valid billing amount"),
        (financial_kpis[1], "Total valid billing", fmt_compact(total_bill), "Dataset units; not net revenue"),
        (financial_kpis[2], "Average billing", fmt_num(avg_bill, 2), "Dataset units"),
        (financial_kpis[3], "Median billing", fmt_num(median_bill, 2), "Dataset units"),
    ]:
        col.metric(label, value, help=help_text)

    if bill_valid.empty:
        st.warning("No valid billing records match the selected filters.")
    else:
        left, right = st.columns(2, gap="large")
        with left:
            with st.container(border=True):
                section("BILLING BY CONDITION", "Average billing amount")
                g = bill_valid.groupby("Medical Condition", as_index=False).agg(
                    Average=("Billing Amount", "mean"), Median=("Billing Amount", "median"), Records=("Billing Amount", "count")
                ).sort_values("Average")
                fig = px.bar(g, x="Average", y="Medical Condition", orientation="h",
                             color="Medical Condition", color_discrete_map=CONDITION_COLORS,
                             hover_data={"Average": ":,.2f", "Median": ":,.2f", "Records": ":,"})
                fig.update_layout(xaxis_title="Average billing (dataset units)", yaxis_title="", showlegend=False)
                chart(fig, 365, "financial_condition")
        with right:
            with st.container(border=True):
                section("BILLING BY INSURER", "Average billing amount")
                g = bill_valid.groupby("Insurance Provider", as_index=False).agg(
                    Average=("Billing Amount", "mean"), Median=("Billing Amount", "median"), Records=("Billing Amount", "count")
                ).sort_values("Average")
                fig = px.bar(g, x="Average", y="Insurance Provider", orientation="h",
                             color="Insurance Provider", color_discrete_map=INSURANCE_COLORS,
                             hover_data={"Average": ":,.2f", "Median": ":,.2f", "Records": ":,"})
                fig.update_layout(xaxis_title="Average billing (dataset units)", yaxis_title="", showlegend=False)
                chart(fig, 365, "financial_insurer")

        with st.container(border=True):
            section("BILLING DISTRIBUTION", "Billing spread by medical condition")
            fig = px.box(bill_valid, x="Medical Condition", y="Billing Amount", color="Medical Condition",
                         color_discrete_map=CONDITION_COLORS, points=False)
            fig.update_layout(xaxis_title="", yaxis_title="Billing amount (dataset units)", showlegend=False)
            chart(fig, 365, "financial_distribution")

        with st.container(border=True):
            section("BILLING TREND", "Monthly average billing")
            monthly = bill_valid.dropna(subset=["Date of Admission"]).groupby(
                pd.Grouper(key="Date of Admission", freq="MS")
            )["Billing Amount"].mean().rename("Average billing")
            if not monthly.empty:
                month_index = pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS")
                monthly = monthly.reindex(month_index)
                g = monthly.rename_axis("Month").reset_index()
                fig = px.line(g, x="Month", y="Average billing", markers=True,
                              color_discrete_sequence=[C["cyan"]])
                fig.update_traces(line=dict(width=2.5), connectgaps=False)
                fig.update_xaxes(dtick="M3", tickformat="%b %Y")
                fig.update_layout(xaxis_title="", yaxis_title="Average billing (dataset units)", showlegend=False)
                chart(fig, 330, "financial_monthly_avg")
            else:
                no_data()


# ============================================================
# 11. FOOTER / EXPORT
# ============================================================
st.markdown("<hr style='margin-top:1.2rem'>", unsafe_allow_html=True)
foot1, foot2 = st.columns([2, 1])
with foot1:
    st.markdown(
        '<div class="tiny-muted">HEALTHCARE INTELLIGENCE · Academic visualization project · Synthetic dataset</div>',
        unsafe_allow_html=True,
    )
with foot2:
    csv_bytes = filtered.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "↓ Export filtered data",
        data=csv_bytes,
        file_name="healthcare_filtered_records.csv",
        mime="text/csv",
        use_container_width=True,
    )
