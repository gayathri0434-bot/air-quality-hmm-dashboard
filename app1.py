
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Delhi Air Quality Dashboard",
    page_icon="🌫️",
    layout="wide"
)

st.title("Delhi Air Quality Monitoring Dashboard")

st.markdown(
    """
    This dashboard uses a **2-state Gaussian Hidden Markov Model**
    to identify lower and higher pollution regimes from daily PM2.5 data.
    """
)

st.info("""
**Understanding Pollution Levels**

The HMM identifies two hidden pollution states
from daily PM2.5 observations:

🟢 Lower Pollution Level

🔴 Higher Pollution Level

These states are referred to as pollution regimes
in the HMM methodology.
""")

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"


@st.cache_data
def load_data():
    dtu = pd.read_csv(
        DATA_DIR / "dtu_regimes.csv",
        index_col=0,
        parse_dates=True
    )

    alipur = pd.read_csv(
        DATA_DIR / "alipur_regimes.csv",
        index_col=0,
        parse_dates=True
    )

    return dtu, alipur


try:
    dtu_data, alipur_data = load_data()

except FileNotFoundError:
    st.error(
        "Regime CSV files not found. "
        "Please save dtu_regimes.csv and alipur_regimes.csv "
        "inside data/processed/."
    )
    st.stop()


# --------------------------------------------------
# 3. SIDEBAR
# --------------------------------------------------

st.sidebar.header("Dashboard Controls")

station = st.sidebar.selectbox(
    "Select Monitoring Station",
    ["DTU", "Alipur"]
)

if station == "DTU":
    data = dtu_data.copy()
else:
    data = alipur_data.copy()


# --------------------------------------------------
# 4. DATE FILTER
# --------------------------------------------------

min_date = data.index.min().date()
max_date = data.index.max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(date_range) == 2:
    start_date, end_date = date_range

    data = data[
        (data.index.date >= start_date) &
        (data.index.date <= end_date)
    ]


# --------------------------------------------------
# 5. SUMMARY METRICS
# --------------------------------------------------

st.header(f"{station} Station Overview")

valid_data = data.dropna(subset=["pm25_daily"])

if valid_data.empty:
    st.warning("No valid observations in this date range.")
    st.stop()

total_days = len(valid_data)

average_pm25 = valid_data["pm25_daily"].mean()
maximum_pm25 = valid_data["pm25_daily"].max()

higher_days = (
    valid_data["regime"] == "Higher Pollution"
).sum()

lower_days = (
    valid_data["regime"] == "Lower Pollution"
).sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Valid Observation Days", total_days)

col2.metric(
    "Average PM2.5",
    f"{average_pm25:.2f} µg/m³"
)

col3.metric(
    "Maximum PM2.5",
    f"{maximum_pm25:.2f} µg/m³"
)

col4.metric("Higher Pollution Days", int(higher_days))


# --------------------------------------------------
# 6. DAILY PM2.5 TIMELINE
# --------------------------------------------------

st.header("Daily PM2.5 Concentration")

fig, ax = plt.subplots(figsize=(14, 4))

ax.plot(
    valid_data.index,
    valid_data["pm25_daily"],
    linewidth=1.2,
    label="Daily PM2.5"
)

ax.set_xlabel("Date")
ax.set_ylabel("PM2.5 (µg/m³)")
ax.set_title(f"{station}: Daily PM2.5 Concentration")
ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

st.pyplot(fig)
plt.close(fig)


# --------------------------------------------------
# 7. POLLUTION REGIME TIMELINE
# --------------------------------------------------

st.header("Pollution Regime Distribution")

regime_counts = valid_data["regime"].value_counts()

fig, ax = plt.subplots(figsize=(7, 4))

ax.bar(
    regime_counts.index,
    regime_counts.values
)

ax.set_title("Number of Days")
ax.set_xlabel("Pollution Regime")
ax.set_ylabel("Number of Days")

ax.tick_params(axis="x", labelrotation=0)

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)


# --------------------------------------------------
# 8. REGIME DISTRIBUTION
# --------------------------------------------------

st.header("Pollution Regime Distribution")

regime_counts = valid_data["regime"].value_counts()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Number of Days")
    st.bar_chart(regime_counts)

with col2:
    st.subheader("Percentage Distribution")

    regime_percentages = (
        regime_counts / regime_counts.sum() * 100
    ).round(2)

    st.dataframe(
        regime_percentages.rename("Percentage"),
        use_container_width=True
    )


# --------------------------------------------------
# 9. TRANSITION PROBABILITY MATRIX
# --------------------------------------------------

st.header("Regime Transition Matrix")

st.caption(
    "Empirical transitions between consecutive valid days "
    "in the selected date range. Transitions across missing "
    "days are excluded."
)

states = ["Lower Pollution", "Higher Pollution"]

# Only count transitions between consecutive calendar days.
previous_state = valid_data["regime"].shift(1)

consecutive_days = (
    valid_data.index.to_series().diff()
    == pd.Timedelta(days=1)
)

transition_data = pd.DataFrame({
    "Previous": previous_state,
    "Current": valid_data["regime"]
})

transition_data = transition_data[consecutive_days]

transition_counts = pd.crosstab(
    transition_data["Previous"],
    transition_data["Current"]
).reindex(
    index=states,
    columns=states,
    fill_value=0
)

row_totals = transition_counts.sum(axis=1)

transition_matrix = transition_counts.div(
    row_totals.replace(0, np.nan),
    axis=0
)

st.dataframe(
    transition_matrix.style.format("{:.3f}"),
    use_container_width=True
)


# --------------------------------------------------
# 10. RAW DATA
# --------------------------------------------------

with st.expander("View Processed Data"):

    st.dataframe(
        data,
        use_container_width=True
    )


# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Air Quality Analysis | Gaussian HMM | "
    "DTU and Alipur Monitoring Stations"
)
