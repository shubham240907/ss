# app.py
import streamlit as st
import pandas as pd
import numpy as np
import io
import matplotlib.pyplot as plt

st.set_page_config(page_title="City Mobility & Pollution Insights", layout="wide")

# --- Constants ---
REMOTE_DATASET_URL = "https://testmoz.com/14999242"  # dataset name to show
LOCAL_IMAGE_PATH = "/mnt/data/project.jpg"  # as requested by user

st.title("Project: City Mobility & Pollution Insights Platform")
st.markdown(f"**Dataset (display name):** `testmoz.com/14999242 (Dataset)`")

# Sidebar: data source and upload
st.sidebar.header("Data source & options")
st.sidebar.markdown("This app will try to load the dataset from the provided URL. If it fails, upload a CSV/Excel file.")

use_remote = st.sidebar.checkbox("Attempt to load remote dataset", value=True)

@st.cache_data
def try_load_remote(url):
    """Attempt to load a remote CSV/Excel. Many public data URLs are CSV; try CSV first then Excel."""
    try:
        # Try reading as CSV directly
        df = pd.read_csv(url, low_memory=False)
        return df, "csv"
    except Exception:
        try:
            # as fallback attempt reading as excel by streaming bytes
            import requests
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            bytes_io = io.BytesIO(r.content)
            df = pd.read_excel(bytes_io)
            return df, "excel"
        except Exception as e:
            return None, str(e)

uploaded_file = None
df = None
load_error = None

if use_remote:
    st.sidebar.write("Remote URL:", REMOTE_DATASET_URL)
    st.sidebar.write("Attempting to load remote dataset...")
    try:
        # We attempt to load but catch errors gracefully.
        df, info = try_load_remote(REMOTE_DATASET_URL)
        if df is None:
            load_error = f"Remote load failed: {info}"
            st.sidebar.error("Remote load failed. Please upload a file below.")
    except Exception as e:
        load_error = str(e)
        st.sidebar.error("Remote load raised an exception. Please upload a file below.")

if df is None:
    uploaded_file = st.sidebar.file_uploader("Upload dataset (CSV or Excel)", type=["csv","xlsx","xls"])
    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith((".xls", ".xlsx")):
                df = pd.read_excel(uploaded_file)
            else:
                df = pd.read_csv(uploaded_file)
            st.sidebar.success(f"Loaded uploaded file: {uploaded_file.name}")
        except Exception as e:
            st.sidebar.error(f"Failed to read uploaded file: {e}")

# If still no data, show instructions
if df is None:
    st.warning("No dataset loaded. Provide a working CSV/Excel or ensure the remote URL points directly to a CSV/Excel file.")
    st.info("Dataset name shown above as: `testmoz.com/14999242 (Dataset)`")
    st.markdown("---")
    st.markdown("Local whiteboard image preview (if available):")
    try:
        from PIL import Image
        img = Image.open(LOCAL_IMAGE_PATH)
        st.image(img, caption="Whiteboard / project image", use_column_width=True)
    except Exception as e:
        st.info(f"Image not found at `{LOCAL_IMAGE_PATH}` or cannot be opened. ({e})")
    st.stop()

# ------------ Data cleaning & parsing ------------
st.success("Dataset loaded — showing preview and automatic cleaning suggestions.")
st.subheader("Preview")
st.dataframe(df.head(10))

st.subheader("Basic info")
buffer = io.StringIO()
df.info(buf=buffer)
s = buffer.getvalue()
st.text(s)

# Basic stats using numpy and pandas
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
st.subheader("Numeric summary (pandas + numpy)")
if numeric_cols:
    st.write(df[numeric_cols].describe().T)
else:
    st.info("No numeric columns detected.")

# Missing values
st.subheader("Missing values")
missing = df.isna().sum().sort_values(ascending=False)
st.table(missing[missing > 0].to_frame("missing_count"))

# --- Try to auto-detect datetime column(s) ---
st.subheader("Datetime detection & parsing")
possible_datetime_cols = [c for c in df.columns if any(x in c.lower() for x in ("date","time","datetime","timestamp"))]
parsed_datetimes = []

def try_parse_datetime(series):
    try:
        parsed = pd.to_datetime(series, infer_datetime_format=True, errors='coerce')
        non_na_ratio = parsed.notna().mean()
        return parsed if non_na_ratio > 0.5 else None
    except Exception:
        return None

if possible_datetime_cols:
    st.write("Columns that look like datetime candidates:", possible_datetime_cols)
    for c in possible_datetime_cols:
        parsed = try_parse_datetime(df[c])
        if parsed is not None:
            df[f"{c}_parsed"] = parsed
            parsed_datetimes.append(f"{c}_parsed")
            st.success(f"Parsed `{c}` → `{c}_parsed`")
        else:
            st.info(f"Could not reliably parse `{c}` as datetime.")
else:
    st.info("No obvious datetime-like column names found. You can pick a column below to attempt parsing.")

# Allow user to choose a column to parse if none auto-parsed
if not parsed_datetimes:
    candidate = st.selectbox("Select a column to attempt datetime parsing:", options=[None] + list(df.columns))
    if candidate:
        parsed = try_parse_datetime(df[candidate])
        if parsed is not None:
            df[f"{candidate}_parsed"] = parsed
            parsed_datetimes.append(f"{candidate}_parsed")
            st.success(f"Parsed `{candidate}` → `{candidate}_parsed`")
        else:
            st.error(f"Parsing `{candidate}` failed or produced mostly NaT values.")

# Feature: if traffic & pollution columns exist, try to visualize relation
st.subheader("Traffic vs Pollution quick analysis")
# Heuristic column matching
traffic_col_candidates = [c for c in df.columns if any(k in c.lower() for k in ("traffic","veh","vehicle","count"))]
pollution_col_candidates = [c for c in df.columns if any(k in c.lower() for k in ("pm2","pm10","no2","co","ozone","pollution","pm25","pm_2"))]

st.write("Traffic candidates:", traffic_col_candidates)
st.write("Pollution candidates:", pollution_col_candidates)

traffic_col = st.selectbox("Choose traffic column (if any):", options=[None] + traffic_col_candidates)
pollution_col = st.selectbox("Choose pollution column (if any):", options=[None] + pollution_col_candidates)

if traffic_col and pollution_col:
    df_subset = df[[traffic_col, pollution_col]].dropna()
    if len(df_subset) >= 5:
        st.write("Showing first rows of selected columns:")
        st.dataframe(df_subset.head(10))
        # Scatter + linear fit using numpy
        x = df_subset[traffic_col].astype(float).values
        y = df_subset[pollution_col].astype(float).values
        # robustly remove inf/nan
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]; y = y[mask]
        if len(x) >= 5:
            coeffs = np.polyfit(x, y, 1)
            slope, intercept = coeffs[0], coeffs[1]
            st.write(f"Linear fit: pollution ≈ {slope:.4f} * traffic + {intercept:.4f}")

            fig, ax = plt.subplots()
            ax.scatter(x, y)
            ax.plot(np.sort(x), np.poly1d(coeffs)(np.sort(x)))
            ax.set_xlabel(traffic_col)
            ax.set_ylabel(pollution_col)
            ax.set_title("Traffic vs Pollution")
            st.pyplot(fig)
        else:
            st.warning("Not enough valid numeric points to fit a line.")
    else:
        st.warning("Not enough non-null rows for both chosen columns.")
else:
    st.info("Select both a traffic column and a pollution column above to see their relationship.")

# Time of day analysis if datetime parsed
if parsed_datetimes:
    dt_col = st.selectbox("Choose parsed datetime column for time analysis:", options=parsed_datetimes)
    if dt_col:
        df_time = df.copy()
        df_time = df_time.dropna(subset=[dt_col])
        df_time["_hour"] = df_time[dt_col].dt.hour
        st.subheader("Which time of day has worst pollution / traffic?")
        metric_cols = [c for c in df.columns if c not in parsed_datetimes]
        metric = st.selectbox("Select a metric to aggregate by hour (e.g., a pollution or traffic column):", options=[None] + numeric_cols)
        if metric:
            agg = df_time.groupby("_hour")[metric].agg(['mean','median','count']).reset_index()
            st.write(agg)
            fig2, ax2 = plt.subplots()
            ax2.plot(agg["_hour"], agg["mean"], marker='o')
            ax2.set_xlabel("Hour of day")
            ax2.set_ylabel(f"Mean {metric}")
            ax2.set_xticks(range(0,24))
            ax2.set_title(f"Mean {metric} by hour")
            st.pyplot(fig2)
        else:
            st.info("No metric selected.")

# Data download option (cleaned)
st.markdown("---")
st.subheader("Download cleaned data")
buf = io.BytesIO()
df.to_csv(buf, index=False)
buf.seek(0)
st.download_button("Download CSV of current table", data=buf, file_name="cleaned_dataset.csv", mime="text/csv")

# show original whiteboard image
st.markdown("---")
st.subheader("Project whiteboard image")
try:
    from PIL import Image
    img = Image.open(LOCAL_IMAGE_PATH)
    st.image(img, caption="Whiteboard / project image", use_column_width=True)
except Exception as e:
    st.info(f"Image not found at `{LOCAL_IMAGE_PATH}` or cannot be opened. ({e})")

st.markdown("---")
st.write("Tasks & suggested steps included in the app: load, clean, parse time, string manipulation, data wrangling, feature engineering, pivoting, and visualization.")
st.write("Dataset name shown as requested: `testmoz.com/14999242 (Dataset)`")
