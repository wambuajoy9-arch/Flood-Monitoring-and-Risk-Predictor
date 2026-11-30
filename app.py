"""
Nairobi Flood Watch - ward-level flood risk predictor.

Run with:  streamlit run app.py

Files expected in the same folder as this script:
    Nairobi_wards.geojson              (ward boundaries)
    Nairobi_rivers.geojson             (rivers, streams and drains)
    nairobi_flood_xgb_model.joblib     (trained XGBoost model)
Optional:
    Nairobi_rainfall_engineered.csv    (history; used to estimate rain_anomaly)
    nairobi_live_forecast.csv          (live forecast for the "forecast data file" mode)
"""
from __future__ import annotations

import inspect
import json
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from shapely.geometry import shape
from shapely.ops import unary_union

st.set_page_config(page_title="Nairobi Flood Watch", page_icon="🌊", layout="wide")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
WARDS_PATH = BASE_DIR / "Nairobi_wards.geojson"
RIVERS_PATH = BASE_DIR / "Nairobi_rivers.geojson"
MODEL_PATH = BASE_DIR / "nairobi_flood_xgb_model.joblib"
FORECAST_INPUT_CSV = BASE_DIR / "nairobi_live_forecast.csv"
HISTORY_CSV = BASE_DIR / "Nairobi_rainfall_engineered.csv"

WARD_COL = "ward"          # readable ward name in the wards GeoJSON
RAIN_COLS = ["rain_mm", "rain_3day_mm", "rain_7day_mm"]
MAX_DAYS = 14
FLOOD_THRESHOLD = 0.5      # same cut-off used in the training notebook

# Risk bands (lower bound of each band is a multiple of 0.25).
LEVEL_NAMES = ["Low", "Moderate", "High", "Severe"]
LEVEL_ARR = np.array(LEVEL_NAMES)
LEVEL_COLOR = {"Low": "#2e9e5b", "Moderate": "#e0a21b", "High": "#e8702a", "Severe": "#cf2f3b"}
LEVEL_GRADIENT = {
    "Low": "linear-gradient(135deg,#17806a,#2aa6a0)",
    "Moderate": "linear-gradient(135deg,#b97a0c,#dba22f)",
    "High": "linear-gradient(135deg,#c9531a,#ee8a3a)",
    "Severe": "linear-gradient(135deg,#8f1229,#d63842)",
}
LEVEL_ADVICE = {
    "Low": "Little flood risk expected. Normal conditions, keep an eye on the forecast.",
    "Moderate": "Water may collect in low-lying areas and near drains. Take care on flooded roads.",
    "High": "Flash flooding is likely near rivers and in low-lying wards. Avoid crossing flowing water.",
    "Severe": "Severe flooding is likely. Stay away from riverbanks and follow county and KMD alerts.",
}
DISCRETE_SCALE = [
    [0.00, LEVEL_COLOR["Low"]], [0.25, LEVEL_COLOR["Low"]],
    [0.25, LEVEL_COLOR["Moderate"]], [0.50, LEVEL_COLOR["Moderate"]],
    [0.50, LEVEL_COLOR["High"]], [0.75, LEVEL_COLOR["High"]],
    [0.75, LEVEL_COLOR["Severe"]], [1.00, LEVEL_COLOR["Severe"]],
]

# Example inputs so the app can be demonstrated quickly. Values are illustrative.
SCENARIOS = {
    "Dry spell": {"warmup": [0, 0, 0, 0, 0, 0], "daily": [0, 0, 0.2, 0, 0, 0, 1.0]},
    "Moderate rains": {"warmup": [1, 2, 3, 1, 0, 2], "daily": [2, 5, 12, 8, 3, 15, 6]},
    "Heavy storm": {"warmup": [3, 5, 8, 4, 6, 9], "daily": [10, 25, 48, 62, 35, 20, 12]},
}

# st.plotly_chart takes `width="stretch"` in recent Streamlit, `use_container_width` in older ones.
STRETCH = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.plotly_chart).parameters
    else {"use_container_width": True}
)

st.markdown(
    """<style>
.block-container{padding-top:1.4rem;max-width:1250px}
.hero{border-radius:26px;padding:28px 34px;color:#fff;box-shadow:0 10px 30px rgba(0,0,0,.18);margin:.5rem 0 1rem}
.hero-top{font-size:1rem;opacity:.92}
.hero-main{display:flex;align-items:center;gap:24px;margin:8px 0;flex-wrap:wrap}
.hero-pct{font-size:5.2rem;font-weight:700;line-height:1;letter-spacing:-2px}
.hero-level{font-size:1.9rem;font-weight:650;line-height:1.15}
.hero-sub{opacity:.88;font-size:.95rem}
.hero-meta{display:flex;gap:10px;flex-wrap:wrap;margin-top:10px}
.hero-meta span{background:rgba(255,255,255,.2);border-radius:999px;padding:5px 14px;font-size:.92rem}
.hero-advice{margin-top:14px;font-size:1rem;opacity:.96;max-width:60ch}
.day{border-radius:18px;padding:14px 6px;text-align:center;background:rgba(128,128,128,.12);margin-bottom:6px}
.day .d1{font-weight:650}
.day .d2{opacity:.7;font-size:.85rem}
.day .icon{font-size:2rem;margin:6px 0 2px}
.day .mm{font-size:.9rem;opacity:.85}
.pill{display:inline-block;margin-top:8px;padding:3px 10px;border-radius:999px;color:#fff;font-size:.8rem;font-weight:600}
.lvl{border-radius:14px;padding:12px 16px;background:rgba(128,128,128,.12)}
.lvl .n{font-size:1.8rem;font-weight:700;line-height:1.1}
.lvl .t{opacity:.75}
</style>""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Loading: geography, model, climatology
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Reading Nairobi wards and rivers...")
def load_geo():
    """Ward table (with river-proximity factor), ward GeoJSON, river lines and map centre."""
    wards_gj = json.loads(WARDS_PATH.read_text(encoding="utf-8"))
    rivers_gj = json.loads(RIVERS_PATH.read_text(encoding="utf-8"))

    river_geoms, r_lon, r_lat = [], [], []
    for ft in rivers_gj.get("features", []):
        g = ft.get("geometry")
        if not g:
            continue
        river_geoms.append(shape(g))
        if g["type"] == "LineString":
            lines = [g["coordinates"]]
        elif g["type"] == "MultiLineString":
            lines = g["coordinates"]
        else:
            lines = []
        for line in lines:
            r_lon += [c[0] for c in line] + [None]
            r_lat += [c[1] for c in line] + [None]
    river_union = unary_union(river_geoms)

    items, feats, geoms = [], [], []
    for ft in wards_gj.get("features", []):
        raw = ft.get("geometry")
        if not raw:
            continue
        props = ft.get("properties", {})
        geom = shape(raw)
        dist_km = geom.centroid.distance(river_union) * 111.0   # degrees -> km (approx.)
        intersects = bool(geom.intersects(river_union))
        factor = 0.90 + 0.22 / (1.0 + dist_km)
        if intersects:
            factor *= 1.05
        factor = float(np.clip(factor, 0.85, 1.15))

        wid = str(len(items))
        items.append({
            "ward_id": wid,
            "ward": str(props.get(WARD_COL, "Unknown")),
            "wardcode": str(props.get("wardcode", "")),
            "constituency": str(props.get("const", "")),
            "intersects_river": intersects,
            "dist_to_river_km": round(dist_km, 2),
            "river_risk_factor": round(factor, 3),
        })
        feats.append({"type": "Feature", "id": wid, "geometry": raw, "properties": {}})
        geoms.append(geom)

    minx, miny, maxx, maxy = unary_union(geoms).bounds
    center = {"lat": (miny + maxy) / 2, "lon": (minx + maxx) / 2}
    geojson = {"type": "FeatureCollection", "features": feats}
    return pd.DataFrame(items), geojson, r_lon, r_lat, center


@st.cache_resource(show_spinner="Loading flood model...")
def load_model():
    model = joblib.load(MODEL_PATH)
    return model, list(model.feature_names_in_)


@st.cache_data
def load_climatology():
    """Monthly rainfall statistics from the history file, used to estimate `rain_anomaly`.

    The training notebook does not show how rain_anomaly was calculated, so the app tests
    a few common definitions against the history file and keeps the closest match.
    """
    if not HISTORY_CSV.exists():
        return None
    df = pd.read_csv(HISTORY_CSV)
    if "rain_mm" not in df.columns:
        return None
    if "month" in df.columns:
        m = df["month"]
    elif "date" in df.columns:
        m = pd.to_datetime(df["date"], errors="coerce").dt.month
    else:
        return None

    g = df.groupby(m)["rain_mm"]
    mean, std = g.mean(), g.std().replace(0, np.nan)
    stats = {"rain_mean": mean.to_dict(), "rain_std": std.to_dict()}
    cands = {
        "daily_deviation": df["rain_mm"] - m.map(mean),
        "daily_zscore": (df["rain_mm"] - m.map(mean)) / m.map(std),
    }
    if "rain_7day_sum" in df.columns:
        s7 = df.groupby(m)["rain_7day_sum"].mean()
        stats["sum7_mean"] = s7.to_dict()
        cands["sum7_deviation"] = df["rain_7day_sum"] - m.map(s7)

    method, mae = "daily_deviation", None
    if "rain_anomaly" in df.columns:
        errs = {k: float((v - df["rain_anomaly"]).abs().mean()) for k, v in cands.items()}
        method = min(errs, key=lambda k: errs[k] if pd.notna(errs[k]) else np.inf)
        mae = errs[method]
    return {"stats": stats, "method": method, "mae": mae}


# ----------------------------------------------------------------------------
# Inputs -> model features
# ----------------------------------------------------------------------------
def scenario_table(name: str) -> pd.DataFrame:
    s = SCENARIOS[name]
    daily = pd.Series(s["warmup"] + s["daily"], dtype=float)
    r3 = daily.rolling(3, min_periods=1).sum()
    r7 = daily.rolling(7, min_periods=1).sum()
    start = date.today()
    return pd.DataFrame({
        "date": [start + timedelta(days=i) for i in range(7)],
        "rain_mm": daily.iloc[6:].values,
        "rain_3day_mm": r3.iloc[6:].values,
        "rain_7day_mm": r7.iloc[6:].values,
    }).round(1)


def autofill_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Fill 3-day and 7-day totals from the daily values (assumes no rain before the first date)."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date"]).sort_values("date")
    d["rain_mm"] = pd.to_numeric(d["rain_mm"], errors="coerce").fillna(0.0)
    if d.empty:
        return df
    s = d.drop_duplicates("date", keep="last").set_index("date")["rain_mm"]
    full = s.reindex(pd.date_range(s.index.min(), s.index.max())).fillna(0.0)
    d["rain_3day_mm"] = d["date"].map(full.rolling(3, min_periods=1).sum()).round(1)
    d["rain_7day_mm"] = d["date"].map(full.rolling(7, min_periods=1).sum()).round(1)
    d["date"] = d["date"].dt.date
    return d[["date"] + RAIN_COLS].reset_index(drop=True)


def clean_manual(df: pd.DataFrame):
    notes = []
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    for c in RAIN_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["date"])
    incomplete = d[RAIN_COLS].isna().any(axis=1)
    if incomplete.any():
        notes.append(f"{int(incomplete.sum())} row(s) skipped. Fill in all three rainfall values.")
    d = d[~incomplete]
    if d["date"].duplicated().any():
        notes.append("Some dates appear twice. The last entry for each date is used.")
    d = d.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    if len(d) > MAX_DAYS:
        notes.append(f"Only the first {MAX_DAYS} dates are used.")
        d = d.head(MAX_DAYS)
    d[RAIN_COLS] = d[RAIN_COLS].clip(lower=0)
    bad = (d["rain_3day_mm"] + 0.05 < d["rain_mm"]) | (d["rain_7day_mm"] + 0.05 < d["rain_3day_mm"])
    if bad.any():
        when = ", ".join(d.loc[bad, "date"].dt.strftime("%d %b"))
        notes.append(
            f"Check {when}: the 3-day total can't be smaller than the day's rain, "
            "and the 7-day total can't be smaller than the 3-day total."
        )
    return d, notes


def estimate_anomaly(days: pd.DataFrame, clim) -> pd.Series:
    if clim is None:
        return pd.Series(0.0, index=days.index)
    m = days["date"].dt.month
    s, method = clim["stats"], clim["method"]
    mean, std = m.map(s["rain_mean"]), m.map(s["rain_std"])
    if method == "sum7_deviation":
        a = days["rain_7day_mm"] - m.map(s["sum7_mean"])
    elif method == "daily_zscore":
        a = (days["rain_mm"] - mean) / std
    else:
        a = days["rain_mm"] - mean
    return a.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build_features(days: pd.DataFrame, clim, feature_cols: list[str]) -> pd.DataFrame:
    """Map the user's inputs onto the columns the model was trained on.

    The model was trained on lag-1 features (prev_rain_mm, prev_rain_7day_sum, ...), so the
    entered values are used as the latest observed conditions going into the day.
    """
    f = pd.DataFrame({"month": days["date"].dt.month})
    sources = {
        "rain_mm": days["rain_mm"],
        "rain_3day_sum": days["rain_3day_mm"],
        "rain_7day_sum": days["rain_7day_mm"],
        "rain_anomaly": estimate_anomaly(days, clim),
    }
    for name, series in sources.items():
        f[name] = series
        f[f"prev_{name}"] = series
    missing = [c for c in feature_cols if c not in f.columns]
    if missing:
        raise ValueError(f"The model expects features this app cannot supply: {missing}")
    return f[feature_cols].astype(float)


def days_from_dataset(feature_cols: list[str]):
    """Same logic as the 7-day forecast script: last 7 complete rows of the weather file."""
    src = FORECAST_INPUT_CSV if FORECAST_INPUT_CSV.exists() else HISTORY_CSV
    if not src.exists():
        raise FileNotFoundError("No forecast or history CSV found next to app.py.")
    df = pd.read_csv(src)
    for col in ["rain_mm", "rain_3day_sum", "rain_7day_sum", "rain_anomaly"]:
        if f"prev_{col}" not in df.columns and col in df.columns:
            df[f"prev_{col}"] = df[col].shift(1)
    ready = df.dropna(subset=feature_cols).tail(7).reset_index(drop=True)
    if ready.empty:
        raise ValueError("The data file has no complete rows for the model's features.")
    if "date" in ready.columns:
        dates = pd.to_datetime(ready["date"], errors="coerce")
    else:
        dates = pd.Series(pd.date_range(date.today(), periods=len(ready)), index=ready.index)

    def col(name):
        return ready[name] if name in ready.columns else np.nan

    days = pd.DataFrame({
        "date": dates,
        "rain_mm": col("rain_mm"),
        "rain_3day_mm": col("rain_3day_sum"),
        "rain_7day_mm": col("rain_7day_sum"),
    }, index=ready.index)
    return days, ready[feature_cols].astype(float), src.name


def ward_forecast(days: pd.DataFrame, base: np.ndarray, wards: pd.DataFrame) -> pd.DataFrame:
    d = days.copy()
    d["day_idx"] = np.arange(len(d))
    d["base_prob"] = base
    f = d.merge(wards, how="cross")
    f["flood_probability"] = (f["base_prob"] * f["river_risk_factor"]).clip(0, 1)
    idx = np.minimum((f["flood_probability"].to_numpy() // 0.25).astype(int), 3)
    f["risk_level"] = LEVEL_ARR[idx]
    f["predicted_class"] = (f["flood_probability"] >= FLOOD_THRESHOLD).astype(int)
    f["flood_class"] = np.where(f["predicted_class"] == 1, "Flood", "Non-Flood")
    return f


# ----------------------------------------------------------------------------
# Small display helpers
# ----------------------------------------------------------------------------
def level_of(p: float) -> str:
    return LEVEL_NAMES[min(int(np.clip(p, 0, 1) // 0.25), 3)]


def fmt_mm(v) -> str:
    return "-" if pd.isna(v) else f"{v:,.1f} mm"


def rain_icon(mm) -> str:
    if pd.isna(mm):
        return "⛅"
    return "☀️" if mm < 1 else "🌤️" if mm < 5 else "🌦️" if mm < 15 else "🌧️" if mm < 40 else "⛈️"


def hero_html(day, prob, level, n_high, top_ward, top_prob) -> str:
    return (
        f'<div class="hero" style="background:{LEVEL_GRADIENT[level]}">'
        f'<div class="hero-top">📍 Nairobi County, {day["date"]:%A %d %B %Y}</div>'
        f'<div class="hero-main"><div class="hero-pct">{prob * 100:.0f}%</div>'
        f'<div><div class="hero-level">{level} flood risk</div>'
        f'<div class="hero-sub">{n_high} wards at High or Severe. '
        f'Highest: {top_ward} ({top_prob * 100:.0f}%)</div></div></div>'
        f'<div class="hero-meta"><span>{rain_icon(day["rain_mm"])} {fmt_mm(day["rain_mm"])} that day</span>'
        f'<span>3-day {fmt_mm(day["rain_3day_mm"])}</span>'
        f'<span>7-day {fmt_mm(day["rain_7day_mm"])}</span></div>'
        f'<div class="hero-advice">{LEVEL_ADVICE[level]}</div></div>'
    )


def day_card_html(day, prob, selected) -> str:
    lvl = level_of(prob)
    outline = f' style="outline:2px solid {LEVEL_COLOR[lvl]}"' if selected else ""
    return (
        f'<div class="day"{outline}><div class="d1">{day["date"]:%a}</div>'
        f'<div class="d2">{day["date"]:%d %b}</div><div class="icon">{rain_icon(day["rain_mm"])}</div>'
        f'<div class="mm">{fmt_mm(day["rain_mm"])}</div>'
        f'<span class="pill" style="background:{LEVEL_COLOR[lvl]}">{prob * 100:.0f}% {lvl}</span></div>'
    )


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
missing_files = [p.name for p in (WARDS_PATH, RIVERS_PATH, MODEL_PATH) if not p.exists()]
if missing_files:
    st.error(
        "Missing files next to app.py: " + ", ".join(missing_files)
        + ". Copy them into the same folder as app.py and rerun."
    )
    st.stop()

wards_df, ward_geojson, river_lon, river_lat, map_center = load_geo()
model, feature_cols = load_model()
clim = load_climatology()

if "input_df" not in st.session_state:
    st.session_state.input_df = scenario_table("Moderate rains")
    st.session_state.editor_ver = 0
    st.session_state.sel_day = 0

st.markdown("# 🌊 Nairobi Flood Watch")
st.caption("Ward-level flood risk from rainfall, using an XGBoost model and distance to rivers.")

# ---- Rainfall input ---------------------------------------------------------
notes: list[str] = []
with st.container(border=True):
    st.subheader("Rainfall input")
    mode = st.radio(
        "Data source",
        ["Enter rainfall manually", "Use forecast data file"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode == "Enter rainfall manually":
        st.caption(
            "Add the dates you want and the rainfall for each: that day, the last 3 days "
            "and the last 7 days (all in mm). Use the + row at the bottom to add dates."
        )
        cols = st.columns(len(SCENARIOS) + 1)
        for c, name in zip(cols, SCENARIOS):
            if c.button(f"Load: {name}", key=f"sc_{name}"):
                st.session_state.input_df = scenario_table(name)
                st.session_state.editor_ver += 1
                st.session_state.sel_day = 0
                st.rerun()

        edited = st.data_editor(
            st.session_state.input_df,
            key=f"editor_{st.session_state.editor_ver}",
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "date": st.column_config.DateColumn("Date", required=True, format="DD MMM YYYY"),
                "rain_mm": st.column_config.NumberColumn("Rain that day (mm)", min_value=0.0, max_value=500.0, step=0.1, format="%.1f"),
                "rain_3day_mm": st.column_config.NumberColumn("3-day rain (mm)", min_value=0.0, max_value=1000.0, step=0.1, format="%.1f"),
                "rain_7day_mm": st.column_config.NumberColumn("7-day rain (mm)", min_value=0.0, max_value=2000.0, step=0.1, format="%.1f"),
            },
        )
        if st.button("Fill 3-day and 7-day totals from the daily values"):
            st.session_state.input_df = autofill_totals(edited)
            st.session_state.editor_ver += 1
            st.rerun()
        st.caption("Auto-fill assumes no rain before the first date in the table.")
        days, notes = clean_manual(edited)
        source_name = None
    else:
        days = None

for n in notes:
    st.warning(n)

try:
    if mode == "Enter rainfall manually":
        if days.empty:
            st.info("Add at least one date with all three rainfall values to see the forecast.")
            st.stop()
        X = build_features(days, clim, feature_cols)
    else:
        days, X, source_name = days_from_dataset(feature_cols)
        st.caption(f"Using the last {len(days)} complete days from {source_name}.")
    base = model.predict_proba(X)[:, 1]
except Exception as exc:  # show a readable message instead of a stack trace
    st.error(f"Could not run the forecast: {exc}")
    st.stop()

forecast = ward_forecast(days, base, wards_df)
n_days = len(days)
sel = min(st.session_state.get("sel_day", 0), n_days - 1)

# ---- Hero for the selected day ---------------------------------------------
w = forecast[forecast["day_idx"] == sel].copy()
top = w.loc[w["flood_probability"].idxmax()]
n_high = int(w["risk_level"].isin(["High", "Severe"]).sum())
st.markdown(
    hero_html(days.iloc[sel], float(base[sel]), level_of(float(base[sel])), n_high, top["ward"], top["flood_probability"]),
    unsafe_allow_html=True,
)

# ---- Day strip --------------------------------------------------------------
for start in range(0, n_days, 7):
    cols = st.columns(min(7, n_days - start))
    for j, col in enumerate(cols):
        i = start + j
        with col:
            st.markdown(day_card_html(days.iloc[i], float(base[i]), i == sel), unsafe_allow_html=True)
            if st.button("Viewing" if i == sel else "View", key=f"day_{i}", type="primary" if i == sel else "secondary"):
                st.session_state.sel_day = i
                st.rerun()

# ---- Range across wards -----------------------------------------------------
st.subheader(f"Wards on {days.iloc[sel]['date']:%A %d %B}")
counts = w["risk_level"].value_counts().reindex(LEVEL_NAMES, fill_value=0)
for col, name in zip(st.columns(4), LEVEL_NAMES):
    col.markdown(
        f'<div class="lvl" style="border-left:6px solid {LEVEL_COLOR[name]}">'
        f'<div class="n">{int(counts[name])}</div><div class="t">{name}</div></div>',
        unsafe_allow_html=True,
    )
lo, hi = w.loc[w["flood_probability"].idxmin()], w.loc[w["flood_probability"].idxmax()]
st.caption(
    f"Ward probabilities range from {lo['flood_probability'] * 100:.1f}% ({lo['ward']}) "
    f"to {hi['flood_probability'] * 100:.1f}% ({hi['ward']}), median {w['flood_probability'].median() * 100:.1f}%."
)

tab_map, tab_rank, tab_ward, tab_about = st.tabs(["Risk map", "Ward ranking", "Ward detail", "About the model"])

# ---- Map --------------------------------------------------------------------
with tab_map:
    stretch = st.toggle("Stretch colours to this day's range (shows small differences between wards)", value=False)
    if stretch:
        vmin = float(w["flood_probability"].min())
        vmax = max(float(w["flood_probability"].max()), vmin + 0.02)
        scale, rng = "OrRd", (max(0.0, vmin - 0.005), min(1.0, vmax + 0.005))
    else:
        scale, rng = DISCRETE_SCALE, (0, 1)

    fig = px.choropleth_map(
        w, geojson=ward_geojson, locations="ward_id", color="flood_probability",
        color_continuous_scale=scale, range_color=rng, map_style="carto-positron",
        zoom=9.6, center=map_center, opacity=0.75, hover_name="ward",
        hover_data={"ward_id": False, "constituency": True, "flood_probability": ":.1%",
                    "risk_level": True, "dist_to_river_km": True},
        labels={"flood_probability": "Flood probability", "risk_level": "Risk level",
                "constituency": "Constituency", "dist_to_river_km": "Distance to river (km)"},
    )
    fig.add_trace(go.Scattermap(lon=river_lon, lat=river_lat, mode="lines",
                                line=dict(width=1.2, color="#1565c0"), name="Rivers", hoverinfo="skip"))
    colorbar = dict(title="Flood risk", tickformat=".0%")
    if not stretch:
        colorbar.update(tickvals=[0.125, 0.375, 0.625, 0.875], ticktext=LEVEL_NAMES)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=620, coloraxis_colorbar=colorbar,
                      legend=dict(x=0.01, y=0.99))
    st.plotly_chart(fig, **STRETCH)

# ---- Ranking ----------------------------------------------------------------
with tab_rank:
    c1, c2 = st.columns([2, 3])
    query = c1.text_input("Search ward or constituency")
    chosen = c2.multiselect("Risk level", LEVEL_NAMES, default=LEVEL_NAMES)
    tbl = w[w["risk_level"].isin(chosen)]
    if query:
        hit = (tbl["ward"].str.contains(query, case=False, na=False, regex=False)
               | tbl["constituency"].str.contains(query, case=False, na=False, regex=False))
        tbl = tbl[hit]
    tbl = tbl.sort_values("flood_probability", ascending=False).copy()
    tbl["Flood probability (%)"] = (tbl["flood_probability"] * 100).round(1)
    st.dataframe(
        tbl[["ward", "constituency", "Flood probability (%)", "risk_level", "intersects_river", "dist_to_river_km"]],
        hide_index=True,
        column_config={
            "ward": "Ward",
            "constituency": "Constituency",
            "Flood probability (%)": st.column_config.ProgressColumn("Flood probability (%)", min_value=0, max_value=100, format="%.1f"),
            "risk_level": "Risk level",
            "intersects_river": "Crossed by river",
            "dist_to_river_km": "Distance to river (km)",
        },
    )
    export = forecast.assign(date=forecast["date"].dt.strftime("%Y-%m-%d"))[
        ["day_idx", "date", "ward", "wardcode", "constituency", "intersects_river", "dist_to_river_km",
         "flood_probability", "risk_level", "predicted_class", "flood_class"]
    ].rename(columns={"day_idx": "day_in_cycle"})
    export["day_in_cycle"] += 1
    st.download_button("Download full forecast (CSV)", export.to_csv(index=False).encode("utf-8"),
                       file_name="nairobi_ward_forecast.csv", mime="text/csv")

# ---- Ward detail ------------------------------------------------------------
with tab_ward:
    lookup = wards_df.set_index("ward_id")
    order = wards_df.sort_values("ward")["ward_id"].tolist()
    wid = st.selectbox("Choose a ward", order,
                       format_func=lambda i: f"{lookup.loc[i, 'ward']} ({lookup.loc[i, 'constituency']})")
    info = lookup.loc[wid]
    wf = forecast[forecast["ward_id"] == wid].sort_values("day_idx")
    labels = wf["date"].dt.strftime("%a %d %b")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Constituency", info["constituency"] or "-")
    m2.metric("Distance to river", f"{info['dist_to_river_km']:.2f} km")
    m3.metric("Crossed by a river", "Yes" if info["intersects_river"] else "No")
    m4.metric("Peak probability", f"{wf['flood_probability'].max() * 100:.0f}%")

    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    fig2.add_trace(go.Bar(x=labels, y=wf["rain_mm"], name="Rain that day (mm)", marker_color="rgba(21,101,192,.35)"),
                   secondary_y=True)
    fig2.add_trace(go.Scatter(x=labels, y=wf["flood_probability"], mode="lines+markers", name="Flood probability",
                              line=dict(color=LEVEL_COLOR["High"], width=3)), secondary_y=False)
    fig2.add_trace(go.Scatter(x=labels, y=[FLOOD_THRESHOLD] * len(labels), mode="lines", name="Flood threshold (50%)",
                              line=dict(color="gray", dash="dash")), secondary_y=False)
    fig2.update_yaxes(title_text="Flood probability", range=[0, 1], tickformat=".0%", secondary_y=False)
    fig2.update_yaxes(title_text="Rain (mm)", rangemode="tozero", showgrid=False, secondary_y=True)
    fig2.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig2, **STRETCH)

# ---- About ------------------------------------------------------------------
with tab_about:
    st.markdown(
        f"""
**How the forecast works**

1. Your rainfall inputs are converted into the features the XGBoost model was trained on:
   `{", ".join(feature_cols)}`.
2. The model returns a citywide flood probability for each date. This is the large figure at the top.
3. Each ward's probability is the citywidecopilotcat << 'EOF' > app.py
"""
Nairobi Flood Watch - ward-level flood risk predictor.

Run with:  streamlit run app.py

Files expected in the same folder as this script:
    Nairobi_wards.geojson              (ward boundaries)
    Nairobi_rivers.geojson             (rivers, streams and drains)
    nairobi_flood_xgb_model.joblib     (trained XGBoost model)
Optional:
    Nairobi_rainfall_engineered.csv    (history; used to estimate rain_anomaly)
    nairobi_live_forecast.csv          (live forecast for the "forecast data file" mode)
"""
from __future__ import annotations

import inspect
import json
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from shapely.geometry import shape
from shapely.ops import unary_union

st.set_page_config(page_title="Nairobi Flood Watch", page_icon="🌊", layout="wide")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
WARDS_PATH = BASE_DIR / "Nairobi_wards.geojson"
RIVERS_PATH = BASE_DIR / "Nairobi_rivers.geojson"
MODEL_PATH = BASE_DIR / "nairobi_flood_xgb_model.joblib"
FORECAST_INPUT_CSV = BASE_DIR / "nairobi_live_forecast.csv"
HISTORY_CSV = BASE_DIR / "Nairobi_rainfall_engineered.csv"

WARD_COL = "ward"          # readable ward name in the wards GeoJSON
RAIN_COLS = ["rain_mm", "rain_3day_mm", "rain_7day_mm"]
MAX_DAYS = 14
FLOOD_THRESHOLD = 0.5      # same cut-off used in the training notebook

# Risk bands (lower bound of each band is a multiple of 0.25).
LEVEL_NAMES = ["Low", "Moderate", "High", "Severe"]
LEVEL_ARR = np.array(LEVEL_NAMES)
LEVEL_COLOR = {"Low": "#2e9e5b", "Moderate": "#e0a21b", "High": "#e8702a", "Severe": "#cf2f3b"}
LEVEL_GRADIENT = {
    "Low": "linear-gradient(135deg,#17806a,#2aa6a0)",
    "Moderate": "linear-gradient(135deg,#b97a0c,#dba22f)",
    "High": "linear-gradient(135deg,#c9531a,#ee8a3a)",
    "Severe": "linear-gradient(135deg,#8f1229,#d63842)",
}
LEVEL_ADVICE = {
    "Low": "Little flood risk expected. Normal conditions, keep an eye on the forecast.",
    "Moderate": "Water may collect in low-lying areas and near drains. Take care on flooded roads.",
    "High": "Flash flooding is likely near rivers and in low-lying wards. Avoid crossing flowing water.",
    "Severe": "Severe flooding is likely. Stay away from riverbanks and follow county and KMD alerts.",
}
DISCRETE_SCALE = [
    [0.00, LEVEL_COLOR["Low"]], [0.25, LEVEL_COLOR["Low"]],
    [0.25, LEVEL_COLOR["Moderate"]], [0.50, LEVEL_COLOR["Moderate"]],
    [0.50, LEVEL_COLOR["High"]], [0.75, LEVEL_COLOR["High"]],
    [0.75, LEVEL_COLOR["Severe"]], [1.00, LEVEL_COLOR["Severe"]],
]

# Example inputs so the app can be demonstrated quickly. Values are illustrative.
SCENARIOS = {
    "Dry spell": {"warmup": [0, 0, 0, 0, 0, 0], "daily": [0, 0, 0.2, 0, 0, 0, 1.0]},
    "Moderate rains": {"warmup": [1, 2, 3, 1, 0, 2], "daily": [2, 5, 12, 8, 3, 15, 6]},
    "Heavy storm": {"warmup": [3, 5, 8, 4, 6, 9], "daily": [10, 25, 48, 62, 35, 20, 12]},
}

# st.plotly_chart takes `width="stretch"` in recent Streamlit, `use_container_width` in older ones.
STRETCH = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.plotly_chart).parameters
    else {"use_container_width": True}
)

st.markdown(
    """<style>
.block-container{padding-top:1.4rem;max-width:1250px}
.hero{border-radius:26px;padding:28px 34px;color:#fff;box-shadow:0 10px 30px rgba(0,0,0,.18);margin:.5rem 0 1rem}
.hero-top{font-size:1rem;opacity:.92}
.hero-main{display:flex;align-items:center;gap:24px;margin:8px 0;flex-wrap:wrap}
.hero-pct{font-size:5.2rem;font-weight:700;line-height:1;letter-spacing:-2px}
.hero-level{font-size:1.9rem;font-weight:650;line-height:1.15}
.hero-sub{opacity:.88;font-size:.95rem}
.hero-meta{display:flex;gap:10px;flex-wrap:wrap;margin-top:10px}
.hero-meta span{background:rgba(255,255,255,.2);border-radius:999px;padding:5px 14px;font-size:.92rem}
.hero-advice{margin-top:14px;font-size:1rem;opacity:.96;max-width:60ch}
.day{border-radius:18px;padding:14px 6px;text-align:center;background:rgba(128,128,128,.12);margin-bottom:6px}
.day .d1{font-weight:650}
.day .d2{opacity:.7;font-size:.85rem}
.day .icon{font-size:2rem;margin:6px 0 2px}
.day .mm{font-size:.9rem;opacity:.85}
.pill{display:inline-block;margin-top:8px;padding:3px 10px;border-radius:999px;color:#fff;font-size:.8rem;font-weight:600}
.lvl{border-radius:14px;padding:12px 16px;background:rgba(128,128,128,.12)}
.lvl .n{font-size:1.8rem;font-weight:700;line-height:1.1}
.lvl .t{opacity:.75}
</style>""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Loading: geography, model, climatology
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Reading Nairobi wards and rivers...")
def load_geo():
    """Ward table (with river-proximity factor), ward GeoJSON, river lines and map centre."""
    wards_gj = json.loads(WARDS_PATH.read_text(encoding="utf-8"))
    rivers_gj = json.loads(RIVERS_PATH.read_text(encoding="utf-8"))

    river_geoms, r_lon, r_lat = [], [], []
    for ft in rivers_gj.get("features", []):
        g = ft.get("geometry")
        if not g:
            continue
        river_geoms.append(shape(g))
        if g["type"] == "LineString":
            lines = [g["coordinates"]]
        elif g["type"] == "MultiLineString":
            lines = g["coordinates"]
        else:
            lines = []
        for line in lines:
            r_lon += [c[0] for c in line] + [None]
            r_lat += [c[1] for c in line] + [None]
    river_union = unary_union(river_geoms)

    items, feats, geoms = [], [], []
    for ft in wards_gj.get("features", []):
        raw = ft.get("geometry")
        if not raw:
            continue
        props = ft.get("properties", {})
        geom = shape(raw)
        dist_km = geom.centroid.distance(river_union) * 111.0   # degrees -> km (approx.)
        intersects = bool(geom.intersects(river_union))
        factor = 0.90 + 0.22 / (1.0 + dist_km)
        if intersects:
            factor *= 1.05
        factor = float(np.clip(factor, 0.85, 1.15))

        wid = str(len(items))
        items.append({
            "ward_id": wid,
            "ward": str(props.get(WARD_COL, "Unknown")),
            "wardcode": str(props.get("wardcode", "")),
            "constituency": str(props.get("const", "")),
            "intersects_river": intersects,
            "dist_to_river_km": round(dist_km, 2),
            "river_risk_factor": round(factor, 3),
        })
        feats.append({"type": "Feature", "id": wid, "geometry": raw, "properties": {}})
        geoms.append(geom)

    minx, miny, maxx, maxy = unary_union(geoms).bounds
    center = {"lat": (miny + maxy) / 2, "lon": (minx + maxx) / 2}
    geojson = {"type": "FeatureCollection", "features": feats}
    return pd.DataFrame(items), geojson, r_lon, r_lat, center


@st.cache_resource(show_spinner="Loading flood model...")
def load_model():
    model = joblib.load(MODEL_PATH)
    return model, list(model.feature_names_in_)


@st.cache_data
def load_climatology():
    """Monthly rainfall statistics from the history file, used to estimate `rain_anomaly`.

    The training notebook does not show how rain_anomaly was calculated, so the app tests
    a few common definitions against the history file and keeps the closest match.
    """
    if not HISTORY_CSV.exists():
        return None
    df = pd.read_csv(HISTORY_CSV)
    if "rain_mm" not in df.columns:
        return None
    if "month" in df.columns:
        m = df["month"]
    elif "date" in df.columns:
        m = pd.to_datetime(df["date"], errors="coerce").dt.month
    else:
        return None

    g = df.groupby(m)["rain_mm"]
    mean, std = g.mean(), g.std().replace(0, np.nan)
    stats = {"rain_mean": mean.to_dict(), "rain_std": std.to_dict()}
    cands = {
        "daily_deviation": df["rain_mm"] - m.map(mean),
        "daily_zscore": (df["rain_mm"] - m.map(mean)) / m.map(std),
    }
    if "rain_7day_sum" in df.columns:
        s7 = df.groupby(m)["rain_7day_sum"].mean()
        stats["sum7_mean"] = s7.to_dict()
        cands["sum7_deviation"] = df["rain_7day_sum"] - m.map(s7)

    method, mae = "daily_deviation", None
    if "rain_anomaly" in df.columns:
        errs = {k: float((v - df["rain_anomaly"]).abs().mean()) for k, v in cands.items()}
        method = min(errs, key=lambda k: errs[k] if pd.notna(errs[k]) else np.inf)
        mae = errs[method]
    return {"stats": stats, "method": method, "mae": mae}


# ----------------------------------------------------------------------------
# Inputs -> model features
# ----------------------------------------------------------------------------
def scenario_table(name: str) -> pd.DataFrame:
    s = SCENARIOS[name]
    daily = pd.Series(s["warmup"] + s["daily"], dtype=float)
    r3 = daily.rolling(3, min_periods=1).sum()
    r7 = daily.rolling(7, min_periods=1).sum()
    start = date.today()
    return pd.DataFrame({
        "date": [start + timedelta(days=i) for i in range(7)],
        "rain_mm": daily.iloc[6:].values,
        "rain_3day_mm": r3.iloc[6:].values,
        "rain_7day_mm": r7.iloc[6:].values,
    }).round(1)


def autofill_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Fill 3-day and 7-day totals from the daily values (assumes no rain before the first date)."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date"]).sort_values("date")
    d["rain_mm"] = pd.to_numeric(d["rain_mm"], errors="coerce").fillna(0.0)
    if d.empty:
        return df
    s = d.drop_duplicates("date", keep="last").set_index("date")["rain_mm"]
    full = s.reindex(pd.date_range(s.index.min(), s.index.max())).fillna(0.0)
    d["rain_3day_mm"] = d["date"].map(full.rolling(3, min_periods=1).sum()).round(1)
    d["rain_7day_mm"] = d["date"].map(full.rolling(7, min_periods=1).sum()).round(1)
    d["date"] = d["date"].dt.date
    return d[["date"] + RAIN_COLS].reset_index(drop=True)


def clean_manual(df: pd.DataFrame):
    notes = []
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    for c in RAIN_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["date"])
    incomplete = d[RAIN_COLS].isna().any(axis=1)
    if incomplete.any():
        notes.append(f"{int(incomplete.sum())} row(s) skipped. Fill in all three rainfall values.")
    d = d[~incomplete]
    if d["date"].duplicated().any():
        notes.append("Some dates appear twice. The last entry for each date is used.")
    d = d.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    if len(d) > MAX_DAYS:
        notes.append(f"Only the first {MAX_DAYS} dates are used.")
        d = d.head(MAX_DAYS)
    d[RAIN_COLS] = d[RAIN_COLS].clip(lower=0)
    bad = (d["rain_3day_mm"] + 0.05 < d["rain_mm"]) | (d["rain_7day_mm"] + 0.05 < d["rain_3day_mm"])
    if bad.any():
        when = ", ".join(d.loc[bad, "date"].dt.strftime("%d %b"))
        notes.append(
            f"Check {when}: the 3-day total can't be smaller than the day's rain, "
            "and the 7-day total can't be smaller than the 3-day total."
        )
    return d, notes


def estimate_anomaly(days: pd.DataFrame, clim) -> pd.Series:
    if clim is None:
        return pd.Series(0.0, index=days.index)
    m = days["date"].dt.month
    s, method = clim["stats"], clim["method"]
    mean, std = m.map(s["rain_mean"]), m.map(s["rain_std"])
    if method == "sum7_deviation":
        a = days["rain_7day_mm"] - m.map(s["sum7_mean"])
    elif method == "daily_zscore":
        a = (days["rain_mm"] - mean) / std
    else:
        a = days["rain_mm"] - mean
    return a.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build_features(days: pd.DataFrame, clim, feature_cols: list[str]) -> pd.DataFrame:
    """Map the user's inputs onto the columns the model was trained on.

    The model was trained on lag-1 features (prev_rain_mm, prev_rain_7day_sum, ...), so the
    entered values are used as the latest observed conditions going into the day.
    """
    f = pd.DataFrame({"month": days["date"].dt.month})
    sources = {
        "rain_mm": days["rain_mm"],
        "rain_3day_sum": days["rain_3day_mm"],
        "rain_7day_sum": days["rain_7day_mm"],
        "rain_anomaly": estimate_anomaly(days, clim),
    }
    for name, series in sources.items():
        f[name] = series
        f[f"prev_{name}"] = series
    missing = [c for c in feature_cols if c not in f.columns]
    if missing:
        raise ValueError(f"The model expects features this app cannot supply: {missing}")
    return f[feature_cols].astype(float)


def days_from_dataset(feature_cols: list[str]):
    """Same logic as the 7-day forecast script: last 7 complete rows of the weather file."""
    src = FORECAST_INPUT_CSV if FORECAST_INPUT_CSV.exists() else HISTORY_CSV
    if not src.exists():
        raise FileNotFoundError("No forecast or history CSV found next to app.py.")
    df = pd.read_csv(src)
    for col in ["rain_mm", "rain_3day_sum", "rain_7day_sum", "rain_anomaly"]:
        if f"prev_{col}" not in df.columns and col in df.columns:
            df[f"prev_{col}"] = df[col].shift(1)
    ready = df.dropna(subset=feature_cols).tail(7).reset_index(drop=True)
    if ready.empty:
        raise ValueError("The data file has no complete rows for the model's features.")
    if "date" in ready.columns:
        dates = pd.to_datetime(ready["date"], errors="coerce")
    else:
        dates = pd.Series(pd.date_range(date.today(), periods=len(ready)), index=ready.index)

    def col(name):
        return ready[name] if name in ready.columns else np.nan

    days = pd.DataFrame({
        "date": dates,
        "rain_mm": col("rain_mm"),
        "rain_3day_mm": col("rain_3day_sum"),
        "rain_7day_mm": col("rain_7day_sum"),
    }, index=ready.index)
    return days, ready[feature_cols].astype(float), src.name


def ward_forecast(days: pd.DataFrame, base: np.ndarray, wards: pd.DataFrame) -> pd.DataFrame:
    d = days.copy()
    d["day_idx"] = np.arange(len(d))
    d["base_prob"] = base
    f = d.merge(wards, how="cross")
    f["flood_probability"] = (f["base_prob"] * f["river_risk_factor"]).clip(0, 1)
    idx = np.minimum((f["flood_probability"].to_numpy() // 0.25).astype(int), 3)
    f["risk_level"] = LEVEL_ARR[idx]
    f["predicted_class"] = (f["flood_probability"] >= FLOOD_THRESHOLD).astype(int)
    f["flood_class"] = np.where(f["predicted_class"] == 1, "Flood", "Non-Flood")
    return f


# ----------------------------------------------------------------------------
# Small display helpers
# ----------------------------------------------------------------------------
def level_of(p: float) -> str:
    return LEVEL_NAMES[min(int(np.clip(p, 0, 1) // 0.25), 3)]


def fmt_mm(v) -> str:
    return "-" if pd.isna(v) else f"{v:,.1f} mm"


def rain_icon(mm) -> str:
    if pd.isna(mm):
        return "⛅"
    return "☀️" if mm < 1 else "🌤️" if mm < 5 else "🌦️" if mm < 15 else "🌧️" if mm < 40 else "⛈️"


def hero_html(day, prob, level, n_high, top_ward, top_prob) -> str:
    return (
        f'<div class="hero" style="background:{LEVEL_GRADIENT[level]}">'
        f'<div class="hero-top">📍 Nairobi County, {day["date"]:%A %d %B %Y}</div>'
        f'<div class="hero-main"><div class="hero-pct">{prob * 100:.0f}%</div>'
        f'<div><div class="hero-level">{level} flood risk</div>'
        f'<div class="hero-sub">{n_high} wards at High or Severe. '
        f'Highest: {top_ward} ({top_prob * 100:.0f}%)</div></div></div>'
        f'<div class="hero-meta"><span>{rain_icon(day["rain_mm"])} {fmt_mm(day["rain_mm"])} that day</span>'
        f'<span>3-day {fmt_mm(day["rain_3day_mm"])}</span>'
        f'<span>7-day {fmt_mm(day["rain_7day_mm"])}</span></div>'
        f'<div class="hero-advice">{LEVEL_ADVICE[level]}</div></div>'
    )


def day_card_html(day, prob, selected) -> str:
    lvl = level_of(prob)
    outline = f' style="outline:2px solid {LEVEL_COLOR[lvl]}"' if selected else ""
    return (
        f'<div class="day"{outline}><div class="d1">{day["date"]:%a}</div>'
        f'<div class="d2">{day["date"]:%d %b}</div><div class="icon">{rain_icon(day["rain_mm"])}</div>'
        f'<div class="mm">{fmt_mm(day["rain_mm"])}</div>'
        f'<span class="pill" style="background:{LEVEL_COLOR[lvl]}">{prob * 100:.0f}% {lvl}</span></div>'
    )


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
missing_files = [p.name for p in (WARDS_PATH, RIVERS_PATH, MODEL_PATH) if not p.exists()]
if missing_files:
    st.error(
        "Missing files next to app.py: " + ", ".join(missing_files)
        + ". Copy them into the same folder as app.py and rerun."
    )
    st.stop()

wards_df, ward_geojson, river_lon, river_lat, map_center = load_geo()
model, feature_cols = load_model()
clim = load_climatology()

if "input_df" not in st.session_state:
    st.session_state.input_df = scenario_table("Moderate rains")
    st.session_state.editor_ver = 0
    st.session_state.sel_day = 0

st.markdown("# 🌊 Nairobi Flood Watch")
st.caption("Ward-level flood risk from rainfall, using an XGBoost model and distance to rivers.")

# ---- Rainfall input ---------------------------------------------------------
notes: list[str] = []
with st.container(border=True):
    st.subheader("Rainfall input")
    mode = st.radio(
        "Data source",
        ["Enter rainfall manually", "Use forecast data file"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode == "Enter rainfall manually":
        st.caption(
            "Add the dates you want and the rainfall for each: that day, the last 3 days "
            "and the last 7 days (all in mm). Use the + row at the bottom to add dates."
        )
        cols = st.columns(len(SCENARIOS) + 1)
        for c, name in zip(cols, SCENARIOS):
            if c.button(f"Load: {name}", key=f"sc_{name}"):
                st.session_state.input_df = scenario_table(name)
                st.session_state.editor_ver += 1
                st.session_state.sel_day = 0
                st.rerun()

        edited = st.data_editor(
            st.session_state.input_df,
            key=f"editor_{st.session_state.editor_ver}",
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "date": st.column_config.DateColumn("Date", required=True, format="DD MMM YYYY"),
                "rain_mm": st.column_config.NumberColumn("Rain that day (mm)", min_value=0.0, max_value=500.0, step=0.1, format="%.1f"),
                "rain_3day_mm": st.column_config.NumberColumn("3-day rain (mm)", min_value=0.0, max_value=1000.0, step=0.1, format="%.1f"),
                "rain_7day_mm": st.column_config.NumberColumn("7-day rain (mm)", min_value=0.0, max_value=2000.0, step=0.1, format="%.1f"),
            },
        )
        if st.button("Fill 3-day and 7-day totals from the daily values"):
            st.session_state.input_df = autofill_totals(edited)
            st.session_state.editor_ver += 1
            st.rerun()
        st.caption("Auto-fill assumes no rain before the first date in the table.")
        days, notes = clean_manual(edited)
        source_name = None
    else:
        days = None

for n in notes:
    st.warning(n)

try:
    if mode == "Enter rainfall manually":
        if days.empty:
            st.info("Add at least one date with all three rainfall values to see the forecast.")
            st.stop()
        X = build_features(days, clim, feature_cols)
    else:
        days, X, source_name = days_from_dataset(feature_cols)
        st.caption(f"Using the last {len(days)} complete days from {source_name}.")
    base = model.predict_proba(X)[:, 1]
except Exception as exc:  # show a readable message instead of a stack trace
    st.error(f"Could not run the forecast: {exc}")
    st.stop()

forecast = ward_forecast(days, base, wards_df)
n_days = len(days)
sel = min(st.session_state.get("sel_day", 0), n_days - 1)

# ---- Hero for the selected day ---------------------------------------------
w = forecast[forecast["day_idx"] == sel].copy()
top = w.loc[w["flood_probability"].idxmax()]
n_high = int(w["risk_level"].isin(["High", "Severe"]).sum())
st.markdown(
    hero_html(days.iloc[sel], float(base[sel]), level_of(float(base[sel])), n_high, top["ward"], top["flood_probability"]),
    unsafe_allow_html=True,
)

# ---- Day strip --------------------------------------------------------------
for start in range(0, n_days, 7):
    cols = st.columns(min(7, n_days - start))
    for j, col in enumerate(cols):
        i = start + j
        with col:
            st.markdown(day_card_html(days.iloc[i], float(base[i]), i == sel), unsafe_allow_html=True)
            if st.button("Viewing" if i == sel else "View", key=f"day_{i}", type="primary" if i == sel else "secondary"):
                st.session_state.sel_day = i
                st.rerun()

# ---- Range across wards -----------------------------------------------------
st.subheader(f"Wards on {days.iloc[sel]['date']:%A %d %B}")
counts = w["risk_level"].value_counts().reindex(LEVEL_NAMES, fill_value=0)
for col, name in zip(st.columns(4), LEVEL_NAMES):
    col.markdown(
        f'<div class="lvl" style="border-left:6px solid {LEVEL_COLOR[name]}">'
        f'<div class="n">{int(counts[name])}</div><div class="t">{name}</div></div>',
        unsafe_allow_html=True,
    )
lo, hi = w.loc[w["flood_probability"].idxmin()], w.loc[w["flood_probability"].idxmax()]
st.caption(
    f"Ward probabilities range from {lo['flood_probability'] * 100:.1f}% ({lo['ward']}) "
    f"to {hi['flood_probability'] * 100:.1f}% ({hi['ward']}), median {w['flood_probability'].median() * 100:.1f}%."
)

tab_map, tab_rank, tab_ward, tab_about = st.tabs(["Risk map", "Ward ranking", "Ward detail", "About the model"])

# ---- Map --------------------------------------------------------------------
with tab_map:
    stretch = st.toggle("Stretch colours to this day's range (shows small differences between wards)", value=False)
    if stretch:
        vmin = float(w["flood_probability"].min())
        vmax = max(float(w["flood_probability"].max()), vmin + 0.02)
        scale, rng = "OrRd", (max(0.0, vmin - 0.005), min(1.0, vmax + 0.005))
    else:
        scale, rng = DISCRETE_SCALE, (0, 1)

    fig = px.choropleth_map(
        w, geojson=ward_geojson, locations="ward_id", color="flood_probability",
        color_continuous_scale=scale, range_color=rng, map_style="carto-positron",
        zoom=9.6, center=map_center, opacity=0.75, hover_name="ward",
        hover_data={"ward_id": False, "constituency": True, "flood_probability": ":.1%",
                    "risk_level": True, "dist_to_river_km": True},
        labels={"flood_probability": "Flood probability", "risk_level": "Risk level",
                "constituency": "Constituency", "dist_to_river_km": "Distance to river (km)"},
    )
    fig.add_trace(go.Scattermap(lon=river_lon, lat=river_lat, mode="lines",
                                line=dict(width=1.2, color="#1565c0"), name="Rivers", hoverinfo="skip"))
    colorbar = dict(title="Flood risk", tickformat=".0%")
    if not stretch:
        colorbar.update(tickvals=[0.125, 0.375, 0.625, 0.875], ticktext=LEVEL_NAMES)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=620, coloraxis_colorbar=colorbar,
                      legend=dict(x=0.01, y=0.99))
    st.plotly_chart(fig, **STRETCH)

# ---- Ranking ----------------------------------------------------------------
with tab_rank:
    c1, c2 = st.columns([2, 3])
    query = c1.text_input("Search ward or constituency")
    chosen = c2.multiselect("Risk level", LEVEL_NAMES, default=LEVEL_NAMES)
    tbl = w[w["risk_level"].isin(chosen)]
    if query:
        hit = (tbl["ward"].str.contains(query, case=False, na=False, regex=False)
               | tbl["constituency"].str.contains(query, case=False, na=False, regex=False))
        tbl = tbl[hit]
    tbl = tbl.sort_values("flood_probability", ascending=False).copy()
    tbl["Flood probability (%)"] = (tbl["flood_probability"] * 100).round(1)
    st.dataframe(
        tbl[["ward", "constituency", "Flood probability (%)", "risk_level", "intersects_river", "dist_to_river_km"]],
        hide_index=True,
        column_config={
            "ward": "Ward",
            "constituency": "Constituency",
            "Flood probability (%)": st.column_config.ProgressColumn("Flood probability (%)", min_value=0, max_value=100, format="%.1f"),
            "risk_level": "Risk level",
            "intersects_river": "Crossed by river",
            "dist_to_river_km": "Distance to river (km)",
        },
    )
    export = forecast.assign(date=forecast["date"].dt.strftime("%Y-%m-%d"))[
        ["day_idx", "date", "ward", "wardcode", "constituency", "intersects_river", "dist_to_river_km",
         "flood_probability", "risk_level", "predicted_class", "flood_class"]
    ].rename(columns={"day_idx": "day_in_cycle"})
    export["day_in_cycle"] += 1
    st.download_button("Download full forecast (CSV)", export.to_csv(index=False).encode("utf-8"),
                       file_name="nairobi_ward_forecast.csv", mime="text/csv")

# ---- Ward detail ------------------------------------------------------------
with tab_ward:
    lookup = wards_df.set_index("ward_id")
    order = wards_df.sort_values("ward")["ward_id"].tolist()
    wid = st.selectbox("Choose a ward", order,
                       format_func=lambda i: f"{lookup.loc[i, 'ward']} ({lookup.loc[i, 'constituency']})")
    info = lookup.loc[wid]
    wf = forecast[forecast["ward_id"] == wid].sort_values("day_idx")
    labels = wf["date"].dt.strftime("%a %d %b")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Constituency", info["constituency"] or "-")
    m2.metric("Distance to river", f"{info['dist_to_river_km']:.2f} km")
    m3.metric("Crossed by a river", "Yes" if info["intersects_river"] else "No")
    m4.metric("Peak probability", f"{wf['flood_probability'].max() * 100:.0f}%")

    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    fig2.add_trace(go.Bar(x=labels, y=wf["rain_mm"], name="Rain that day (mm)", marker_color="rgba(21,101,192,.35)"),
                   secondary_y=True)
    fig2.add_trace(go.Scatter(x=labels, y=wf["flood_probability"], mode="lines+markers", name="Flood probability",
                              line=dict(color=LEVEL_COLOR["High"], width=3)), secondary_y=False)
    fig2.add_trace(go.Scatter(x=labels, y=[FLOOD_THRESHOLD] * len(labels), mode="lines", name="Flood threshold (50%)",
                              line=dict(color="gray", dash="dash")), secondary_y=False)
    fig2.update_yaxes(title_text="Flood probability", range=[0, 1], tickformat=".0%", secondary_y=False)
    fig2.update_yaxes(title_text="Rain (mm)", rangemode="tozero", showgrid=False, secondary_y=True)
    fig2.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig2, **STRETCH)

# ---- About ------------------------------------------------------------------
with tab_about:
    st.markdown(
        f"""
**How the forecast works**

1. Your rainfall inputs are converted into the features the XGBoost model was trained on:
   `{", ".join(feature_cols)}`.
2. The model returns a citywide flood probability for each date. This is the large figure at the top.
3. Each ward's probability is the citywidecat << 'EOF' > app.py
"""
Nairobi Flood Watch - ward-level flood risk predictor.

Run with:  streamlit run app.py

Files expected in the same folder as this script:
    Nairobi_wards.geojson              (ward boundaries)
    Nairobi_rivers.geojson             (rivers, streams and drains)
    nairobi_flood_xgb_model.joblib     (trained XGBoost model)
Optional:
    Nairobi_rainfall_engineered.csv    (history; used to estimate rain_anomaly)
    nairobi_live_forecast.csv          (live forecast for the "forecast data file" mode)
"""
from __future__ import annotations

import inspect
import json
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from shapely.geometry import shape
from shapely.ops import unary_union

st.set_page_config(page_title="Nairobi Flood Watch", page_icon="🌊", layout="wide")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
WARDS_PATH = BASE_DIR / "Nairobi_wards.geojson"
RIVERS_PATH = BASE_DIR / "Nairobi_rivers.geojson"
MODEL_PATH = BASE_DIR / "nairobi_flood_xgb_model.joblib"
FORECAST_INPUT_CSV = BASE_DIR / "nairobi_live_forecast.csv"
HISTORY_CSV = BASE_DIR / "Nairobi_rainfall_engineered.csv"

WARD_COL = "ward"          # readable ward name in the wards GeoJSON
RAIN_COLS = ["rain_mm", "rain_3day_mm", "rain_7day_mm"]
MAX_DAYS = 14
FLOOD_THRESHOLD = 0.5      # same cut-off used in the training notebook

# Risk bands (lower bound of each band is a multiple of 0.25).
LEVEL_NAMES = ["Low", "Moderate", "High", "Severe"]
LEVEL_ARR = np.array(LEVEL_NAMES)
LEVEL_COLOR = {"Low": "#2e9e5b", "Moderate": "#e0a21b", "High": "#e8702a", "Severe": "#cf2f3b"}
LEVEL_GRADIENT = {
    "Low": "linear-gradient(135deg,#17806a,#2aa6a0)",
    "Moderate": "linear-gradient(135deg,#b97a0c,#dba22f)",
    "High": "linear-gradient(135deg,#c9531a,#ee8a3a)",
    "Severe": "linear-gradient(135deg,#8f1229,#d63842)",
}
LEVEL_ADVICE = {
    "Low": "Little flood risk expected. Normal conditions, keep an eye on the forecast.",
    "Moderate": "Water may collect in low-lying areas and near drains. Take care on flooded roads.",
    "High": "Flash flooding is likely near rivers and in low-lying wards. Avoid crossing flowing water.",
    "Severe": "Severe flooding is likely. Stay away from riverbanks and follow county and KMD alerts.",
}
DISCRETE_SCALE = [
    [0.00, LEVEL_COLOR["Low"]], [0.25, LEVEL_COLOR["Low"]],
    [0.25, LEVEL_COLOR["Moderate"]], [0.50, LEVEL_COLOR["Moderate"]],
    [0.50, LEVEL_COLOR["High"]], [0.75, LEVEL_COLOR["High"]],
    [0.75, LEVEL_COLOR["Severe"]], [1.00, LEVEL_COLOR["Severe"]],
]

# Example inputs so the app can be demonstrated quickly. Values are illustrative.
SCENARIOS = {
    "Dry spell": {"warmup": [0, 0, 0, 0, 0, 0], "daily": [0, 0, 0.2, 0, 0, 0, 1.0]},
    "Moderate rains": {"warmup": [1, 2, 3, 1, 0, 2], "daily": [2, 5, 12, 8, 3, 15, 6]},
    "Heavy storm": {"warmup": [3, 5, 8, 4, 6, 9], "daily": [10, 25, 48, 62, 35, 20, 12]},
}

# st.plotly_chart takes `width="stretch"` in recent Streamlit, `use_container_width` in older ones.
STRETCH = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.plotly_chart).parameters
    else {"use_container_width": True}
)

st.markdown(
    """<style>
.block-container{padding-top:1.4rem;max-width:1250px}
.hero{border-radius:26px;padding:28px 34px;color:#fff;box-shadow:0 10px 30px rgba(0,0,0,.18);margin:.5rem 0 1rem}
.hero-top{font-size:1rem;opacity:.92}
.hero-main{display:flex;align-items:center;gap:24px;margin:8px 0;flex-wrap:wrap}
.hero-pct{font-size:5.2rem;font-weight:700;line-height:1;letter-spacing:-2px}
.hero-level{font-size:1.9rem;font-weight:650;line-height:1.15}
.hero-sub{opacity:.88;font-size:.95rem}
.hero-meta{display:flex;gap:10px;flex-wrap:wrap;margin-top:10px}
.hero-meta span{background:rgba(255,255,255,.2);border-radius:999px;padding:5px 14px;font-size:.92rem}
.hero-advice{margin-top:14px;font-size:1rem;opacity:.96;max-width:60ch}
.day{border-radius:18px;padding:14px 6px;text-align:center;background:rgba(128,128,128,.12);margin-bottom:6px}
.day .d1{font-weight:650}
.day .d2{opacity:.7;font-size:.85rem}
.day .icon{font-size:2rem;margin:6px 0 2px}
.day .mm{font-size:.9rem;opacity:.85}
.pill{display:inline-block;margin-top:8px;padding:3px 10px;border-radius:999px;color:#fff;font-size:.8rem;font-weight:600}
.lvl{border-radius:14px;padding:12px 16px;background:rgba(128,128,128,.12)}
.lvl .n{font-size:1.8rem;font-weight:700;line-height:1.1}
.lvl .t{opacity:.75}
</style>""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Loading: geography, model, climatology
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Reading Nairobi wards and rivers...")
def load_geo():
    """Ward table (with river-proximity factor), ward GeoJSON, river lines and map centre."""
    wards_gj = json.loads(WARDS_PATH.read_text(encoding="utf-8"))
    rivers_gj = json.loads(RIVERS_PATH.read_text(encoding="utf-8"))

    river_geoms, r_lon, r_lat = [], [], []
    for ft in rivers_gj.get("features", []):
        g = ft.get("geometry")
        if not g:
            continue
        river_geoms.append(shape(g))
        if g["type"] == "LineString":
            lines = [g["coordinates"]]
        elif g["type"] == "MultiLineString":
            lines = g["coordinates"]
        else:
            lines = []
        for line in lines:
            r_lon += [c[0] for c in line] + [None]
            r_lat += [c[1] for c in line] + [None]
    river_union = unary_union(river_geoms)

    items, feats, geoms = [], [], []
    for ft in wards_gj.get("features", []):
        raw = ft.get("geometry")
        if not raw:
            continue
        props = ft.get("properties", {})
        geom = shape(raw)
        dist_km = geom.centroid.distance(river_union) * 111.0   # degrees -> km (approx.)
        intersects = bool(geom.intersects(river_union))
        factor = 0.90 + 0.22 / (1.0 + dist_km)
        if intersects:
            factor *= 1.05
        factor = float(np.clip(factor, 0.85, 1.15))

        wid = str(len(items))
        items.append({
            "ward_id": wid,
            "ward": str(props.get(WARD_COL, "Unknown")),
            "wardcode": str(props.get("wardcode", "")),
            "constituency": str(props.get("const", "")),
            "intersects_river": intersects,
            "dist_to_river_km": round(dist_km, 2),
            "river_risk_factor": round(factor, 3),
        })
        feats.append({"type": "Feature", "id": wid, "geometry": raw, "properties": {}})
        geoms.append(geom)

    minx, miny, maxx, maxy = unary_union(geoms).bounds
    center = {"lat": (miny + maxy) / 2, "lon": (minx + maxx) / 2}
    geojson = {"type": "FeatureCollection", "features": feats}
    return pd.DataFrame(items), geojson, r_lon, r_lat, center


@st.cache_resource(show_spinner="Loading flood model...")
def load_model():
    model = joblib.load(MODEL_PATH)
    return model, list(model.feature_names_in_)


@st.cache_data
def load_climatology():
    """Monthly rainfall statistics from the history file, used to estimate `rain_anomaly`.

    The training notebook does not show how rain_anomaly was calculated, so the app tests
    a few common definitions against the history file and keeps the closest match.
    """
    if not HISTORY_CSV.exists():
        return None
    df = pd.read_csv(HISTORY_CSV)
    if "rain_mm" not in df.columns:
        return None
    if "month" in df.columns:
        m = df["month"]
    elif "date" in df.columns:
        m = pd.to_datetime(df["date"], errors="coerce").dt.month
    else:
        return None

    g = df.groupby(m)["rain_mm"]
    mean, std = g.mean(), g.std().replace(0, np.nan)
    stats = {"rain_mean": mean.to_dict(), "rain_std": std.to_dict()}
    cands = {
        "daily_deviation": df["rain_mm"] - m.map(mean),
        "daily_zscore": (df["rain_mm"] - m.map(mean)) / m.map(std),
    }
    if "rain_7day_sum" in df.columns:
        s7 = df.groupby(m)["rain_7day_sum"].mean()
        stats["sum7_mean"] = s7.to_dict()
        cands["sum7_deviation"] = df["rain_7day_sum"] - m.map(s7)

    method, mae = "daily_deviation", None
    if "rain_anomaly" in df.columns:
        errs = {k: float((v - df["rain_anomaly"]).abs().mean()) for k, v in cands.items()}
        method = min(errs, key=lambda k: errs[k] if pd.notna(errs[k]) else np.inf)
        mae = errs[method]
    return {"stats": stats, "method": method, "mae": mae}


# ----------------------------------------------------------------------------
# Inputs -> model features
# ----------------------------------------------------------------------------
def scenario_table(name: str) -> pd.DataFrame:
    s = SCENARIOS[name]
    daily = pd.Series(s["warmup"] + s["daily"], dtype=float)
    r3 = daily.rolling(3, min_periods=1).sum()
    r7 = daily.rolling(7, min_periods=1).sum()
    start = date.today()
    return pd.DataFrame({
        "date": [start + timedelta(days=i) for i in range(7)],
        "rain_mm": daily.iloc[6:].values,
        "rain_3day_mm": r3.iloc[6:].values,
        "rain_7day_mm": r7.iloc[6:].values,
    }).round(1)


def autofill_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Fill 3-day and 7-day totals from the daily values (assumes no rain before the first date)."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date"]).sort_values("date")
    d["rain_mm"] = pd.to_numeric(d["rain_mm"], errors="coerce").fillna(0.0)
    if d.empty:
        return df
    s = d.drop_duplicates("date", keep="last").set_index("date")["rain_mm"]
    full = s.reindex(pd.date_range(s.index.min(), s.index.max())).fillna(0.0)
    d["rain_3day_mm"] = d["date"].map(full.rolling(3, min_periods=1).sum()).round(1)
    d["rain_7day_mm"] = d["date"].map(full.rolling(7, min_periods=1).sum()).round(1)
    d["date"] = d["date"].dt.date
    return d[["date"] + RAIN_COLS].reset_index(drop=True)


def clean_manual(df: pd.DataFrame):
    notes = []
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    for c in RAIN_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["date"])
    incomplete = d[RAIN_COLS].isna().any(axis=1)
    if incomplete.any():
        notes.append(f"{int(incomplete.sum())} row(s) skipped. Fill in all three rainfall values.")
    d = d[~incomplete]
    if d["date"].duplicated().any():
        notes.append("Some dates appear twice. The last entry for each date is used.")
    d = d.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    if len(d) > MAX_DAYS:
        notes.append(f"Only the first {MAX_DAYS} dates are used.")
        d = d.head(MAX_DAYS)
    d[RAIN_COLS] = d[RAIN_COLS].clip(lower=0)
    bad = (d["rain_3day_mm"] + 0.05 < d["rain_mm"]) | (d["rain_7day_mm"] + 0.05 < d["rain_3day_mm"])
    if bad.any():
        when = ", ".join(d.loc[bad, "date"].dt.strftime("%d %b"))
        notes.append(
            f"Check {when}: the 3-day total can't be smaller than the day's rain, "
            "and the 7-day total can't be smaller than the 3-day total."
        )
    return d, notes


def estimate_anomaly(days: pd.DataFrame, clim) -> pd.Series:
    if clim is None:
        return pd.Series(0.0, index=days.index)
    m = days["date"].dt.month
    s, method = clim["stats"], clim["method"]
    mean, std = m.map(s["rain_mean"]), m.map(s["rain_std"])
    if method == "sum7_deviation":
        a = days["rain_7day_mm"] - m.map(s["sum7_mean"])
    elif method == "daily_zscore":
        a = (days["rain_mm"] - mean) / std
    else:
        a = days["rain_mm"] - mean
    return a.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build_features(days: pd.DataFrame, clim, feature_cols: list[str]) -> pd.DataFrame:
    """Map the user's inputs onto the columns the model was trained on.

    The model was trained on lag-1 features (prev_rain_mm, prev_rain_7day_sum, ...), so the
    entered values are used as the latest observed conditions going into the day.
    """
    f = pd.DataFrame({"month": days["date"].dt.month})
    sources = {
        "rain_mm": days["rain_mm"],
        "rain_3day_sum": days["rain_3day_mm"],
        "rain_7day_sum": days["rain_7day_mm"],
        "rain_anomaly": estimate_anomaly(days, clim),
    }
    for name, series in sources.items():
        f[name] = series
        f[f"prev_{name}"] = series
    missing = [c for c in feature_cols if c not in f.columns]
    if missing:
        raise ValueError(f"The model expects features this app cannot supply: {missing}")
    return f[feature_cols].astype(float)


def days_from_dataset(feature_cols: list[str]):
    """Same logic as the 7-day forecast script: last 7 complete rows of the weather file."""
    src = FORECAST_INPUT_CSV if FORECAST_INPUT_CSV.exists() else HISTORY_CSV
    if not src.exists():
        raise FileNotFoundError("No forecast or history CSV found next to app.py.")
    df = pd.read_csv(src)
    for col in ["rain_mm", "rain_3day_sum", "rain_7day_sum", "rain_anomaly"]:
        if f"prev_{col}" not in df.columns and col in df.columns:
            df[f"prev_{col}"] = df[col].shift(1)
    ready = df.dropna(subset=feature_cols).tail(7).reset_index(drop=True)
    if ready.empty:
        raise ValueError("The data file has no complete rows for the model's features.")
    if "date" in ready.columns:
        dates = pd.to_datetime(ready["date"], errors="coerce")
    else:
        dates = pd.Series(pd.date_range(date.today(), periods=len(ready)), index=ready.index)

    def col(name):
        return ready[name] if name in ready.columns else np.nan

    days = pd.DataFrame({
        "date": dates,
        "rain_mm": col("rain_mm"),
        "rain_3day_mm": col("rain_3day_sum"),
        "rain_7day_mm": col("rain_7day_sum"),
    }, index=ready.index)
    return days, ready[feature_cols].astype(float), src.name


def ward_forecast(days: pd.DataFrame, base: np.ndarray, wards: pd.DataFrame) -> pd.DataFrame:
    d = days.copy()
    d["day_idx"] = np.arange(len(d))
    d["base_prob"] = base
    f = d.merge(wards, how="cross")
    f["flood_probability"] = (f["base_prob"] * f["river_risk_factor"]).clip(0, 1)
    idx = np.minimum((f["flood_probability"].to_numpy() // 0.25).astype(int), 3)
    f["risk_level"] = LEVEL_ARR[idx]
    f["predicted_class"] = (f["flood_probability"] >= FLOOD_THRESHOLD).astype(int)
    f["flood_class"] = np.where(f["predicted_class"] == 1, "Flood", "Non-Flood")
    return f


# ----------------------------------------------------------------------------
# Small display helpers
# ----------------------------------------------------------------------------
def level_of(p: float) -> str:
    return LEVEL_NAMES[min(int(np.clip(p, 0, 1) // 0.25), 3)]


def fmt_mm(v) -> str:
    return "-" if pd.isna(v) else f"{v:,.1f} mm"


def rain_icon(mm) -> str:
    if pd.isna(mm):
        return "⛅"
    return "☀️" if mm < 1 else "🌤️" if mm < 5 else "🌦️" if mm < 15 else "🌧️" if mm < 40 else "⛈️"


def hero_html(day, prob, level, n_high, top_ward, top_prob) -> str:
    return (
        f'<div class="hero" style="background:{LEVEL_GRADIENT[level]}">'
        f'<div class="hero-top">📍 Nairobi County, {day["date"]:%A %d %B %Y}</div>'
        f'<div class="hero-main"><div class="hero-pct">{prob * 100:.0f}%</div>'
        f'<div><div class="hero-level">{level} flood risk</div>'
        f'<div class="hero-sub">{n_high} wards at High or Severe. '
        f'Highest: {top_ward} ({top_prob * 100:.0f}%)</div></div></div>'
        f'<div class="hero-meta"><span>{rain_icon(day["rain_mm"])} {fmt_mm(day["rain_mm"])} that day</span>'
        f'<span>3-day {fmt_mm(day["rain_3day_mm"])}</span>'
        f'<span>7-day {fmt_mm(day["rain_7day_mm"])}</span></div>'
        f'<div class="hero-advice">{LEVEL_ADVICE[level]}</div></div>'
    )


def day_card_html(day, prob, selected) -> str:
    lvl = level_of(prob)
    outline = f' style="outline:2px solid {LEVEL_COLOR[lvl]}"' if selected else ""
    return (
        f'<div class="day"{outline}><div class="d1">{day["date"]:%a}</div>'
        f'<div class="d2">{day["date"]:%d %b}</div><div class="icon">{rain_icon(day["rain_mm"])}</div>'
        f'<div class="mm">{fmt_mm(day["rain_mm"])}</div>'
        f'<span class="pill" style="background:{LEVEL_COLOR[lvl]}">{prob * 100:.0f}% {lvl}</span></div>'
    )


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
missing_files = [p.name for p in (WARDS_PATH, RIVERS_PATH, MODEL_PATH) if not p.exists()]
if missing_files:
    st.error(
        "Missing files next to app.py: " + ", ".join(missing_files)
        + ". Copy them into the same folder as app.py and rerun."
    )
    st.stop()

wards_df, ward_geojson, river_lon, river_lat, map_center = load_geo()
model, feature_cols = load_model()
clim = load_climatology()

if "input_df" not in st.session_state:
    st.session_state.input_df = scenario_table("Moderate rains")
    st.session_state.editor_ver = 0
    st.session_state.sel_day = 0

st.markdown("# 🌊 Nairobi Flood Watch")
st.caption("Ward-level flood risk from rainfall, using an XGBoost model and distance to rivers.")

# ---- Rainfall input ---------------------------------------------------------
notes: list[str] = []
with st.container(border=True):
    st.subheader("Rainfall input")
    mode = st.radio(
        "Data source",
        ["Enter rainfall manually", "Use forecast data file"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode == "Enter rainfall manually":
        st.caption(
            "Add the dates you want and the rainfall for each: that day, the last 3 days "
            "and the last 7 days (all in mm). Use the + row at the bottom to add dates."
        )
        cols = st.columns(len(SCENARIOS) + 1)
        for c, name in zip(cols, SCENARIOS):
            if c.button(f"Load: {name}", key=f"sc_{name}"):
                st.session_state.input_df = scenario_table(name)
                st.session_state.editor_ver += 1
                st.session_state.sel_day = 0
                st.rerun()

        edited = st.data_editor(
            st.session_state.input_df,
            key=f"editor_{st.session_state.editor_ver}",
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "date": st.column_config.DateColumn("Date", required=True, format="DD MMM YYYY"),
                "rain_mm": st.column_config.NumberColumn("Rain that day (mm)", min_value=0.0, max_value=500.0, step=0.1, format="%.1f"),
                "rain_3day_mm": st.column_config.NumberColumn("3-day rain (mm)", min_value=0.0, max_value=1000.0, step=0.1, format="%.1f"),
                "rain_7day_mm": st.column_config.NumberColumn("7-day rain (mm)", min_value=0.0, max_value=2000.0, step=0.1, format="%.1f"),
            },
        )
        if st.button("Fill 3-day and 7-day totals from the daily values"):
            st.session_state.input_df = autofill_totals(edited)
            st.session_state.editor_ver += 1
            st.rerun()
        st.caption("Auto-fill assumes no rain before the first date in the table.")
        days, notes = clean_manual(edited)
        source_name = None
    else:
        days = None

for n in notes:
    st.warning(n)

try:
    if mode == "Enter rainfall manually":
        if days.empty:
            st.info("Add at least one date with all three rainfall values to see the forecast.")
            st.stop()
        X = build_features(days, clim, feature_cols)
    else:
        days, X, source_name = days_from_dataset(feature_cols)
        st.caption(f"Using the last {len(days)} complete days from {source_name}.")
    base = model.predict_proba(X)[:, 1]
except Exception as exc:  # show a readable message instead of a stack trace
    st.error(f"Could not run the forecast: {exc}")
    st.stop()

forecast = ward_forecast(days, base, wards_df)
n_days = len(days)
sel = min(st.session_state.get("sel_day", 0), n_days - 1)

# ---- Hero for the selected day ---------------------------------------------
w = forecast[forecast["day_idx"] == sel].copy()
top = w.loc[w["flood_probability"].idxmax()]
n_high = int(w["risk_level"].isin(["High", "Severe"]).sum())
st.markdown(
    hero_html(days.iloc[sel], float(base[sel]), level_of(float(base[sel])), n_high, top["ward"], top["flood_probability"]),
    unsafe_allow_html=True,
)

# ---- Day strip --------------------------------------------------------------
for start in range(0, n_days, 7):
    cols = st.columns(min(7, n_days - start))
    for j, col in enumerate(cols):
        i = start + j
        with col:
            st.markdown(day_card_html(days.iloc[i], float(base[i]), i == sel), unsafe_allow_html=True)
            if st.button("Viewing" if i == sel else "View", key=f"day_{i}", type="primary" if i == sel else "secondary"):
                st.session_state.sel_day = i
                st.rerun()

# ---- Range across wards -----------------------------------------------------
st.subheader(f"Wards on {days.iloc[sel]['date']:%A %d %B}")
counts = w["risk_level"].value_counts().reindex(LEVEL_NAMES, fill_value=0)
for col, name in zip(st.columns(4), LEVEL_NAMES):
    col.markdown(
        f'<div class="lvl" style="border-left:6px solid {LEVEL_COLOR[name]}">'
        f'<div class="n">{int(counts[name])}</div><div class="t">{name}</div></div>',
        unsafe_allow_html=True,
    )
lo, hi = w.loc[w["flood_probability"].idxmin()], w.loc[w["flood_probability"].idxmax()]
st.caption(
    f"Ward probabilities range from {lo['flood_probability'] * 100:.1f}% ({lo['ward']}) "
    f"to {hi['flood_probability'] * 100:.1f}% ({hi['ward']}), median {w['flood_probability'].median() * 100:.1f}%."
)

tab_map, tab_rank, tab_ward, tab_about = st.tabs(["Risk map", "Ward ranking", "Ward detail", "About the model"])

# ---- Map --------------------------------------------------------------------
with tab_map:
    stretch = st.toggle("Stretch colours to this day's range (shows small differences between wards)", value=False)
    if stretch:
        vmin = float(w["flood_probability"].min())
        vmax = max(float(w["flood_probability"].max()), vmin + 0.02)
        scale, rng = "OrRd", (max(0.0, vmin - 0.005), min(1.0, vmax + 0.005))
    else:
        scale, rng = DISCRETE_SCALE, (0, 1)

    fig = px.choropleth_map(
        w, geojson=ward_geojson, locations="ward_id", color="flood_probability",
        color_continuous_scale=scale, range_color=rng, map_style="carto-positron",
        zoom=9.6, center=map_center, opacity=0.75, hover_name="ward",
        hover_data={"ward_id": False, "constituency": True, "flood_probability": ":.1%",
                    "risk_level": True, "dist_to_river_km": True},
        labels={"flood_probability": "Flood probability", "risk_level": "Risk level",
                "constituency": "Constituency", "dist_to_river_km": "Distance to river (km)"},
    )
    fig.add_trace(go.Scattermap(lon=river_lon, lat=river_lat, mode="lines",
                                line=dict(width=1.2, color="#1565c0"), name="Rivers", hoverinfo="skip"))
    colorbar = dict(title="Flood risk", tickformat=".0%")
    if not stretch:
        colorbar.update(tickvals=[0.125, 0.375, 0.625, 0.875], ticktext=LEVEL_NAMES)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=620, coloraxis_colorbar=colorbar,
                      legend=dict(x=0.01, y=0.99))
    st.plotly_chart(fig, **STRETCH)

# ---- Ranking ----------------------------------------------------------------
with tab_rank:
    c1, c2 = st.columns([2, 3])
    query = c1.text_input("Search ward or constituency")
    chosen = c2.multiselect("Risk level", LEVEL_NAMES, default=LEVEL_NAMES)
    tbl = w[w["risk_level"].isin(chosen)]
    if query:
        hit = (tbl["ward"].str.contains(query, case=False, na=False, regex=False)
               | tbl["constituency"].str.contains(query, case=False, na=False, regex=False))
        tbl = tbl[hit]
    tbl = tbl.sort_values("flood_probability", ascending=False).copy()
    tbl["Flood probability (%)"] = (tbl["flood_probability"] * 100).round(1)
    st.dataframe(
        tbl[["ward", "constituency", "Flood probability (%)", "risk_level", "intersects_river", "dist_to_river_km"]],
        hide_index=True,
        column_config={
            "ward": "Ward",
            "constituency": "Constituency",
            "Flood probability (%)": st.column_config.ProgressColumn("Flood probability (%)", min_value=0, max_value=100, format="%.1f"),
            "risk_level": "Risk level",
            "intersects_river": "Crossed by river",
            "dist_to_river_km": "Distance to river (km)",
        },
    )
    export = forecast.assign(date=forecast["date"].dt.strftime("%Y-%m-%d"))[
        ["day_idx", "date", "ward", "wardcode", "constituency", "intersects_river", "dist_to_river_km",
         "flood_probability", "risk_level", "predicted_class", "flood_class"]
    ].rename(columns={"day_idx": "day_in_cycle"})
    export["day_in_cycle"] += 1
    st.download_button("Download full forecast (CSV)", export.to_csv(index=False).encode("utf-8"),
                       file_name="nairobi_ward_forecast.csv", mime="text/csv")

# ---- Ward detail ------------------------------------------------------------
with tab_ward:
    lookup = wards_df.set_index("ward_id")
    order = wards_df.sort_values("ward")["ward_id"].tolist()
    wid = st.selectbox("Choose a ward", order,
                       format_func=lambda i: f"{lookup.loc[i, 'ward']} ({lookup.loc[i, 'constituency']})")
    info = lookup.loc[wid]
    wf = forecast[forecast["ward_id"] == wid].sort_values("day_idx")
    labels = wf["date"].dt.strftime("%a %d %b")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Constituency", info["constituency"] or "-")
    m2.metric("Distance to river", f"{info['dist_to_river_km']:.2f} km")
    m3.metric("Crossed by a river", "Yes" if info["intersects_river"] else "No")
    m4.metric("Peak probability", f"{wf['flood_probability'].max() * 100:.0f}%")

    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    fig2.add_trace(go.Bar(x=labels, y=wf["rain_mm"], name="Rain that day (mm)", marker_color="rgba(21,101,192,.35)"),
                   secondary_y=True)
    fig2.add_trace(go.Scatter(x=labels, y=wf["flood_probability"], mode="lines+markers", name="Flood probability",
                              line=dict(color=LEVEL_COLOR["High"], width=3)), secondary_y=False)
    fig2.add_trace(go.Scatter(x=labels, y=[FLOOD_THRESHOLD] * len(labels), mode="lines", name="Flood threshold (50%)",
                              line=dict(color="gray", dash="dash")), secondary_y=False)
    fig2.update_yaxes(title_text="Flood probability", range=[0, 1], tickformat=".0%", secondary_y=False)
    fig2.update_yaxes(title_text="Rain (mm)", rangemode="tozero", showgrid=False, secondary_y=True)
    fig2.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig2, **STRETCH)

# ---- About ------------------------------------------------------------------
with tab_about:
    st.markdown(
        f"""
**How the forecast works**

1. Your rainfall inputs are converted into the features the XGBoost model was trained on:
   `{", ".join(feature_cols)}`.
2. The model returns a citywide flood probability for each date. This is the large figure at the top.
3. Each ward's probability is the citywide value multiplied by a river-proximity factor between 0.85 and 1.15.
   Wards closer to a river or drain, or crossed by one, get a higher factor.
4. Probabilities map to risk levels: Low below 25%, Moderate 25-50%, High 50-75%, Severe 75% and above.
   A probability of 50% or more is classed as "Flood", the same cut-off used in training.

**Model performance on held-out test data (XGBoost)**
ROC-AUC 0.929, F1 (flood) 0.867, accuracy 0.88, flood precision 0.93, flood recall 0.81.

**Limits to keep in mind**

- The model learns from historical Nairobi rainfall. It estimates how likely flood-prone rainfall conditions are,
  not where water will actually pool.
- The ward adjustment is based on distance to rivers only. Elevation, drainage capacity, soil and land use are not included.
- The 3-day rainfall you enter is shown and checked for consistency, but the trained model does not use it as an input.
- Rainfall entered for a date is treated as the latest observed conditions, because the model uses previous-day values.
- This is a decision-support tool and does not replace official warnings from the Kenya Meteorological Department or Nairobi County.
"""
    )
    if clim is not None:
        mae = f" (average difference {clim['mae']:.2f} from the history file)" if clim.get("mae") is not None else ""
        st.caption(f"Rainfall anomaly is estimated using the '{clim['method']}' definition{mae}.")
    else:
        st.caption(f"{HISTORY_CSV.name} was not found, so rainfall anomaly is set to 0 for manual entries.")
