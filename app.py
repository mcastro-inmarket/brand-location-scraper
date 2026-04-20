import streamlit as st
import requests
import pandas as pd
import re
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

# ---------------------------------------------------------------------------
# Hide Streamlit toolbar
# ---------------------------------------------------------------------------
st.set_page_config(page_title="National Brand Location List Generator", page_icon="📍", layout="centered")
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    header[data-testid="stHeader"] {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Valid US state abbreviations (used to filter out non-US results)
# ---------------------------------------------------------------------------
US_STATES = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA","HI","ID","IL","IN","IA",
    "KS","KY","LA","ME","MD","MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ",
    "NM","NY","NC","ND","OH","OK","OR","PA","RI","SC","SD","TN","TX","UT","VT",
    "VA","WA","WV","WI","WY","DC",
}

# ---------------------------------------------------------------------------
# US grid configuration
# ---------------------------------------------------------------------------
CONUS_LAT = (24.5, 49.5)
CONUS_LON = (-124.8, -66.9)
AK_LAT    = (54.0, 71.5)
AK_LON    = (-168.0, -130.0)
HI_LAT    = (18.9, 22.2)
HI_LON    = (-160.3, -154.8)

GRID_STEP_DEG   = 2.5      # ~175 miles — ~200 points total, much faster
SEARCH_RADIUS_M = 140_000  # 140 km radius to match larger grid spacing
MAX_WORKERS     = 20       # more parallelism to compensate
TEXT_SEARCH_URL = "https://maps.googleapis.com/maps/api/place/textsearch/json"


def _generate_grid(lat_range, lon_range, step=GRID_STEP_DEG):
    points = []
    lat = lat_range[0]
    while lat <= lat_range[1]:
        lon = lon_range[0]
        while lon <= lon_range[1]:
            points.append((round(lat, 3), round(lon, 3)))
            lon += step
        lat += step
    return points


def _all_us_grid_points():
    pts  = _generate_grid(CONUS_LAT, CONUS_LON)
    pts += _generate_grid(AK_LAT, AK_LON, step=1.5)
    pts += _generate_grid(HI_LAT, HI_LON, step=0.5)
    return pts


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _name_matches(place_name: str, brand: str, exact: bool) -> bool:
    """Filter by exact match or starts-with depending on user choice."""
    pn = place_name.strip().lower()
    br = brand.strip().lower()
    if exact:
        return pn == br
    return pn.startswith(br)


def _text_search(query: str, lat: float, lon: float, radius: int,
                 api_key: str, page_token: str = None) -> dict:
    params = {"query": query, "location": f"{lat},{lon}", "radius": radius, "key": api_key}
    if page_token:
        params["pagetoken"] = page_token
    r = requests.get(TEXT_SEARCH_URL, params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def _fetch_point(brand: str, lat: float, lon: float,
                 radius: int, api_key: str, exact: bool) -> list[dict]:
    results = []
    try:
        data = _text_search(brand, lat, lon, radius, api_key)
        if data.get("status") == "REQUEST_DENIED":
            raise ValueError("REQUEST_DENIED — check your API key and that the Places API is enabled.")
        for p in data.get("results", []):
            if _name_matches(p.get("name", ""), brand, exact):
                results.append(p)
        while "next_page_token" in data:
            time.sleep(2)
            data = _text_search(brand, lat, lon, radius, api_key, page_token=data["next_page_token"])
            for p in data.get("results", []):
                if _name_matches(p.get("name", ""), brand, exact):
                    results.append(p)
    except ValueError:
        raise
    except Exception:
        pass
    return results


def fetch_all_locations(brand: str, api_key: str, exact: bool,
                        progress_callback=None) -> list[dict]:
    all_places: dict[str, dict] = {}
    grid_points = _all_us_grid_points()
    total = len(grid_points)
    completed = 0
    overflow_points = []

    # Pass 1 — full grid
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {
            ex.submit(_fetch_point, brand, lat, lon, SEARCH_RADIUS_M, api_key, exact): (lat, lon)
            for lat, lon in grid_points
        }
        for future in as_completed(futures):
            lat, lon = futures[future]
            results = future.result()
            if len(results) >= 60:
                overflow_points.append((lat, lon))
            for p in results:
                pid = p.get("place_id")
                if pid and pid not in all_places:
                    all_places[pid] = p
            completed += 1
            if progress_callback:
                progress_callback(
                    completed / (total + len(overflow_points) * 4),
                    f"Pass 1: {completed}/{total} grid points — {len(all_places)} unique locations found…"
                )

    # Pass 2 — subdivide dense cells that hit the 60-result cap
    if overflow_points:
        sub_radius = SEARCH_RADIUS_M // 2
        offset = 0.3
        sub_points = []
        for lat, lon in overflow_points:
            sub_points += [
                (lat + offset, lon + offset), (lat + offset, lon - offset),
                (lat - offset, lon + offset), (lat - offset, lon - offset),
            ]
        sub_total = len(sub_points)
        sub_done = 0
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {
                ex.submit(_fetch_point, brand, lat, lon, sub_radius, api_key, exact): (lat, lon)
                for lat, lon in sub_points
            }
            for future in as_completed(futures):
                results = future.result()
                for p in results:
                    pid = p.get("place_id")
                    if pid and pid not in all_places:
                        all_places[pid] = p
                sub_done += 1
                if progress_callback:
                    progress_callback(
                        (total + sub_done) / (total + sub_total),
                        f"Pass 2 (dense areas): {sub_done}/{sub_total} — {len(all_places)} unique locations found…"
                    )

    return list(all_places.values())


# ---------------------------------------------------------------------------
# Data parsing
# ---------------------------------------------------------------------------

COLUMNS = ["location_id", "Name", "address1", "City", "State ", "Zip", "latitude", "longitude"]


def _parse_address(formatted_address: str):
    address1 = city = state = zip_code = ""
    if not formatted_address:
        return address1, city, state, zip_code
    cleaned = re.sub(r",?\s*(USA|United States)\s*$", "", formatted_address).strip()
    parts = [p.strip() for p in cleaned.split(",")]
    if len(parts) >= 3:
        address1 = parts[0]
        city = parts[1]
    elif len(parts) == 2:
        address1 = parts[0]
    m = re.match(r"([A-Z]{2})\s*(\d{5}(?:-\d{4})?)?", parts[-1].strip())
    if m:
        state = m.group(1) or ""
        zip_code = m.group(2) or ""
    return address1, city, state, zip_code


def build_dataframe(places: list[dict], us_only: bool) -> pd.DataFrame:
    rows = []
    for p in places:
        address1, city, state, zip_code = _parse_address(p.get("formatted_address", ""))
        if us_only and state not in US_STATES:
            continue
        loc = p.get("geometry", {}).get("location", {})
        rows.append({
            "location_id": "",
            "Name":      p.get("name", ""),
            "address1":  address1,
            "City":      city,
            "State ":    state,
            "Zip":       zip_code,
            "latitude":  loc.get("lat", ""),
            "longitude": loc.get("lng", ""),
        })
    return pd.DataFrame(rows, columns=COLUMNS)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title("National Brand Location Search")
st.markdown(
    "Searches the entire US using a **nationwide grid** — including rural areas — "
    "with automatic subdivision of dense markets."
)

st.divider()

# Load API key from environment variable (Render) or Streamlit secrets (Streamlit Cloud)
import os
_api_key_env = os.environ.get("GOOGLE_MAPS_API_KEY") or st.secrets.get("GOOGLE_MAPS_API_KEY", "")
if _api_key_env:
    api_key = _api_key_env
else:
    api_key = st.text_input("🔑 Google Maps API Key", type="password", placeholder="Paste your API key…")

brand_name = st.text_input("🏪 Brand Name", placeholder="e.g. Taco Bell, Walmart, IKEA…")

col1, col2 = st.columns(2)
with col1:
    exact_match = st.checkbox("Exact name match only", value=True,
                              help="Only return locations whose name exactly matches the brand. Uncheck to include variants like 'IKEA Restaurant'.")
with col2:
    us_only = st.checkbox("US locations only", value=True,
                          help="Filter out any results outside the US.")

st.divider()

if st.button("🚀 Generate Location List", type="primary", use_container_width=True):
    if not api_key.strip():
        st.error("Please enter your Google Maps API Key.")
        st.stop()
    if not brand_name.strip():
        st.error("Please enter a brand name.")
        st.stop()

    progress_bar = st.progress(0.0, text="Starting…")

    def update(pct, msg):
        progress_bar.progress(min(pct, 1.0), text=msg)

    try:
        places = fetch_all_locations(brand_name.strip(), api_key.strip(),
                                     exact=exact_match, progress_callback=update)
        progress_bar.progress(1.0, text="✅ Done!")

        if not places:
            st.warning("No locations found. Check the brand name spelling and that your API key has the Places API enabled.")
            st.stop()

        df = build_dataframe(places, us_only=us_only)

        if df.empty:
            st.warning("Locations were found but all were filtered out. Try unchecking 'US locations only' or 'Exact name match'.")
            st.stop()

        st.success(f"✅ Found **{len(df)} unique locations** for **{brand_name.strip()}**!")
        st.subheader("📋 Preview (first 10 rows)")
        st.dataframe(df.head(10), use_container_width=True)

        buf = io.StringIO()
        df.to_csv(buf, index=False)
        st.download_button(
            label="⬇️ Download CSV",
            data=buf.getvalue().encode("utf-8"),
            file_name=f"{re.sub(r'[^\w-]', '_', brand_name.strip())}_locations.csv",
            mime="text/csv",
            use_container_width=True,
        )

    except ValueError as e:
        progress_bar.empty()
        st.error(str(e))
    except Exception as e:
        progress_bar.empty()
        st.error(f"Error: {e}")

st.divider()
st.caption("Powered by Google Maps Places API · Built with Streamlit")
