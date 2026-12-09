"""
Pairwise distances d_ij (miles) between the 50 states and Washington, DC.

  - Each state is represented by its 2020 Census center of population, which places it where
    people and economic activity are rather than at its geometric centroid.
  - Interzonal d_ij: road distance from the public OSRM routing server (OpenStreetMap road network,
    fastest route, so mostly freeways). The i->j and j->i routes can differ slightly; they are
    averaged so the matrix is symmetric.
  - Pairs with no road connection (Hawaii to anywhere else) fall back to great-circle distance.
  - Intrazonal d_ii = 0.5 * sqrt(area_i / pi), with area_i the state's total area (land + water) in square miles
    from the Census cartographic boundary file.

Writes data/state_distances.csv: rows and columns are FAF state codes (= state FIPS), in the
same order as the OD matrices in freight_generation.py. Downloads are cached in data/distances_raw/.
"""
import io
import json
import struct
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from freight_generation import DATA_DIR, load_states_metadata


RAW_DIR = DATA_DIR / "distances_raw"
OUTPUT_PATH = DATA_DIR / "state_distances.csv"

CENPOP_URL = "https://www2.census.gov/geo/docs/reference/cenpop2020/CenPop2020_Mean_ST.txt"
STATE_SHAPES_URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_500k.zip"
OSRM_TABLE_URL = "https://router.project-osrm.org/table/v1/driving/{coords}?annotations=distance"

HEADERS = {"User-Agent": "freight-forecasting-distances/1.0"}
METERS_PER_MILE = 1609.344
SQ_METERS_PER_SQ_MILE = METERS_PER_MILE ** 2
EARTH_RADIUS_MILES = 3958.8


def _download(url, file_name):
    """Fetch url into RAW_DIR/file_name once; later calls read the cached copy."""
    path = RAW_DIR / file_name
    if not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(request, timeout=120) as response:
            path.write_bytes(response.read())
    return path


def _read_dbf(raw):
    """Minimal dBASE reader (the attribute table of a shapefile), returning a DataFrame of strings."""
    n_records, header_len, record_len = struct.unpack("<IHH", raw[4:12])
    fields, offset = [], 32
    while raw[offset] != 0x0D:
        name = raw[offset:offset + 11].split(b"\0")[0].decode()
        fields.append((name, raw[offset + 16]))
        offset += 32

    rows = []
    for i in range(n_records):
        record = raw[header_len + i * record_len: header_len + (i + 1) * record_len]
        pos, row = 1, {}                       # byte 0 is the deletion flag
        for name, length in fields:
            row[name] = record[pos:pos + length].decode("latin1").strip()
            pos += length
        rows.append(row)
    return pd.DataFrame(rows)


def load_population_centers(state_codes):
    """Latitude and longitude of each state's 2020 center of population, indexed by StateCode."""
    path = _download(CENPOP_URL, "CenPop2020_Mean_ST.txt")
    df = pd.read_csv(path, dtype={"STATEFP": int}, encoding="utf-8-sig")
    return df.set_index("STATEFP").rename_axis("StateCode").loc[state_codes, ["LATITUDE", "LONGITUDE"]]


def _state_attributes():
    """Attribute table of the Census cartographic boundary file, indexed by StateCode."""
    path = _download(STATE_SHAPES_URL, "cb_2023_us_state_500k.zip")
    with zipfile.ZipFile(path) as z:
        dbf_name = next(n for n in z.namelist() if n.endswith(".dbf"))
        attributes = _read_dbf(z.read(dbf_name))
    attributes["StateCode"] = attributes["STATEFP"].astype(int)
    return attributes.set_index("StateCode")


def load_total_areas(state_codes):
    """Total area (land + water) of each state in square miles, indexed by StateCode."""
    by_state = _state_attributes()
    total_m2 = by_state["ALAND"].astype(float) + by_state["AWATER"].astype(float)
    return (total_m2 / SQ_METERS_PER_SQ_MILE).loc[state_codes].rename("total_area_sq_mi")


def load_land_areas(state_codes):
    """Land area of each state in square miles, indexed by StateCode (used by market_potential.py)."""
    land_m2 = _state_attributes()["ALAND"].astype(float)
    return (land_m2 / SQ_METERS_PER_SQ_MILE).loc[state_codes].rename("land_area_sq_mi")


def osrm_road_distances(centers):
    """Road distance matrix in miles from OSRM; NaN where no route exists."""
    coords = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in centers[["LATITUDE", "LONGITUDE"]].values)
    request = urllib.request.Request(OSRM_TABLE_URL.format(coords=coords), headers=HEADERS)
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.loads(response.read())
    if result.get("code") != "Ok":
        raise RuntimeError(f"OSRM request failed: {result.get('code')} {result.get('message')}")

    meters = np.array([[np.nan if d is None else d for d in row] for row in result["distances"]], dtype=float)
    return pd.DataFrame(meters / METERS_PER_MILE, index=centers.index, columns=centers.index)


def great_circle_distances(centers):
    """Haversine distance matrix in miles."""
    lat = np.radians(centers["LATITUDE"].to_numpy())
    lon = np.radians(centers["LONGITUDE"].to_numpy())
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    miles = 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))
    return pd.DataFrame(miles, index=centers.index, columns=centers.index)


def build_distance_matrix(state_to_code):
    state_codes = list(state_to_code.values())
    centers = load_population_centers(state_codes)
    areas = load_total_areas(state_codes)

    road = osrm_road_distances(centers).to_numpy()
    road = (road + road.T) / 2                      # symmetric; NaN stays NaN if either direction failed

    no_route = np.isnan(road)
    np.fill_diagonal(no_route, False)
    distances = np.where(no_route, great_circle_distances(centers).to_numpy(), road)

    np.fill_diagonal(distances, 0.5 * np.sqrt(areas.to_numpy() / np.pi))

    index = pd.Index(state_codes, name="StateCode")
    return (
        pd.DataFrame(distances, index=index, columns=state_codes),
        pd.DataFrame(no_route, index=index, columns=state_codes),
    )


def main():
    state_to_code, _ = load_states_metadata()
    code_to_state = {code: state for state, code in state_to_code.items()}

    distances, no_route = build_distance_matrix(state_to_code)
    assert distances.shape == (51, 51) and not distances.isna().any().any()

    distances.to_csv(OUTPUT_PATH)

    print(f"Wrote {distances.shape[0]}x{distances.shape[1]} distance matrix (miles) to {OUTPUT_PATH}")

    # States with no road route to any other state (Hawaii), then any remaining unroutable pairs
    isolated = no_route.sum(axis=1) == len(no_route) - 1
    print(f"No road route, great-circle used for all pairs of: "
          f"{', '.join(code_to_state[c] for c in no_route.index[isolated]) or 'none'}")
    others = no_route.loc[~isolated, ~isolated]
    pairs = [(code_to_state[i], code_to_state[j]) for i, j in zip(*np.nonzero(np.triu(others.to_numpy())))
             for i, j in [(others.index[i], others.columns[j])]]
    if pairs:
        print(f"Other pairs with great-circle fallback: {pairs}")


if __name__ == "__main__":
    main()
