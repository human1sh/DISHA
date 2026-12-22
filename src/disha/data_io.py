"""Data loaders for ISRO CartoDEM 30 m, gpsjam.org H3 CSVs, and IGS MGEX RINEX 3.x files."""

from __future__ import annotations

import csv
import gzip
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h3
import numpy as np
import rasterio

# Approximate EGM96 geoid undulation (N = h_ellip - H_orth) over representative regions (meters).
# In Ladakh (34N, 77E) N ~ -32 m; in Arunachal (27.5N, 94.5E) N ~ -44 m.
DEFAULT_GEOID_N_M = {
    "ladakh_ridge": -32.0,
    "arunachal_valley": -44.0,
}

WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3
EARTH_R_MEAN = 6371000.0


@dataclass
class DemPatch:
    name: str
    elev: np.ndarray  # float64 orthometric elevation (m), shape (H, W)
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    e_min: float
    e_max: float
    n_min: float
    n_max: float
    dx: float  # meters / col
    dy: float  # meters / row
    center_lat: float
    center_lon: float
    geoid_n_m: float


def load_cartodem_patch(
    tif_path: Path,
    name: str,
    crop_size: int = 800,
    row_offset: Optional[int] = None,
    col_offset: Optional[int] = None,
    prefer_steepest: bool = False,
) -> DemPatch:
    """Load a local ENU-scaled patch from a real ISRO CartoDEM 30 m GeoTIFF."""
    with rasterio.open(tif_path) as src:
        h, w = src.height, src.width
        cs = min(crop_size, h, w)
        if prefer_steepest and row_offset is None and col_offset is None and h > cs and w > cs:
            # Scan strided thumbnails to find the highest-relief mountain gorge window
            step = max(cs // 2, 1)
            best_std = -1.0
            best_rc = ((h - cs) // 2, (w - cs) // 2)
            for rr in range(0, h - cs + 1, step):
                for cc in range(0, w - cs + 1, step):
                    win = rasterio.windows.Window(cc, rr, cs, cs)
                    arr = src.read(1, window=win, out_shape=(100, 100)).astype(np.float64)
                    if src.nodata is not None:
                        arr = np.where(arr == src.nodata, np.nan, arr)
                    arr = np.where(arr < -200.0, np.nan, arr)
                    s = float(np.nanstd(arr)) if np.isfinite(arr).any() else -1.0
                    if s > best_std:
                        best_std = s
                        best_rc = (rr, cc)
            r0, c0 = best_rc
        else:
            r0 = (h - cs) // 2 if row_offset is None else int(np.clip(row_offset, 0, h - cs))
            c0 = (w - cs) // 2 if col_offset is None else int(np.clip(col_offset, 0, w - cs))
        window = rasterio.windows.Window(c0, r0, cs, cs)
        data = src.read(1, window=window).astype(np.float64)
        nodata = src.nodata
        if nodata is not None:
            data = np.where(data == nodata, np.nan, data)
        data = np.where(data < -200.0, np.nan, data)
        # Fill sparse nodata holes using median of valid cells
        if np.isnan(data).any():
            med = float(np.nanmedian(data))
            data = np.where(np.isnan(data), med, data)

        tr = src.window_transform(window)
        lon_min = float(tr.c)
        lat_max = float(tr.f)
        dlon = float(tr.a)
        dlat = float(abs(tr.e))
        lon_max = lon_min + cs * dlon
        lat_min = lat_max - cs * dlat

    center_lat = 0.5 * (lat_min + lat_max)
    center_lon = 0.5 * (lon_min + lon_max)

    # Local tangent-plane metric spacing (meters)
    m_per_deg_lat = 111132.92 - 559.82 * math.cos(2.0 * math.radians(center_lat))
    m_per_deg_lon = 111412.84 * math.cos(math.radians(center_lat))
    dx = dlon * m_per_deg_lon
    dy = dlat * m_per_deg_lat
    width_m = (cs - 1) * dx
    height_m = (cs - 1) * dy

    return DemPatch(
        name=name,
        elev=data,
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
        e_min=-0.5 * width_m,
        e_max=0.5 * width_m,
        n_min=-0.5 * height_m,
        n_max=0.5 * height_m,
        dx=dx,
        dy=dy,
        center_lat=center_lat,
        center_lon=center_lon,
        geoid_n_m=DEFAULT_GEOID_N_M.get(name, -35.0),
    )


def sample_dem_bilinear(patch: DemPatch, e: np.ndarray, n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample elevation at local ENU (e, n) coordinates. Returns (z, in_bounds)."""
    e_arr = np.asarray(e, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    nrows, ncols = patch.elev.shape

    col = (e_arr - patch.e_min) / patch.dx
    row = (patch.n_max - n_arr) / patch.dy
    in_bounds = (col >= 0.0) & (col <= (ncols - 1)) & (row >= 0.0) & (row <= (nrows - 1))

    col_c = np.clip(col, 0.0, ncols - 1.0 - 1e-9)
    row_c = np.clip(row, 0.0, nrows - 1.0 - 1e-9)
    c0 = np.floor(col_c).astype(np.int64)
    r0 = np.floor(row_c).astype(np.int64)
    c1 = np.minimum(c0 + 1, ncols - 1)
    r1 = np.minimum(r0 + 1, nrows - 1)
    fc = col_c - c0
    fr = row_c - r0

    v00 = patch.elev[r0, c0]
    v01 = patch.elev[r0, c1]
    v10 = patch.elev[r1, c0]
    v11 = patch.elev[r1, c1]
    z = (v00 * (1.0 - fc) + v01 * fc) * (1.0 - fr) + (v10 * (1.0 - fc) + v11 * fc) * fr
    return z, in_bounds


def load_gpsjam_india(
    csv_path: Path,
    lat_bounds: Tuple[float, float] = (6.0, 38.0),
    lon_bounds: Tuple[float, float] = (66.0, 99.0),
) -> List[Dict[str, float | str]]:
    """Parse a gpsjam.org daily H3-res-4 CSV and filter to the India bounding box."""
    rows: List[Dict[str, float | str]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            hx = r.get("hex", "").strip()
            if not hx:
                continue
            try:
                lat, lon = h3.cell_to_latlng(hx)
            except Exception:
                continue
            if not (lat_bounds[0] <= lat <= lat_bounds[1] and lon_bounds[0] <= lon <= lon_bounds[1]):
                continue
            good = int(float(r.get("count_good_aircraft", 0) or 0))
            bad = int(float(r.get("count_bad_aircraft", 0) or 0))
            total = good + bad
            frac_bad = (bad / total) if total > 0 else 0.0
            rows.append(
                {
                    "hex": hx,
                    "lat": float(lat),
                    "lon": float(lon),
                    "good": good,
                    "bad": bad,
                    "total": total,
                    "frac_bad": float(frac_bad),
                }
            )
    return rows


def summarize_gpsjam(rows: List[Dict[str, float | str]]) -> Dict[str, float | int]:
    if not rows:
        return {
            "n_hex": 0,
            "n_high": 0,
            "n_medium": 0,
            "total_aircraft": 0,
            "bad_aircraft": 0,
            "max_frac_bad": 0.0,
            "mean_frac_bad": 0.0,
        }
    total_ac = sum(int(r["total"]) for r in rows)
    bad_ac = sum(int(r["bad"]) for r in rows)
    fracs = [float(r["frac_bad"]) for r in rows]
    return {
        "n_hex": len(rows),
        "n_high": sum(1 for f in fracs if f > 0.10),
        "n_medium": sum(1 for f in fracs if 0.02 <= f <= 0.10),
        "total_aircraft": total_ac,
        "bad_aircraft": bad_ac,
        "max_frac_bad": float(max(fracs)),
        "mean_frac_bad": float(np.mean(fracs)),
    }


@dataclass
class RinexObsSummary:
    station: str
    filepath: str
    approx_xyz: Tuple[float, float, float]
    lat_deg: float
    lon_deg: float
    height_m: float
    n_epochs: int
    constellations: List[str]
    sat_counts_per_epoch: Dict[str, np.ndarray]  # constellation -> (n_epochs,)
    cn0_by_constellation: Dict[str, List[float]]  # constellation -> all C/N0 dB-Hz values
    epoch_hours: np.ndarray


def ecef_to_geodetic(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """Convert ECEF (m) to WGS84 (lat_deg, lon_deg, height_m)."""
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    for _ in range(8):
        sin_lat = math.sin(lat)
        n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        h = p / max(math.cos(lat), 1e-12) - n
        lat = math.atan2(z, p * (1.0 - WGS84_E2 * n / max(n + h, 1.0)))
    sin_lat = math.sin(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    h = p / max(math.cos(lat), 1e-12) - n
    return math.degrees(lat), math.degrees(lon), h


def _open_text_auto(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, "r", encoding="utf-8", errors="ignore")


def parse_rinex3_obs(path: Path, station: str, max_epochs: int = 2880) -> RinexObsSummary:
    """Parse RINEX 3.x observation file (plain or .gz) extracting C/N0 and per-constellation counts."""
    approx_xyz = (0.0, 0.0, 0.0)
    obs_types: Dict[str, List[str]] = {}
    last_sys = None
    in_header = True
    epoch_hours: List[float] = []
    sat_counts: Dict[str, List[int]] = {}
    cn0_vals: Dict[str, List[float]] = {}

    with _open_text_auto(path) as f:
        for line in f:
            if in_header:
                label = line[60:80].strip()
                if label == "APPROX POSITION XYZ":
                    parts = line[:60].split()
                    if len(parts) >= 3:
                        approx_xyz = (float(parts[0]), float(parts[1]), float(parts[2]))
                elif label == "SYS / # / OBS TYPES":
                    sys_char = line[0].strip()
                    if sys_char:
                        last_sys = sys_char
                        obs_types[last_sys] = []
                    if last_sys:
                        obs_types[last_sys].extend(line[7:60].split())
                elif label == "END OF HEADER":
                    in_header = False
                    for s in obs_types:
                        sat_counts[s] = []
                        cn0_vals[s] = []
                continue

            if line.startswith(">"):
                if len(epoch_hours) >= max_epochs:
                    break
                parts = line[1:].split()
                if len(parts) >= 6:
                    hh, mm, ss = int(parts[3]), int(parts[4]), float(parts[5])
                    epoch_hours.append(hh + mm / 60.0 + ss / 3600.0)
                    for s in sat_counts:
                        sat_counts[s].append(0)
                continue

            if not epoch_hours or len(line) < 3:
                continue
            sys_c = line[0]
            if sys_c not in obs_types:
                continue
            sat_counts[sys_c][-1] += 1

            # Grab first S-code (SNR / C/N0) available for this constellation
            codes = obs_types[sys_c]
            s_indices = [idx for idx, c in enumerate(codes) if c.startswith("S")]
            for idx in s_indices[:1]:
                start = 3 + idx * 16
                raw = line[start : start + 14].strip()
                if raw:
                    try:
                        val = float(raw)
                        if 5.0 <= val <= 65.0:
                            cn0_vals[sys_c].append(val)
                    except ValueError:
                        pass

    lat, lon, h = ecef_to_geodetic(*approx_xyz) if any(approx_xyz) else (0.0, 0.0, 0.0)
    constellations = sorted(s for s, vals in sat_counts.items() if any(vals))
    return RinexObsSummary(
        station=station,
        filepath=str(path),
        approx_xyz=approx_xyz,
        lat_deg=lat,
        lon_deg=lon,
        height_m=h,
        n_epochs=len(epoch_hours),
        constellations=constellations,
        sat_counts_per_epoch={s: np.asarray(sat_counts[s], dtype=np.int32) for s in constellations},
        cn0_by_constellation={s: cn0_vals[s] for s in constellations},
        epoch_hours=np.asarray(epoch_hours, dtype=np.float64),
    )


@dataclass
class NavEphemeris:
    sys: str
    prn: str
    # Minimal Keplerian orbital elements for az/el sky geometry propagation
    sqrt_a: float
    e: float
    i0: float
    omega0: float
    omega: float
    m0: float
    toe: float
    dn: float = 0.0
    idot: float = 0.0
    omega_dot: float = 0.0


def _rinex_float(s: str) -> float:
    s = s.strip().replace("D", "E").replace("d", "e")
    return float(s) if s else 0.0


def parse_rinex3_nav_keplerian(path: Path, keep_sys: Tuple[str, ...] = ("G", "I")) -> List[NavEphemeris]:
    """Extract one latest Keplerian broadcast ephemeris per satellite for GPS ('G') and NavIC ('I')."""
    ephems: Dict[str, NavEphemeris] = {}
    in_header = True
    with _open_text_auto(path) as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i]
        if in_header:
            if "END OF HEADER" in line:
                in_header = False
            i += 1
            continue
        if len(line) < 23:
            i += 1
            continue
        sys_c = line[0]
        prn = line[:3].strip()
        if sys_c in ("G", "E", "C", "J", "I") and len(prn) == 3 and prn[1:].isdigit():
            # Keplerian nav record has 8 lines total (1 header + 7 orbit lines)
            if i + 7 < len(lines) and sys_c in keep_sys:
                try:
                    l1, l2, l3, l4, l5 = lines[i + 1], lines[i + 2], lines[i + 3], lines[i + 4], lines[i + 5]
                    dn = _rinex_float(l1[42:61])
                    m0 = _rinex_float(l1[61:80])
                    ecc = _rinex_float(l2[23:42])
                    sqrt_a = _rinex_float(l2[61:80])
                    toe = _rinex_float(l3[4:23])
                    omega0 = _rinex_float(l3[42:61])
                    i0 = _rinex_float(l4[4:23])
                    omega = _rinex_float(l4[42:61])
                    omega_dot = _rinex_float(l4[61:80])
                    idot = _rinex_float(l5[4:23])
                    if sqrt_a > 1000.0:
                        ephems[prn] = NavEphemeris(
                            sys=sys_c,
                            prn=prn,
                            sqrt_a=sqrt_a,
                            e=ecc,
                            i0=i0,
                            omega0=omega0,
                            omega=omega,
                            m0=m0,
                            toe=toe,
                            dn=dn,
                            idot=idot,
                            omega_dot=omega_dot,
                        )
                except ValueError:
                    pass
            i += 8
        elif sys_c in ("R", "S"):
            i += 4
        else:
            i += 1
    return sorted(ephems.values(), key=lambda x: x.prn)


def load_gnss_imu_csv(csv_path: Path) -> Dict[str, np.ndarray]:
    """Load a pre-parsed real-world GNSS+IMU CSV log for replay in DISHA.

    Expected columns (case-insensitive):
      - timestamp_s (or t_s)
      - gnss_e_m, gnss_n_m (local ENU meters)
      - d_east_ins_m, d_north_ins_m (per-step IMU dead-reckoning displacements)
      - optional: true_e_m, true_n_m, h_agl_m, z_baro_m, is_attacked (0/1)
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"GNSS+IMU CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Empty GNSS+IMU CSV: {csv_path}")
    keys = {k.strip().lower(): k for k in rows[0].keys()}

    def _col(name: str, alt: str | None = None, required: bool = True) -> np.ndarray | None:
        raw_k = keys.get(name) or (keys.get(alt) if alt else None)
        if raw_k is None:
            if required:
                raise KeyError(f"Missing required column '{name}' in {csv_path}; found {list(rows[0].keys())}")
            return None
        return np.array([float(r[raw_k]) if r[raw_k] != "" else np.nan for r in rows], dtype=np.float64)

    out: Dict[str, np.ndarray] = {
        "t": _col("timestamp_s", "t_s"),  # type: ignore[dict-item]
        "gnss_e": _col("gnss_e_m"),  # type: ignore[dict-item]
        "gnss_n": _col("gnss_n_m"),  # type: ignore[dict-item]
        "d_east_ins": _col("d_east_ins_m"),  # type: ignore[dict-item]
        "d_north_ins": _col("d_north_ins_m"),  # type: ignore[dict-item]
    }
    for opt, key in (("true_e_m", "true_e"), ("true_n_m", "true_n"), ("h_agl_m", "h_agl_obs"), ("z_baro_m", "z_baro_obs")):
        arr = _col(opt, required=False)
        if arr is not None:
            out[key] = arr
    atk = _col("is_attacked", required=False)
    out["is_attacked"] = (atk > 0.5) if atk is not None else np.zeros(len(rows), dtype=bool)
    return out
