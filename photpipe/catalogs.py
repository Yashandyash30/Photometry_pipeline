"""Filter-aware catalog routing and photometric transformations (u,g,r,i,z,B,V,R,I).

Free of CLI-only dependencies (typer/rich/questionary).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from photpipe.config import CANONICAL_FILTERS

PS1_DEC_MIN_DEG = -30.0

# Merged VizieR mirror chain: all existing photpipe mirrors + AutoPhOT mirrors
VIZIER_MIRRORS: tuple[str, ...] = (
    "vizier.idia.ac.za",
    "vizier.cfa.harvard.edu",
    "vizier.iucaa.in",
    "vizier.nao.ac.jp",
    "vizier.hia.nrc.ca",
    "vizier.ast.cam.ac.uk",
    "vizier.china-vo.org",
    "data.bao.ac.cn",
    "vizier.cds.unistra.fr",
)

_LAST_WORKING_VIZIER: str | None = None
_FAILED_VIZIER_HOSTS: set[str] = set()


def reset_vizier_mirror_cache() -> None:
    """Reset process-local VizieR mirror sticky winner and failed-host set."""
    global _LAST_WORKING_VIZIER
    _LAST_WORKING_VIZIER = None
    _FAILED_VIZIER_HOSTS.clear()


def ordered_vizier_mirrors(preferred_servers: list[str] | tuple[str, ...] | str | None = None) -> list[str]:
    """Return ordered VizieR mirrors: preferred -> last working -> untried -> previously failed."""
    preferred: list[str] = []
    if preferred_servers:
        raw = preferred_servers.split(",") if isinstance(preferred_servers, str) else list(preferred_servers)
        for item in raw:
            host = str(item).strip()
            if host and host not in preferred:
                preferred.append(host)

    hosts: list[str] = list(preferred)
    if _LAST_WORKING_VIZIER and _LAST_WORKING_VIZIER not in hosts:
        hosts.append(_LAST_WORKING_VIZIER)
    for host in VIZIER_MIRRORS:
        if host not in hosts and host not in _FAILED_VIZIER_HOSTS:
            hosts.append(host)
    for host in VIZIER_MIRRORS:
        if host not in hosts:
            hosts.append(host)
    return hosts


def vizier_query_region(
    center: Any,
    radius: Any,
    catalog: str,
    columns: list[str] | tuple[str, ...],
    row_limit: int = 3000,
    timeout: int = 15,
    preferred_servers: list[str] | tuple[str, ...] | str | None = None,
    vizier_cls: Any = None,
) -> tuple[Any, str | None]:
    """Query VizieR across the mirror failover chain; returns (table_or_None, server_or_None)."""
    global _LAST_WORKING_VIZIER
    if vizier_cls is None:
        try:
            from astroquery.vizier import Vizier as vizier_cls
        except Exception:
            return None, None

    for srv in ordered_vizier_mirrors(preferred_servers):
        try:
            v = vizier_cls(columns=list(columns), row_limit=row_limit, timeout=timeout)
            v.VIZIER_SERVER = srv
            res = v.query_region(center, radius=radius, catalog=catalog)
            _LAST_WORKING_VIZIER = srv
            _FAILED_VIZIER_HOSTS.discard(srv)
            if res and len(res) > 0:
                return res[0], srv
            return None, srv
        except Exception:
            _FAILED_VIZIER_HOSTS.add(srv)
            continue
    return None, None


def route_catalog_chain(
    filter_band: str,
    dec_deg: float | None = None,
    calibration_system: str = "auto",
    direct_vega_catalog: str = "APASS",
    science_mode: str = "grb",
) -> list[tuple[str, str | None]]:
    """Return ordered list of (calib_system, vega_catalog) attempts for filter_band & Dec."""
    band = str(filter_band).strip()
    in_ps1 = (dec_deg is None) or (float(dec_deg) > PS1_DEC_MIN_DEG)

    if band == "u":
        auto_chain: list[tuple[str, str | None]] = [
            ("SDSS", None),
            ("DIRECT_VEGA", "Landolt"),
        ]
    elif band == "z":
        auto_chain = []
        if in_ps1:
            auto_chain.append(("Pan-STARRS", None))
        auto_chain.append(("SDSS", None))
    elif band in ("g", "r", "i"):
        auto_chain = []
        if in_ps1:
            auto_chain.append(("Pan-STARRS", None))
        auto_chain.extend([
            ("SDSS", None),
            ("Gaia", None),
            ("DIRECT_VEGA", "APASS"),
        ])
    elif band in ("B", "V", "R", "I"):
        auto_chain = []
        if science_mode == "resolved_galaxy":
            auto_chain.append(("Gaia", None))
            if in_ps1:
                auto_chain.append(("Pan-STARRS", None))
        else:
            if in_ps1:
                auto_chain.append(("Pan-STARRS", None))
            auto_chain.append(("Gaia", None))
        if band in ("B", "V", "R"):
            auto_chain.append(("DIRECT_VEGA", "APASS"))
        auto_chain.append(("DIRECT_VEGA", "Landolt"))
    elif band == "U":
        auto_chain = [("DIRECT_VEGA", "Landolt")]
    elif band in ("G", "BP", "RP"):
        auto_chain = [("Gaia", None)]
    else:
        raise ValueError(f"Unsupported filter band '{band}'. Expected one of {CANONICAL_FILTERS}")

    if calibration_system == "auto":
        return auto_chain

    primary = (
        ("DIRECT_VEGA", direct_vega_catalog)
        if calibration_system == "DIRECT_VEGA"
        else (calibration_system, None)
    )
    chain = [primary]
    for item in auto_chain:
        if item not in chain:
            chain.append(item)
    return chain


def get_catalog_columns(
    calib_system: str,
    vega_catalog: str | None,
    filter_band: str,
) -> tuple[str, list[str], str | None, str | None]:
    """Return (vizier_id, columns, mag_col, err_col) for catalog & band."""
    if calib_system == "Pan-STARRS":
        cols = ["RAJ2000", "DEJ2000", "gmag", "e_gmag", "rmag", "e_rmag", "imag", "e_imag"]
        if filter_band == "z":
            cols = ["RAJ2000", "DEJ2000", "zmag", "e_zmag", "rmag", "e_rmag"]
        return ("II/349/ps1", cols, None, None)

    if calib_system == "Gaia":
        return ("I/355/gaiadr3", ["RA_ICRS", "DE_ICRS", "Gmag", "BPmag", "RPmag"], None, None)

    if calib_system == "SDSS":
        cols = ["RA_ICRS", "DE_ICRS", "gmag", "e_gmag", "rmag", "e_rmag", "imag", "e_imag"]
        if filter_band == "u":
            cols += ["umag", "e_umag"]
        elif filter_band == "z":
            cols += ["zmag", "e_zmag"]
        return ("V/154/sdss16", cols, None, None)

    if calib_system == "DIRECT_VEGA":
        vcat = vega_catalog or "APASS"
        if vcat == "APASS":
            valid_cols = {
                "V": ("Vmag", "e_Vmag"),
                "B": ("Bmag", "e_Bmag"),
                "g": ("g'mag", "e_g'mag", "g_mag", "e_g_mag"),
                "r": ("r'mag", "e_r'mag", "r_mag", "e_r_mag"),
                "i": ("i'mag", "e_i'mag", "i_mag", "e_i_mag"),
            }
            if filter_band not in valid_cols:
                raise ValueError(f"APASS has no direct column for filter '{filter_band}'. Available: {list(valid_cols)}")
            info = valid_cols[filter_band]
            if len(info) == 2:
                q_m, q_e = info
                r_m, r_e = info
            else:
                q_m, q_e, r_m, r_e = info
            return ("II/336/apass9", ["RAJ2000", "DEJ2000", q_m, q_e], r_m, r_e)

        if vcat == "Landolt":
            if filter_band not in ("U", "B", "V", "R", "I", "u"):
                raise ValueError(f"Landolt has no standard for filter '{filter_band}'. Available: U, B, V, R, I")
            cols = [
                "RAJ2000", "DEJ2000",
                "Vmag", "e_Vmag", "B-V", "e_B-V", "U-B", "e_U-B", "V-R", "e_V-R", "R-I", "e_R-I",
            ]
            return ("II/183A/table2", cols, None, None)

        if vcat == "Gaia":
            valid_cols = {"G": ("Gmag", "e_Gmag"), "BP": ("BPmag", "e_BPmag"), "RP": ("RPmag", "e_RPmag")}
            if filter_band not in valid_cols:
                raise ValueError(f"Direct Gaia has no column for '{filter_band}'. Available: {list(valid_cols)}")
            q_m, q_e = valid_cols[filter_band]
            return ("I/355/gaiadr3", ["RA_ICRS", "DE_ICRS", q_m, q_e], q_m, q_e)

        raise ValueError(f"Unknown DIRECT_VEGA_CATALOG: {vcat}")

    raise ValueError(f"Unknown CALIBRATION_SYSTEM: {calib_system}")


def lupton_transform(
    g: np.ndarray | None,
    r: np.ndarray | None,
    i: np.ndarray | None,
    e_g: np.ndarray | None,
    e_r: np.ndarray | None,
    e_i: np.ndarray | None,
    target_band: str,
    u: np.ndarray | None = None,
    e_u: np.ndarray | None = None,
    z: np.ndarray | None = None,
    e_z: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Native AB for u/g/r/i/z, or Lupton (2005) color transforms for B/V/R/I."""
    if target_band == "u":
        if u is None or e_u is None:
            raise ValueError("u-band requires native SDSS u magnitudes (u, e_u).")
        return np.asarray(u, dtype=float), np.asarray(e_u, dtype=float)
    if target_band == "z":
        if z is None or e_z is None:
            raise ValueError("z-band requires native Pan-STARRS/SDSS z magnitudes (z, e_z).")
        return np.asarray(z, dtype=float), np.asarray(e_z, dtype=float)

    g_a = np.asarray(g, dtype=float)
    r_a = np.asarray(r, dtype=float)
    i_a = np.asarray(i, dtype=float)
    eg_a = np.asarray(e_g, dtype=float)
    er_a = np.asarray(e_r, dtype=float)
    ei_a = np.asarray(e_i, dtype=float)

    if target_band == "g":
        return g_a, eg_a
    if target_band == "r":
        return r_a, er_a
    if target_band == "i":
        return i_a, ei_a
    if target_band == "V":
        return g_a - 0.5784 * (g_a - r_a) - 0.0038, np.sqrt((0.4216**2) * (eg_a**2) + (0.5784**2) * (er_a**2))
    if target_band == "B":
        return g_a + 0.3130 * (g_a - r_a) + 0.2271, np.sqrt((1.3130**2) * (eg_a**2) + (0.3130**2) * (er_a**2))
    if target_band == "R":
        return r_a - 0.2936 * (r_a - i_a) - 0.1439, np.sqrt((0.7064**2) * (er_a**2) + (0.2936**2) * (ei_a**2))
    if target_band == "I":
        return r_a - 1.2444 * (r_a - i_a) - 0.3820, np.sqrt((0.2444**2) * (er_a**2) + (1.2444**2) * (ei_a**2))

    raise ValueError(f"Unknown target_band '{target_band}' for Lupton/AB transform.")


def riello_gaia_transform(
    G: np.ndarray,
    bp: np.ndarray,
    rp: np.ndarray,
    target_band: str,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """ESA Gaia DR3 transformations (Riello et al. 2021, A&A 649, A3, Table C.2).

    Explicitly rejects u and z (returns None, None with a clear warning) instead
    of emitting unverified polynomials or silent NaNs.
    """
    G_a = np.asarray(G, dtype=float)
    bp_a = np.asarray(bp, dtype=float)
    rp_a = np.asarray(rp, dtype=float)
    c = bp_a - rp_a

    if target_band in ("u", "U", "z"):
        warnings.warn(
            f"[Catalog] Gaia DR3 has no reliable Riello+2021 transformation for '{target_band}'-band; "
            "route to SDSS/Pan-STARRS (AB) or Landolt standards instead.",
            UserWarning,
            stacklevel=2,
        )
        return None, None

    if target_band == "V":
        return G_a - (-0.02704 + 0.01424 * c - 0.2156 * c**2 + 0.01426 * c**3), np.full(len(G_a), 0.030)
    if target_band == "R":
        return G_a - (-0.02275 + 0.3961 * c - 0.1243 * c**2 - 0.01396 * c**3 + 0.003775 * c**4), np.full(len(G_a), 0.032)
    if target_band == "I":
        return G_a - (0.01753 + 0.76 * c - 0.0991 * c**2), np.full(len(G_a), 0.038)
    if target_band == "g":
        return G_a - (0.2199 - 0.6365 * c - 0.1548 * c**2 + 0.0064 * c**3), np.full(len(G_a), 0.075)
    if target_band == "r":
        return G_a - (-0.09837 + 0.08592 * c + 0.1907 * c**2 - 0.1701 * c**3 + 0.02263 * c**4), np.full(len(G_a), 0.038)
    if target_band == "i":
        return G_a - (-0.293 + 0.6404 * c - 0.09609 * c**2 - 0.002104 * c**3), np.full(len(G_a), 0.041)
    if target_band == "B":
        g_sdss = G_a - (0.2199 - 0.6365 * c - 0.1548 * c**2 + 0.0064 * c**3)
        r_sdss = G_a - (-0.09837 + 0.08592 * c + 0.1907 * c**2 - 0.1701 * c**3 + 0.02263 * c**4)
        return g_sdss + 0.3130 * (g_sdss - r_sdss) + 0.2271, np.full(len(G_a), 0.085)
    if target_band == "G":
        return G_a, np.full(len(G_a), 0.010)
    if target_band == "BP":
        return bp_a, np.full(len(G_a), 0.010)
    if target_band == "RP":
        return rp_a, np.full(len(G_a), 0.010)

    warnings.warn(f"[Catalog] Unknown target_band '{target_band}' for Gaia DR3 transformation.", UserWarning, stacklevel=2)
    return None, None


def _col_as_float(table: Any, col_name: str) -> np.ndarray:
    col = table[col_name]
    if hasattr(col, "filled"):
        return np.asarray(col.filled(np.nan), dtype=float)
    return np.asarray(col, dtype=float)


def landolt_reconstruct_band(table: Any, target_band: str) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct Landolt U, B, V, R, I magnitudes + errors from Vmag and color indices."""
    V = _col_as_float(table, "Vmag")
    eV = _col_as_float(table, "e_Vmag") if "e_Vmag" in table.colnames else np.full(len(V), 0.02)

    if target_band == "V":
        return V, eV

    if target_band == "B":
        bv = _col_as_float(table, "B-V")
        ebv = _col_as_float(table, "e_B-V") if "e_B-V" in table.colnames else np.full(len(V), 0.02)
        return V + bv, np.sqrt(eV**2 + ebv**2)

    if target_band in ("U", "u"):
        bv = _col_as_float(table, "B-V")
        ub = _col_as_float(table, "U-B")
        ebv = _col_as_float(table, "e_B-V") if "e_B-V" in table.colnames else np.full(len(V), 0.02)
        eub = _col_as_float(table, "e_U-B") if "e_U-B" in table.colnames else np.full(len(V), 0.03)
        return V + bv + ub, np.sqrt(eV**2 + ebv**2 + eub**2)

    if target_band == "R":
        vr = _col_as_float(table, "V-R")
        evr = _col_as_float(table, "e_V-R") if "e_V-R" in table.colnames else np.full(len(V), 0.02)
        return V - vr, np.sqrt(eV**2 + evr**2)

    if target_band == "I":
        vr = _col_as_float(table, "V-R")
        ri = _col_as_float(table, "R-I")
        evr = _col_as_float(table, "e_V-R") if "e_V-R" in table.colnames else np.full(len(V), 0.02)
        eri = _col_as_float(table, "e_R-I") if "e_R-I" in table.colnames else np.full(len(V), 0.02)
        return V - vr - ri, np.sqrt(eV**2 + evr**2 + eri**2)

    raise ValueError(f"Landolt does not support band '{target_band}'.")
