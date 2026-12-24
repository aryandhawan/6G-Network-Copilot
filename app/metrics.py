"""
Metric extraction for Sionna RT results.

Pure NumPy on purpose: no Sionna / Dr.Jit imports. That keeps SionnaEngine small
and lets every function here be tested with plain arrays.

Conventions (from the Sionna RT 2.x docs)
-----------------------------------------
* Radio map RSS is in WATTS (rss = path_gain * transmit power). We convert to dBm.
* Path coefficients `a` are linear and unitless, so |a|^2 is the linear path gain.
* Path delays `tau` are in seconds. Negative values mark unused (padding) slots.
* Interaction type 0 means "no interaction", so a path whose interactions are all 0
  is the direct line-of-sight path.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- helpers

def to_numpy(x) -> np.ndarray:
    """Convert a Sionna / Dr.Jit / Mitsuba tensor (or any array-like) to NumPy."""
    if hasattr(x, "numpy"):
        try:
            return np.asarray(x.numpy())
        except Exception:
            pass
    return np.asarray(x)


def _pct(mask: np.ndarray) -> float:
    return round(float(mask.mean() * 100.0), 2)


def _db(linear: float) -> float:
    return round(float(10.0 * np.log10(linear)), 2)


def _to_rx_tx_paths(arr: np.ndarray, what: str) -> np.ndarray:
    """
    Bring an array to shape [num_rx, num_tx, num_paths].

    Sionna returns either that shape directly (synthetic arrays) or
    [num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths]. For delays and interaction
    flags we take antenna element 0 in the 5-D case.
    """
    if arr.ndim == 3:
        return arr
    if arr.ndim == 5:
        return arr[:, 0, :, 0, :]
    raise ValueError(f"{what}: unexpected shape {arr.shape} (expected 3-D or 5-D)")


def _path_power(a) -> np.ndarray:
    """Linear path power per path, shape [num_rx, num_tx, num_paths]."""
    if isinstance(a, (tuple, list)) and len(a) == 2:
        re = to_numpy(a[0]).astype(np.float64)
        im = to_numpy(a[1]).astype(np.float64)
        power = re**2 + im**2
    else:
        power = np.abs(to_numpy(a)) ** 2

    if power.ndim == 5:
        # [rx, rx_ant, tx, tx_ant, paths]: average over antenna pairs so the number
        # is a per-antenna-pair path gain, not inflated by the element count.
        power = power.mean(axis=(1, 3))
    elif power.ndim != 3:
        raise ValueError(f"a: unexpected shape {power.shape} (expected 3-D or 5-D)")
    return power


# --------------------------------------------------------------------------- radio map

def radio_map_metrics(rss_watts, threshold_dbm: float) -> dict:
    """
    Coverage metrics from a radio map's RSS tensor [num_tx, cells_y, cells_x] (watts).

    Each cell is served by its strongest transmitter, so metrics use the max over tx.

    dead_zone_pct   : % of ALL cells whose best signal is below the threshold
                      (includes cells with no signal at all).
    no_signal_pct   : % of cells with exactly zero power (unreachable, e.g. inside
                      buildings). A big part of dead_zone_pct is often this.
    signal percentiles are computed over cells that DO receive signal.
    """
    rss = to_numpy(rss_watts).astype(np.float64)
    if rss.ndim != 3:
        raise ValueError(f"rss: expected [num_tx, cells_y, cells_x], got {rss.shape}")

    rss = np.where(np.isfinite(rss) & (rss > 0.0), rss, 0.0)

    best_w = rss.max(axis=0)
    covered = best_w > 0.0

    best_dbm = np.full(best_w.shape, -np.inf)
    best_dbm[covered] = 10.0 * np.log10(best_w[covered] * 1e3)  # W -> mW -> dBm

    out = {
        "num_cells": int(best_w.size),
        "threshold_dbm": float(threshold_dbm),
        "dead_zone_pct": _pct(best_dbm < threshold_dbm),
        "no_signal_pct": _pct(~covered),
        "signal_dbm": None,
        "strongest_server_share_pct": None,
    }

    if covered.any():
        p10, p50, p90 = np.percentile(best_dbm[covered], [10, 50, 90])
        out["signal_dbm"] = {
            "p10": round(float(p10), 2),
            "p50": round(float(p50), 2),
            "p90": round(float(p90), 2),
        }
        # Which transmitter is strongest in how many covered cells.
        winners = rss[:, covered].argmax(axis=0)
        counts = np.bincount(winners, minlength=rss.shape[0])
        out["strongest_server_share_pct"] = [
            round(float(c / counts.sum() * 100.0), 2) for c in counts
        ]
    return out


# --------------------------------------------------------------------------- paths

def paths_metrics(a, tau, interactions, tx_names, rx_index: int = 0) -> dict:
    """
    Per-link metrics for one receiver against every transmitter.

    a            : Paths.a (real, imag tuple) or a complex array
    tau          : Paths.tau
    interactions : Paths.interactions (or None, then LOS is reported as None)
    tx_names     : transmitter names in the order they were added to the scene

    Per link:
      num_paths               valid propagation paths
      strongest_path_gain_db  strongest single path (per antenna pair, linear -> dB)
      total_path_gain_db      all paths summed in power (per antenna pair)
      rms_delay_spread_ns     power-weighted spread of path delays
      los                     True if a path with zero interactions exists
    """
    power = _path_power(a)                                              # [rx, tx, paths]
    delay = _to_rx_tx_paths(to_numpy(tau).astype(np.float64), "tau")    # [rx, tx, paths]
    if power.shape != delay.shape:
        raise ValueError(f"shape mismatch: a->{power.shape} vs tau->{delay.shape}")

    num_rx, num_tx, _ = power.shape
    if not 0 <= rx_index < num_rx:
        raise ValueError(f"rx_index {rx_index} out of range (num_rx={num_rx})")
    names = list(tx_names) if len(tx_names) == num_tx else [f"tx_{i}" for i in range(num_tx)]

    no_interaction = None
    if interactions is not None:
        try:
            has = (to_numpy(interactions) != 0).any(axis=0)   # any bounce at any depth
            has = _to_rx_tx_paths(has, "interactions")
            if has.shape == delay.shape:
                no_interaction = ~has
        except ValueError:
            no_interaction = None                              # LOS stays unknown

    links = []
    for j in range(num_tx):
        p = power[rx_index, j]
        d = delay[rx_index, j]
        valid = np.isfinite(p) & np.isfinite(d) & (d >= 0.0) & (p > 0.0)
        n = int(valid.sum())

        if n == 0:
            links.append({
                "tx": names[j], "num_paths": 0, "strongest_path_gain_db": None,
                "total_path_gain_db": None, "rms_delay_spread_ns": None, "los": False,
            })
            continue

        pv, dv = p[valid], d[valid]
        total = pv.sum()
        mean_delay = (pv * dv).sum() / total
        rms = float(np.sqrt(max((pv * dv**2).sum() / total - mean_delay**2, 0.0)))

        los = None
        if no_interaction is not None:
            los = bool((valid & no_interaction[rx_index, j]).any())

        links.append({
            "tx": names[j],
            "num_paths": n,
            "strongest_path_gain_db": _db(pv.max()),
            "total_path_gain_db": _db(total),
            "rms_delay_spread_ns": round(rms * 1e9, 2),
            "los": los,
        })

    ranked = [l for l in links if l["total_path_gain_db"] is not None]
    best_tx = max(ranked, key=lambda l: l["total_path_gain_db"])["tx"] if ranked else None
    return {"num_links": len(links), "best_tx": best_tx, "links": links}