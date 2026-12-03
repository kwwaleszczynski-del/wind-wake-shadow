"""Analysis steps: farm set-up, wind climate, wake model runs, SCADA comparison and shadow flicker.

Each step returns plain arrays / DataFrames; the CLI writes them to results/, the charts and the web page.

Usage:
    farm = load_farm(Path("data"))
    scada = kelmarsh.load_scada(list(range(2016, 2022)), Path("data"))
    climate, ti = wind_climate_from_scada(scada, farm)
    wake_res = run_wake(farm, climate, ti)
    val = run_validation(scada, farm, climate, ti)
    shade = run_shadow(farm, scada, sunshine_fraction)
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from wind_wake_shadow import kelmarsh, shadow, validation, wake
from wind_wake_shadow.layout import bearing_deg, circular_mean_deg, free_stream, to_local
from wind_wake_shadow.turbine import DIAMETER_M, farm_turbines

FLOW_WS = 8.0
FLOW_STEP_M = 20.0
FLOW_HALF_X, FLOW_HALF_Y = 1500.0, 1300.0
MAP_DIRECTIONS = (240.0, 302.0, 143.0, 60.0)       # prevailing SW, along row T3-T5-T6, T1 -> T2, NE
ANIMATION_STEP_DEG = 5.0
SIGMAS = (0.0, 2.5, 5.0, 7.5)
TI_RANGE_WS = (7.5, 8.5)
TI_SENSITIVITY = (0.08, 0.10)     # nacelle anemometers sit behind the rotor, so the measured TI is probably high
N_BOOT = 200
SHADOW_HALF_WIDTH_M = 2300.0      # farm half-extent (~460 m) + the largest reach compared (20 D = 1840 m)
SHADOW_STEP_M = 10.0
SHADOW_YEAR = 2021
# LAI mean blade depth = (max chord + chord at 0.9 R) / 2. MM92 blade drawings are not public; 45 m blades of this
# class have a maximum chord of about 3.0-3.6 m and about 1.0-1.3 m at 0.9 R, hence 2.2 m and a 1.8-2.6 m range.
MEAN_BLADE_DEPTH_M = 2.2
BLADE_DEPTH_RANGE_M = (1.8, 2.6)
log = logging.getLogger(__name__)


@dataclass
class Farm:
    static: pd.DataFrame
    x: np.ndarray
    y: np.ndarray
    lat: float
    lon: float

    @property
    def hub_heights(self) -> np.ndarray:
        return self.static["hub_height_m"].to_numpy()

    @property
    def level_hub_heights(self) -> np.ndarray:
        """Hub heights above the mean ground level, i.e. hubs kept at their altitude in a flat-terrain model."""
        ground = self.static["elevation_m"].to_numpy()
        return ground + self.hub_heights - ground.mean()

    def turbines(self):
        return farm_turbines(self.hub_heights)

    def shadow_turbines(self) -> shadow.Turbines:
        return shadow.Turbines(self.x, self.y, self.hub_heights, self.static["rotor_diameter_m"].to_numpy() / 2)

    @property
    def labels(self) -> list[str]:
        return [f"T{t}" for t in self.static.index]


def load_farm(data_dir: Path) -> Farm:
    static = kelmarsh.read_static(data_dir)
    x, y = to_local(static["lat"], static["lon"])
    return Farm(static, x, y, float(static["lat"].mean()), float(static["lon"].mean()))


def close_pairs(farm: Farm, max_spacing_d: float = 6.0) -> list[tuple[int, int, float, float]]:
    """(upstream, downstream, spacing in D, wind direction that aligns them) for turbine pairs closer than the limit."""
    pairs = []
    for i in range(len(farm.x)):
        for j in range(len(farm.x)):
            dist = np.hypot(farm.x[j] - farm.x[i], farm.y[j] - farm.y[i]) / DIAMETER_M
            if i != j and dist <= max_spacing_d:
                pairs.append((i, j, float(dist), float(bearing_deg(farm.x[j], farm.y[j], farm.x[i], farm.y[i]))))
    return sorted(pairs, key=lambda p: p[2])


# --- wind climate ---------------------------------------------------------------------------------------------

def wind_climate_from_scada(scada: pd.DataFrame, farm: Farm) -> tuple[pd.DataFrame, float]:
    """Sector frequencies + Weibull fits of the free-stream wind speed at 78.5 m, and the ambient TI.

    Free-stream wind speed: mean of the two nacelle anemometers of turbines outside every disturbed sector,
    scaled to 78.5 m with the power-law shear. Ambient TI: median std/mean of those anemometers at 7.5-8.5 m/s.
    """
    after = scada.index.get_level_values("timestamp") >= farm.static["cod"].max()
    s = scada[after]
    ws = s[["ws1", "ws2"]].mean(axis=1, skipna=False).fillna(s["ws"]).unstack("turbine")
    ti = (s["ws_std"] / s["ws"]).unstack("turbine").reindex(ws.index)
    wdir = s["wind_dir"].unstack("turbine").reindex(ws.index)
    wd = circular_mean_deg(wdir.to_numpy(), axis=1)
    ok = np.isfinite(wd)
    free = free_stream(farm.x, farm.y, np.arange(360), DIAMETER_M)[np.round(wd[ok]).astype(int) % 360]
    scale = (wake.REF_HEIGHT_M / farm.hub_heights) ** wake.SHEAR_ALPHA
    ws_free = np.where(free, ws.to_numpy()[ok] * scale, np.nan)
    with warnings.catch_warnings():  # records without any free-stream reading stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        ws_ref = np.nanmean(ws_free, axis=1)
    climate = wake.wind_climate(ws_ref, wd[ok])
    ti_free = np.where(free & (ws_free >= TI_RANGE_WS[0]) & (ws_free <= TI_RANGE_WS[1]), ti.to_numpy()[ok], np.nan)
    ambient_ti = float(np.nanmedian(ti_free))
    width = 360.0 / len(climate)                      # same sectors as the Weibull fits; TI only reported
    sector = np.floor(((wd[ok] + width / 2) % 360.0) / width) * width
    by_sector = pd.Series(ti_free.ravel()).groupby(np.repeat(sector, ti_free.shape[1])).median()
    climate["ti_median"] = by_sector.reindex(climate.index).to_numpy()
    log.info("wind climate from %d records: mean free-stream speed %.2f m/s, ambient TI %.3f",
             np.isfinite(ws_ref).sum(), np.nanmean(ws_ref), ambient_ti)
    return climate, ambient_ti


# --- wake models ----------------------------------------------------------------------------------------------

def flow_axes() -> tuple[np.ndarray, np.ndarray]:
    return (np.arange(-FLOW_HALF_X, FLOW_HALF_X + 1, FLOW_STEP_M),
            np.arange(-FLOW_HALF_Y, FLOW_HALF_Y + 1, FLOW_STEP_M))


def run_wake(farm: Farm, climate: pd.DataFrame, ti: float) -> dict:
    """AEP with/without wakes and per-sector losses for every model; flow maps for the figures and animation."""
    wts, types = farm.turbines()
    site = wake.make_site(climate, ti=ti)
    xs, ys = flow_axes()
    anim_wd = np.arange(0.0, 360.0, ANIMATION_STEP_DEG)
    out = {"aep": {}, "sectors": {}, "maps": {}, "xs": xs, "ys": ys, "anim_wd": anim_wd}
    for name in wake.MODELS:
        model = wake.make_model(name, site, wts)
        sim = model(farm.x, farm.y, type=types)
        out["aep"][name] = wake.aep_by_turbine(sim)
        out["sectors"][name] = wake.loss_by_sector(sim)
        out["maps"][name] = wake.flow_field(model, farm.x, farm.y, types, MAP_DIRECTIONS, FLOW_WS, xs, ys)
        log.info("%s: farm wake loss %.2f %%", name, out["aep"][name].loc["farm", "wake_loss_pct"])
    main = wake.make_model("gaussian", site, wts)
    out["animation"] = wake.flow_field(main, farm.x, farm.y, types, anim_wd, FLOW_WS, xs, ys)
    return out


# --- SCADA comparison -----------------------------------------------------------------------------------------

def validation_records(scada: pd.DataFrame, farm: Farm) -> dict:
    """SCADA records for the comparison (all turbines in partial load, 5-10 m/s), with ws_ref and day."""
    rec = validation.select_records(scada, farm.static, farm.x, farm.y)
    ws_ref = validation.reference_wind_speed(validation.normalise(rec["power"], rec["free"])["ref"])
    keep = (ws_ref >= validation.WS_RANGE[0]) & (ws_ref <= validation.WS_RANGE[1])
    rec = {k: (v if k == "turbines" else v[keep]) for k, v in rec.items()}
    rec["ws_ref"] = ws_ref[keep]
    rec["days"] = pd.DatetimeIndex(rec["time"]).normalize()
    return rec


def model_tables(farm: Farm, climate: pd.DataFrame, ti: float, hub_heights=None) -> dict[str, np.ndarray]:
    """Power table (WD_GRID x WS_GRID x turbine) of every model; only TI matters, each record has its own wd, ws."""
    wts, types = farm_turbines(farm.hub_heights if hub_heights is None else hub_heights)
    site = wake.make_site(climate, ti=ti)
    return {name: wake.power_table(wake.make_model(name, site, wts), farm.x, farm.y, types,
                                   validation.WD_GRID, validation.WS_GRID) for name in wake.MODELS}


def run_validation(scada: pd.DataFrame, farm: Farm, climate: pd.DataFrame, ti: float, n_boot: int = N_BOOT) -> dict:
    """Measured vs modelled normalised power per direction bin for every model and direction spread.

    Also: a day-block bootstrap of the sample wake losses and RMSEs, and the models re-run with the hubs kept at
    their altitude (``Farm.level_hub_heights``) to see how much the ground elevation differences matter.
    """
    rec = validation_records(scada, farm)
    days = rec["days"]
    meas = validation.normalise(rec["power"], rec["free"])
    measured = validation.binned_ratio(meas, rec["wd"], days)
    mask = validation.waked_bins(rec["free"], rec["wd"])
    log.info("validation: %d records (%d days), measured farm efficiency %.4f", len(days), days.nunique(),
             validation.farm_efficiency(meas))

    tables = model_tables(farm, climate, ti)
    rows, curves, efficiency = [], {}, {"measured": validation.farm_efficiency(meas, rec["wd"])}
    for name, table in tables.items():
        for sigma in SIGMAS:
            norm = validation.normalise(validation.model_records(table, rec["wd"], rec["ws_ref"], sigma), rec["free"])
            c = validation.binned_ratio(norm, rec["wd"])
            curves[(name, sigma)] = c
            if sigma == 0.0:
                efficiency[name] = validation.farm_efficiency(norm, rec["wd"])
            rows.append({"model": name, "sigma_deg": sigma,
                         "wake_loss_pct": 100 * (1 - validation.farm_efficiency(norm)),
                         "rmse_waked": validation.rmse(measured, c, mask)})
    summary = pd.DataFrame(rows)
    measured_loss = 100 * (1 - validation.farm_efficiency(meas))
    summary.insert(3, "measured_wake_loss_pct", measured_loss)
    pairs = close_pairs(farm)
    deficits = validation.pair_deficits(measured, {name: curves[(name, 0.0)] for name in wake.MODELS}, pairs,
                                        waked=mask)
    shift = validation.best_direction_shift(measured, curves[("gaussian", 0.0)], shifts=np.arange(-8, 9, 2))
    sources = {"measured": rec["power"]}
    sources |= {name: validation.model_records(t, rec["wd"], rec["ws_ref"]) for name, t in tables.items()}
    boot = validation.day_bootstrap(sources, rec["free"], rec["wd"], days, mask, n_boot=n_boot)
    log.info("validation bootstrap: %d replicates", n_boot)
    return {
        "measured": measured, "curves": curves, "summary": summary, "pairs": deficits, "shift": shift,
        "efficiency": pd.DataFrame(efficiency), "waked": mask, "site_factors": meas["c"],
        "bootstrap": boot, "hub_level": hub_level_check(farm, climate, ti, rec, measured, mask, tables, pairs),
        "records": rec, "n_records": int(len(days)), "n_days": int(days.nunique()),
        "period": (str(pd.DatetimeIndex(rec["time"]).min().date()), str(pd.DatetimeIndex(rec["time"]).max().date())),
    }


ROW = (2, 4, 5)   # T3, T5, T6: the only three turbines in a line


def hub_level_check(farm: Farm, climate: pd.DataFrame, ti: float, rec: dict, measured: pd.DataFrame,
                    mask: pd.Series, flat_tables: dict, pairs) -> pd.DataFrame:
    """RMSE and the T3-T5-T6 row minima with hubs at their height above ground (flat) vs at their altitude.

    The models assume flat terrain, so a wake travels at its hub height above the local ground. Ground elevation
    falls by 18 m from T5 to T6; with ``level`` the hubs keep their altitude, the other bound.
    """
    row_pairs = [p for p in pairs if p[0] in ROW and p[1] in ROW]
    variants = {"flat": flat_tables, "level": model_tables(farm, climate, ti, farm.level_hub_heights)}
    out = []
    for variant, tables in variants.items():
        curves = {}
        for name, t in tables.items():
            norm = validation.normalise(validation.model_records(t, rec["wd"], rec["ws_ref"]), rec["free"])
            curves[name] = validation.binned_ratio(norm, rec["wd"])
        mins = validation.pair_deficits(measured, curves, row_pairs)
        names = [f"T{d} behind T{u}" for u, d in zip(mins["upstream"], mins["downstream"], strict=True)]
        for name, c in curves.items():
            out.append({"model": name, "hubs": variant, "rmse_waked": validation.rmse(measured, c, mask)}
                       | dict(zip(names, mins[name], strict=True)))
    meas_row = {"model": "measured", "hubs": "", "rmse_waked": np.nan} | dict(zip(names, mins["measured"], strict=True))
    return pd.DataFrame([meas_row] + out)


def ti_sensitivity(farm: Farm, climate: pd.DataFrame, val: dict, ti_values) -> pd.DataFrame:
    """Annual wake loss, sample wake loss and RMSE of every model for several ambient TI values."""
    rec = val["records"]
    wts, types = farm.turbines()
    rows = []
    for ti in ti_values:
        site = wake.make_site(climate, ti=ti)
        tables = model_tables(farm, climate, ti)
        for name in wake.MODELS:
            aep = wake.aep_by_turbine(wake.make_model(name, site, wts)(farm.x, farm.y, type=types))
            norm = validation.normalise(validation.model_records(tables[name], rec["wd"], rec["ws_ref"]), rec["free"])
            rows.append({"ti": ti, "model": name, "aep_wake_loss_pct": aep.loc["farm", "wake_loss_pct"],
                         "sample_wake_loss_pct": 100 * (1 - validation.farm_efficiency(norm)),
                         "rmse_waked": validation.rmse(val["measured"], validation.binned_ratio(norm, rec["wd"]),
                                                       val["waked"])})
        log.info("TI %.3f done", ti)
    return pd.DataFrame(rows)


def bootstrap_summary(boot: pd.DataFrame) -> pd.DataFrame:
    """Median and 5-95 % range of every bootstrap column, the model-minus-SCADA loss and the RMSE rank."""
    cols = dict(boot.items())
    models = [c.removesuffix("_rmse") for c in boot if c.endswith("_rmse")]
    for m in models:
        cols[f"{m}_minus_measured_loss_pp"] = boot[f"{m}_loss_pct"] - boot["measured_loss_pct"]
    rmse = boot[[f"{m}_rmse" for m in models]].to_numpy()
    best = np.argmin(rmse, axis=1)
    out = pd.DataFrame({k: {"p50": v.median(), "p05": v.quantile(0.05), "p95": v.quantile(0.95)}
                        for k, v in cols.items()}).T
    out["lowest_rmse_share"] = np.nan
    for k, m in enumerate(models):
        out.loc[f"{m}_rmse", "lowest_rmse_share"] = float((best == k).mean())
    out.index.name = "metric"
    return out


# --- shadow flicker -------------------------------------------------------------------------------------------

def shadow_reaches() -> dict[str, float]:
    """Reach limits compared with the LAI reach of the assumed blade depth: fixed multiples of D, other depths."""
    lo, hi = BLADE_DEPTH_RANGE_M
    return {"10 D (UK guidance)": 10 * DIAMETER_M, "15 D": 15 * DIAMETER_M, "20 D": 20 * DIAMETER_M,
            f"LAI 20 %, blade depth {lo:g} m": shadow.lai_reach_m(lo),
            f"LAI 20 %, blade depth {hi:g} m": shadow.lai_reach_m(hi)}


def run_shadow(farm: Farm, scada: pd.DataFrame, sunshine_fraction: np.ndarray, step_m: float = SHADOW_STEP_M,
               blade_depth_m: float = MEAN_BLADE_DEPTH_M) -> dict:
    """Worst-case and expected flicker maps plus the SCADA operating statistics behind the expected case.

    The reach is the LAI 20 % distance of ``blade_depth_m``; the other limits of ``shadow_reaches`` are computed
    from the same sun positions and summarised in ``sensitivity``.
    """
    tb = farm.shadow_turbines()
    grid = shadow.Grid.around(farm.x, farm.y, SHADOW_HALF_WIDTH_M, step_m)
    reach = shadow.lai_reach_m(blade_depth_m)
    others = shadow_reaches()
    wc = shadow.worst_case(grid, tb, farm.lat, SHADOW_YEAR, max_distance_m=reach, compare_m=list(others.values()))
    after = scada.index.get_level_values("timestamp") >= farm.static["cod"].max()
    nacelle = scada.loc[after, "nacelle_pos"].unstack("turbine")
    rpm = scada.loc[after, "rotor_rpm"].unstack("turbine").reindex(nacelle.index)
    share, hist = shadow.operating_statistics(nacelle, rpm, farm.lat, farm.lon)
    orientation = shadow.orientation_factor(hist)
    expected = shadow.expected_hours(wc, sunshine_fraction, share.to_numpy().T, orientation)
    rows = [{"limit": f"LAI 20 %, blade depth {blade_depth_m:g} m (main)", "reach_m": reach}
            | flicker_metrics(grid, farm, wc["hours"], wc["max_minutes_day"], expected)]
    for label, r in others.items():
        cut = shadow.cut_to_reach(wc, r)
        exp_r = shadow.expected_hours(cut, sunshine_fraction, share.to_numpy().T, orientation)
        rows.append({"limit": label, "reach_m": r}
                    | flicker_metrics(grid, farm, cut["hours"], cut["max_minutes_day"], exp_r))
    for key in ("compare", "monthly_minutes_all", "horizontal"):
        wc.pop(key, None)
    log.info("shadow: reach %.0f m, worst case max %.0f h/yr, expected max %.0f h/yr", reach, wc["hours"].max(),
             expected.max())
    return {"grid": grid, "worst": wc, "expected": expected, "operating_share": share, "orientation": orientation,
            "sunshine": sunshine_fraction, "reach_m": reach, "blade_depth_m": blade_depth_m,
            "sensitivity": pd.DataFrame(rows).set_index("limit").sort_values("reach_m")}


def flicker_metrics(grid: shadow.Grid, farm: Farm, hours: np.ndarray, max_day: np.ndarray,
                    expected: np.ndarray) -> dict:
    """Maxima, areas above the LAI reference values and the furthest distance from the nearest turbine."""
    cell_km2 = (grid.xs[1] - grid.xs[0]) * (grid.ys[1] - grid.ys[0]) / 1e6
    gx, gy = np.meshgrid(grid.xs, grid.ys)
    nearest = np.min(np.hypot(gx[..., None] - farm.x, gy[..., None] - farm.y), axis=-1)

    def furthest(sel):
        return float(nearest[sel].max()) if sel.any() else 0.0

    return {
        "worst_case_max_h": float(hours.max()),
        "worst_case_max_min_per_day": float(max_day.max()),
        "expected_max_h": float(expected.max()),
        "area_worst_gt_30h_km2": float((hours > 30).sum() * cell_km2),
        "area_worst_gt_30min_day_km2": float((max_day > 30).sum() * cell_km2),
        "area_expected_gt_8h_km2": float((expected > 8).sum() * cell_km2),
        "area_any_flicker_km2": float((hours > 0).sum() * cell_km2),
        "max_distance_worst_gt_30h_m": furthest(hours > 30),
        "max_distance_worst_gt_30min_day_m": furthest(max_day > 30),
        "max_distance_expected_gt_8h_m": furthest(expected > 8),
        "expected_to_worst_ratio": float(expected.sum() / hours.sum()),
    }


def shadow_summary(res: dict, farm: Farm) -> dict:
    """Headline numbers for the main reach: maxima, areas above reference values, furthest distances."""
    wc = res["worst"]
    return ({"reach_m": res["reach_m"], "blade_depth_m": res["blade_depth_m"]}
            | flicker_metrics(res["grid"], farm, wc["hours"], wc["max_minutes_day"], res["expected"]))
