import numpy as np
import pandas as pd
import pytest

from wind_wake_shadow import pipeline


def test_bootstrap_summary():
    rng = np.random.default_rng(0)
    boot = pd.DataFrame({"measured_loss_pct": rng.normal(9, 0.5, 100), "a_loss_pct": rng.normal(10, 0.5, 100),
                         "b_loss_pct": rng.normal(12, 0.5, 100), "a_rmse": rng.normal(0.10, 0.01, 100),
                         "b_rmse": rng.normal(0.13, 0.01, 100)})
    out = pipeline.bootstrap_summary(boot)
    assert out["lowest_rmse_share"].dropna().sum() == pytest.approx(1.0)
    assert out.loc["a_rmse", "lowest_rmse_share"] > 0.9
    assert out.loc["a_minus_measured_loss_pp", "p50"] == pytest.approx(1.0, abs=0.3)
    assert (out["p05"] <= out["p50"]).all() and (out["p50"] <= out["p95"]).all()


def test_shadow_reaches_bracket_the_main_one():
    reaches = pipeline.shadow_reaches()
    assert reaches["10 D (UK guidance)"] == pytest.approx(920.0)
    lai = [r for k, r in reaches.items() if k.startswith("LAI")]
    from wind_wake_shadow.shadow import lai_reach_m
    assert min(lai) < lai_reach_m(pipeline.MEAN_BLADE_DEPTH_M) < max(lai)
    # the grid has to hold the largest reach around the outermost turbines (farm half-extent ~460 m)
    assert pipeline.SHADOW_HALF_WIDTH_M >= max(reaches.values()) + 455


def test_level_hub_heights():
    static = pd.DataFrame({"hub_height_m": [78.5, 68.5], "elevation_m": [140.0, 160.0]})
    farm = pipeline.Farm(static, np.zeros(2), np.zeros(2), 52.0, -1.0)
    assert farm.level_hub_heights == pytest.approx([68.5, 78.5])   # 218.5 and 228.5 m above sea level
