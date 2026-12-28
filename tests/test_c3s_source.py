"""Tests of the C3S interim altimeter source."""

import datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import unifiedwvalticolocs.unified_coloc_WV_alti_cmems_or_cci as U
from unifiedwvalticolocs.utils import date_window_for


def _c3s_file(root, subdir, day, hour="000000"):
    """Write a minimal C3S interim file: raw swh_denoised, corrected swh_adjusted_denoised."""
    path = root / subdir / day.strftime("%Y") / day.strftime("%j")
    path.mkdir(parents=True, exist_ok=True)
    time = pd.date_range(day, periods=4, freq="1s")
    ds = xr.Dataset(
        {
            "swh_denoised": ("time", np.full(4, 2.3)),
            "swh_adjusted_denoised": ("time", np.full(4, 2.0)),
            "swh_quality_level": ("time", np.array([3, 3, 3, 1], dtype="int8")),
        },
        coords={
            "time": time,
            "lon": ("time", np.linspace(10.0, 10.03, 4)),
            "lat": ("time", np.linspace(40.0, 40.03, 4)),
        },
    )
    name = f"ESACCI-SEASTATE-L2P-SWH-CryoSat-2-{day.strftime('%Y%m%d')}T{hour}-fv01.nc"
    ds.to_netcdf(path / name)
    return str(path / name)


def test_c3s_files_of_the_three_days_and_both_generations(tmp_path):
    """The CryoSat-2 generation changes on 2026-07-04: both folders are read."""
    days = [datetime.datetime(2026, 7, d) for d in (2, 3, 4, 5)]
    files = [
        _c3s_file(tmp_path, "cryosat-2e" if d.day < 4 else "cryosat-2f", d)
        for d in days
    ]
    out = U.step_1_temp_match(days[1], str(tmp_path), "cryosat-2", "c3s")
    assert out == files[:3]


def test_c3s_uses_the_bias_corrected_hs(tmp_path):
    """swh_denoised is not bias corrected in C3S: the reference is swh_adjusted_denoised."""
    conf = {"c3s_alti_dir": str(tmp_path / "l2p_interim") + "/"}
    files = [_c3s_file(tmp_path, "cryosat-2f", datetime.datetime(2026, 7, 5))]
    ds, tree = U.read_all_alti_files(files, "c3s", conf)
    assert tree.n == ds.sizes["time"] == 3  # quality level 3 only
    assert ds.attrs["altimeter_version_database"] == "c3s_l2p_interim"
    assert U.VAR_NAMES["c3s"]["swh_varname"] == "swh_adjusted_denoised"
    stats = U.add_window_hs_statistics(
        ds.isel(time=0), ds, U.VAR_NAMES["c3s"]["swh_varname"], 25, 30
    )
    assert float(stats["hs_alti_mean"]) == pytest.approx(2.0)


def test_c3s_window_starts_with_the_interim_product():
    """C3S is not proposed before its first day."""
    assert date_window_for("c3s_cfosat", "S1A")[0] == datetime.date(2026, 1, 1)
    alts = U.altimeters_of_day("20240115", "S1A", ["all"])
    assert not [a for a in alts if a.startswith("c3s_")]


@pytest.mark.parametrize("with_c3s", [True, False])
def test_all_skips_c3s_without_its_directory(tmp_path, monkeypatch, with_c3s):
    """An older configuration (no c3s_alti_dir) keeps working with --alt all."""
    seen = []
    monkeypatch.setattr(U, "list_sar_safes", lambda *a: [])
    monkeypatch.setattr(U, "make_sar_getter", lambda *a: None)
    monkeypatch.setattr(U, "prepare_alti", lambda *a: None)
    monkeypatch.setattr(U, "coloc_one_alti", lambda day, alt, *a, **k: seen.append(alt))
    conf = {"delta_t_minutes": 25, "delta_dist_km": 30}
    if with_c3s:
        conf["c3s_alti_dir"] = "/x/"
    _, failed = U.core_coloc_day("20260701", ["all"], "S1D", str(tmp_path), conf)
    assert not failed
    assert "cmems_SARAL" in seen
    assert ("c3s_saral" in seen) is with_c3s
