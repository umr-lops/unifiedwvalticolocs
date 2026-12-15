"""Tests of read_all_alti_files on CCI files with heterogeneous coordinates."""

import numpy as np
import pandas as pd
import xarray as xr

from unifiedwvalticolocs.unified_coloc_WV_alti_cmems_or_cci import (
    drop_extra_coords,
    read_all_alti_files,
)


def _cci_file(path, t0, with_z):
    """Write a minimal CCI sea state L2P file, optionally with a ``z`` coordinate."""
    time = pd.date_range(t0, periods=5, freq="1s")
    coords = {
        "time": time,
        "lon": ("time", np.linspace(10.0, 10.4, 5)),
        "lat": ("time", np.linspace(40.0, 40.4, 5)),
    }
    if with_z:
        coords["z"] = ("time", np.full(5, 9.8, dtype="float32"))
    ds = xr.Dataset(
        {
            "swh_adjusted": ("time", np.full(5, 2.0, dtype="float32")),
            "swh_quality_level": ("time", np.full(5, 3, dtype="int8")),
        },
        coords=coords,
    )
    ds.to_netcdf(path)
    return str(path)


def test_read_all_alti_files_mixed_z_coordinate(tmp_path):
    """Files with and without ``z`` (CCI v5 SWOT) are concatenated."""
    files = [
        _cci_file(tmp_path / "a.nc", "2023-03-11T00:00:00", with_z=True),
        _cci_file(tmp_path / "b.nc", "2023-03-11T01:00:00", with_z=False),
    ]
    conf = {"cci_alti_dir": "/data/cci/v5/"}
    ds, tree = read_all_alti_files(files, "cci", conf)
    assert ds.sizes["time"] == 10
    assert "z" not in ds.variables
    assert tree.n == 10
    assert ds.attrs["altimeter_version_database"] == "v5"


def test_drop_extra_coords_keeps_requested():
    """Only the coordinates listed in ``keep`` survive; data variables stay."""
    ds = xr.Dataset(
        {"swh": ("time", [1.0])},
        coords={"time": [0], "lon": ("time", [1.0]), "z": ("time", [2.0])},
    )
    out = drop_extra_coords(ds, ("time", "lon"))
    assert sorted(out.coords) == ["lon", "time"]
    assert "swh" in out


def _cmems_file(path, t0, n):
    """Write a minimal CMEMS L3 altimeter file with ``n`` measurements (0 = empty)."""
    time = pd.date_range(t0, periods=n, freq="1s")
    ds = xr.Dataset(
        {"VAVH": ("time", np.full(n, 2.0, dtype="float32"))},
        coords={
            "time": time,
            "longitude": ("time", np.linspace(10.0, 10.4, n)),
            "latitude": ("time", np.linspace(40.0, 40.4, n)),
        },
        attrs={"software_version": "test"},
    )
    ds.to_netcdf(path)
    return str(path)


def test_read_all_alti_files_skips_empty_cmems_file(tmp_path):
    """A CMEMS NRT file with no measurement no longer makes the day fail."""
    files = [
        _cmems_file(tmp_path / "a.nc", "2026-12-10T00:00:00", 5),
        _cmems_file(tmp_path / "empty.nc", "2026-12-10T01:00:00", 0),
        _cmems_file(tmp_path / "b.nc", "2026-12-10T02:00:00", 5),
    ]
    ds, tree = read_all_alti_files(files, "cmems", {})
    assert ds.sizes["time"] == 10
    assert tree.n == 10
    assert "empty.nc" not in set(ds["fname"].values)


def test_read_all_alti_files_only_empty_files(tmp_path):
    """Only empty files: no dataset, no tree, no exception."""
    files = [
        _cmems_file(tmp_path / "e1.nc", "2026-12-10T00:00:00", 0),
        _cmems_file(tmp_path / "e2.nc", "2026-12-10T01:00:00", 0),
    ]
    assert read_all_alti_files(files, "cmems", {}) == (None, None)
