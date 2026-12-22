"""Exporter selection and radiography output."""

import json
from unittest.mock import MagicMock

import h5py
import pytest
from bluesky_tiled_plugins.clients.bluesky_run import BlueskyRunV3

from hextools.exporters import export_radiography_to_h5
from hextools.exporters import tomography as tomo_exporters
from hextools.exporters.auto_exporter import EXPORTERS
from hextools.exporters.edxd import export_edxd_run_to_h5
from hextools.specs import EDXD_CALIBRATION_V1, EDXD_SCAN_V1, RADIOGRAPH_V1


# Calibration runs logged "no exporter registered" (2026-10-28); they export
# with the same layout as EDXD scans.
@pytest.mark.parametrize("spec", [EDXD_SCAN_V1, EDXD_CALIBRATION_V1])
def test_edxd_runs_use_the_edxd_exporter(spec):
    assert EXPORTERS[(spec.name, spec.version)] is export_edxd_run_to_h5


def test_radiography_runs_use_the_radiography_exporter():
    assert (
        EXPORTERS[(RADIOGRAPH_V1.name, RADIOGRAPH_V1.version)]
        is export_radiography_to_h5
    )


@pytest.mark.parametrize("lookup", [None, "run-uid", 42])
@pytest.mark.parametrize("det_names", [["camera"], ["camera", "camera2"]])
def test_radiography_export_writes_links_baseline_and_metadata(
    tmp_path, monkeypatch, lookup, det_names
):
    run = MagicMock(spec=BlueskyRunV3)
    run.start = {
        "data_session": "pass-123",
        "cycle": "2026-3",
        "scan_id": 42,
        "detectors": det_names,
    }
    run.metadata = {"start": run.start}
    run.__iter__.return_value = iter(())
    run.__contains__.side_effect = lambda name: name == "baseline"
    run.__getitem__.return_value.read.return_value = {"motor": [1.0, 2.0]}

    export_dir = tmp_path / "scan_00042"
    path = MagicMock(return_value=export_dir)
    monkeypatch.setattr(tomo_exporters, "Path", path)
    primary = {name: ("../frames.h5", f"/{name}", 3) for name in det_names}
    primary["angle"] = ("../frames.h5", "/angle", 1)
    with h5py.File(tmp_path / "frames.h5", "w") as source:
        for name in primary:
            source[name] = [1, 2, 3]
    find_datasets = MagicMock(return_value=primary)
    monkeypatch.setattr(tomo_exporters, "find_hdf_datasets", find_datasets)
    catalog = MagicMock()
    catalog.__getitem__.return_value = run
    ensure_available = MagicMock(return_value=catalog)
    monkeypatch.setattr(tomo_exporters, "ensure_available", ensure_available)

    export_radiography_to_h5(run if lookup is None else lookup)

    path.assert_called_once_with(
        "/nsls2/data/hex/proposals/2026-3/pass-123/tomography/radiograph/scan_00042"
    )
    find_datasets.assert_called_once_with(run, "primary", export_dir)
    if lookup is None:
        ensure_available.assert_not_called()
    else:
        ensure_available.assert_called_once()
        catalog.__getitem__.assert_called_once_with(lookup)
    with h5py.File(export_dir / "scan_00042.nxs", "r") as output:
        data = output["entry/data"]
        assert isinstance(data, h5py.Group)
        expected_names = {"data"} if len(det_names) == 1 else set(det_names)
        assert set(data) == expected_names | {"angle"}
        for name, (relpath, dataset, _) in primary.items():
            link_name = "data" if len(det_names) == 1 and name in det_names else name
            link = data.get(link_name, getlink=True)
            assert isinstance(link, h5py.ExternalLink)
            assert (link.filename, link.path) == (relpath, dataset)
            linked = data[link_name]
            assert isinstance(linked, h5py.Dataset)
            assert linked[...].tolist() == [1, 2, 3]
        motor = output["baseline/motor"]
        assert isinstance(motor, h5py.Dataset)
        assert motor[...].tolist() == [1.0, 2.0]
    metadata = json.loads((export_dir / "scan_00042.json").read_text())
    assert metadata == {"run": {"start": run.start}}


def test_radiography_export_refuses_a_detector_without_hdf5_data(tmp_path, monkeypatch):
    # A Perkin Elmer left saving TIFF has no HDF5 dataset to link to.
    run = MagicMock(spec=BlueskyRunV3)
    run.start = {
        "data_session": "pass-123",
        "cycle": "2026-3",
        "scan_id": 42,
        "detectors": ["camera", "perkin_elmer"],
    }
    export_dir = tmp_path / "scan_00042"
    monkeypatch.setattr(tomo_exporters, "Path", MagicMock(return_value=export_dir))
    primary = {"camera": ("../frames.h5", "/camera", 3)}
    monkeypatch.setattr(
        tomo_exporters, "find_hdf_datasets", MagicMock(return_value=primary)
    )

    with pytest.raises(ValueError, match="perkin_elmer"):
        export_radiography_to_h5(run)
    assert not export_dir.exists()


def test_radiography_export_rejects_an_unresolved_run():
    with pytest.raises(ValueError, match="radiography run"):
        export_radiography_to_h5(MagicMock())


def test_radiography_export_requires_scan_metadata():
    run = MagicMock(spec=BlueskyRunV3)
    run.start = {"data_session": "pass-123", "cycle": "2026-3"}
    with pytest.raises(ValueError, match="scan_id"):
        export_radiography_to_h5(run)
