"""Cheap executable checks for the LOCO dataset assembly contract."""

from povmap.loco import build_dataset


def test_build_dataset_without_cps_keeps_nightlights_random_slope():
    """Committed processed inputs assemble without loading CPS microdata."""
    dataset = build_dataset(with_cps=False)

    assert dataset.cps is None
    assert dataset.ntl_col == "ntl_mean"
    assert "ntl_mean" in dataset.feature_cols
    assert dataset.feature_cols
    assert len(dataset.df) > 0
    assert set(dataset.feature_cols).issubset(dataset.df.columns)
