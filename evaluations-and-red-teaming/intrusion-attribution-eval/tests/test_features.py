"""Validate all 18 behavioral features and zero identity/header leakage."""

from data.sample_synthetic_generator import generate_synthetic_dataset
from forensics.features import ALL_FEATURES, STRUCTURAL_FEATURES, TIMING_FEATURES, episodes_to_dataframe


def test_18_features_and_ablation_split() -> None:
    assert len(TIMING_FEATURES) == 4
    assert len(STRUCTURAL_FEATURES) == 14
    assert len(ALL_FEATURES) == 18

    ai_eps, human_eps = generate_synthetic_dataset(seed=7)
    df = episodes_to_dataframe(ai_eps + human_eps)
    for col in ALL_FEATURES:
        assert col in df.columns
        assert df[col].isna().sum() == 0
    # Ensure no raw command strings or IPs appear inside model feature names
    assert all(k not in df[ALL_FEATURES].columns for k in ("cmd", "source_ip", "username"))
