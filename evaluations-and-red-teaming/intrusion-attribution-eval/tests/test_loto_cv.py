"""End-to-end verification of LOTO-CV, SHAP, and timing-confounder evasion evaluation."""

from pathlib import Path
from data.sample_synthetic_generator import generate_synthetic_dataset
from forensics.evasion_eval import evaluate_evasion_stress_test
from forensics.features import ALL_FEATURES, STRUCTURAL_FEATURES, episodes_to_dataframe
from forensics.train_classifier import compute_shap_importance, evaluate_cv_regime


def test_loto_cv_and_evasion_pipeline(tmp_path: Path) -> None:
    ai_eps, human_eps = generate_synthetic_dataset(seed=123)
    df_all = episodes_to_dataframe(ai_eps + human_eps)
    df_clean = df_all[df_all["operator_type"].isin(["ai_standard", "human"])].reset_index(drop=True)

    xgb_loto = evaluate_cv_regime(df_clean, ALL_FEATURES, "xgboost", "loto")
    assert xgb_loto["auroc"] > 0.70
    assert len(xgb_loto["folds"]) == 4

    xgb_no_time = evaluate_cv_regime(df_clean, STRUCTURAL_FEATURES, "xgboost", "loto")
    assert xgb_no_time["auroc"] > 0.70

    evasion_res = evaluate_evasion_stress_test(df_all, STRUCTURAL_FEATURES, "logreg")
    assert evasion_res["evasion_auroc"] is not None

    shap_df = compute_shap_importance(df_clean, ALL_FEATURES, tmp_path / "shap.png")
    assert len(shap_df) == 18
    assert (tmp_path / "shap.png").exists()
