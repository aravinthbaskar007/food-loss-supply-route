"""Phase 6 tests: FP-Growth discretization, consequent='loss=high' & lift>1 filtering, model reload, and ALS note."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from pyspark.ml.fpm import FPGrowthModel

from src.fpgrowth_mining import run_phase6_fpgrowth
from src.spark_session import create_spark_session
from src.windows_hadoop import get_project_root


def test_phase6_fpgrowth() -> None:
    """Run FP-Growth pipeline and validate rules, metrics, provenance warning, saved model, and ALS status."""
    out = run_phase6_fpgrowth()
    root = get_project_root()
    processed_dir = root / "data" / "processed"

    assert out["high_loss_rules_count"] >= 5, f"Expected >=5 high-loss rules, got {out['high_loss_rules_count']}"
    assert out["als_status"]["als_executed"] is False
    assert "not executed" in out["als_status"]["reason"].lower()
    assert "synthetic" in out["provenance_warning"].lower()

    rules_df = pd.read_csv(processed_dir / "fpgrowth_rules.csv")
    assert (rules_df["consequent_str"] == "loss=high").all(), "All rules must have consequent loss=high!"
    assert (rules_df["lift"] > 1.0).all(), "All rules must have lift > 1.0!"
    assert {"support", "confidence", "lift"}.issubset(rules_df.columns)

    model_path = Path(out["model_path"])
    assert model_path.exists(), f"Saved FPGrowthModel missing at {model_path}"

    spark = create_spark_session("Phase6ModelReloadTest")
    try:
        loaded_fpg = FPGrowthModel.load(str(model_path))
        assert loaded_fpg.associationRules.count() == out["total_rules_before_filter"]
    finally:
        spark.stop()

    print("PHASE 6 TESTS PASSED")
    print("High-loss rules found:", len(rules_df))
    print("Top 5 rules:\n", rules_df[["antecedent_str", "consequent_str", "support", "confidence", "lift"]].head(5).to_string(index=False))
    print("ALS status:", out["als_status"]["reason"])


if __name__ == "__main__":
    test_phase6_fpgrowth()
