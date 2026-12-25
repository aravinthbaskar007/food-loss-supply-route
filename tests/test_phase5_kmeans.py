"""Phase 5 tests: Spark MLlib K-Means pipeline, k=2..10 selection, risk-score exclusion, saved model, and seed stability."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from pyspark.ml import PipelineModel

from src.kmeans_clustering import KMEANS_NUMERIC_FEATURES, run_phase5_kmeans
from src.spark_session import create_spark_session
from src.windows_hadoop import get_project_root


def test_phase5_kmeans() -> None:
    """Run K-Means pipeline and verify k=2..10 metrics, non-circular features, saved model, and cluster profiles."""
    out = run_phase5_kmeans()
    root = get_project_root()
    processed_dir = root / "data" / "processed"

    assert len(out["k_metrics"]) == 9, "Expected k=2..10 (9 rows)"
    assert 2 <= out["chosen_k"] <= 10
    assert out["risk_score_excluded_from_features"] is True
    assert all("risk" not in f.lower() for f in KMEANS_NUMERIC_FEATURES)
    assert len(out["seed_stability"]) == 5

    model_path = Path(out["model_path"])
    assert model_path.exists(), f"Saved K-Means PipelineModel missing at {model_path}"

    profiles = pd.read_csv(processed_dir / "cluster_profiles.csv")
    assert len(profiles) == out["chosen_k"]
    assert profiles["Is_High_Loss_Cluster"].any(), "At least one high-loss cluster must be identified!"

    # Verify saved PipelineModel reloads cleanly and transforms data
    spark = create_spark_session("Phase5ModelReloadTest")
    try:
        loaded_model = PipelineModel.load(str(model_path))
        rc_df = spark.read.parquet(str(processed_dir / "route_commodity_features.parquet"))
        transformed = loaded_model.transform(rc_df)
        assert transformed.count() == 900
        assert "Cluster_ID" in transformed.columns
    finally:
        spark.stop()

    print("PHASE 5 TESTS PASSED")
    print(f"Chosen k: {out['chosen_k']} | Silhouette: {out['chosen_silhouette']} | WSSSE: {out['chosen_wssse']}")
    print("Cluster profiles:\n", profiles[["Cluster_ID", "Cluster_Name", "Route_Commodity_Count", "Cluster_Avg_Loss_Pct", "Is_High_Loss_Cluster"]].to_string(index=False))


if __name__ == "__main__":
    test_phase5_kmeans()
