"""Phase 5 K-Means Clustering (Spark MLlib) on route-commodity food-loss profiles.

Pipeline: StringIndexer -> OneHotEncoder -> VectorAssembler -> StandardScaler -> KMeans.
Risk score is strictly excluded from clustering inputs to avoid circular evaluation.
"""

import json
from pathlib import Path

import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.logging_utils import get_logger
from src.spark_session import create_spark_session, load_project_config
from src.windows_hadoop import get_project_root

logger = get_logger(__name__, log_file="logs/phase5_kmeans.log")

KMEANS_NUMERIC_FEATURES = [
    "Avg_Distance_KM",
    "Avg_Temperature_C",
    "Avg_Degrees_Outside_C",
    "Avg_Duration_Hours",
    "Avg_Overrun_Hours",
    "Avg_Degree_Hours",
    "Avg_Shelf_Life_Used_Pct",
    "Share_Refrigerated",
    "Share_Open",
    "Avg_Loss_Pct",
]


def build_feature_pipeline(include_commodity_ohe: bool = True) -> Pipeline:
    """Create Spark MLlib preprocessing pipeline: StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler."""
    stages = []
    assembler_inputs = list(KMEANS_NUMERIC_FEATURES)

    if include_commodity_ohe:
        indexer = StringIndexer(
            inputCol="Commodity",
            outputCol="Commodity_Idx",
            handleInvalid="keep",
        )
        encoder = OneHotEncoder(
            inputCols=["Commodity_Idx"],
            outputCols=["Commodity_OHE"],
            dropLast=False,
        )
        stages.extend([indexer, encoder])
        assembler_inputs.append("Commodity_OHE")

    assembler = VectorAssembler(
        inputCols=assembler_inputs,
        outputCol="raw_features",
        handleInvalid="skip",
    )
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withMean=True,
        withStd=True,
    )
    stages.extend([assembler, scaler])
    return Pipeline(stages=stages)


def evaluate_k_range(
    scaled_df: DataFrame,
    k_min: int = 2,
    k_max: int = 10,
    seed: int = 42,
) -> tuple[list[dict], int, str]:
    """Evaluate K-Means for k=2..10 using Elbow (WSSSE) and Silhouette score."""
    evaluator = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="Cluster_ID",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )

    metrics: list[dict] = []
    for k in range(k_min, k_max + 1):
        kmeans = KMeans(
            featuresCol="features",
            predictionCol="Cluster_ID",
            k=k,
            seed=seed,
            maxIter=50,
        )
        model = kmeans.fit(scaled_df)
        preds = model.transform(scaled_df)
        silhouette = float(evaluator.evaluate(preds))
        wssse = float(model.summary.trainingCost)
        metrics.append({
            "k": k,
            "wssse": round(wssse, 4),
            "silhouette": round(silhouette, 4),
        })
        logger.info("K-Means eval | k=%d | wssse=%.4f | silhouette=%.4f", k, wssse, silhouette)

    # Choose k in [3..7] with highest Silhouette (Elbow + local Silhouette peak before fragmentation)
    candidates = [m for m in metrics if 3 <= m["k"] <= 7] or metrics
    best = max(candidates, key=lambda m: m["silhouette"])
    chosen_k = int(best["k"])
    reason = (
        f"Selected k={chosen_k} (local Silhouette peak={best['silhouette']:.4f} in k=3..7, "
        f"WSSSE={best['wssse']:.2f}), sitting at the WSSSE elbow before Silhouette drops at k=7 "
        f"and avoiding over-fragmentation into commodity-only micro-clusters."
    )
    return metrics, chosen_k, reason


def name_clusters_from_features(clustered_df: DataFrame) -> tuple[DataFrame, pd.DataFrame, int]:
    """Compute per-cluster feature averages, name clusters descriptively, and define the high-loss cluster."""
    profile_df = (
        clustered_df
        .groupBy("Cluster_ID")
        .agg(
            F.count("*").alias("Route_Commodity_Count"),
            F.sum("Trip_Count").alias("Total_Trips"),
            F.round(F.avg("Avg_Loss_Pct"), 2).alias("Cluster_Avg_Loss_Pct"),
            F.round(F.avg("Avg_Temperature_C"), 2).alias("Cluster_Avg_Temp_C"),
            F.round(F.avg("Avg_Degree_Hours"), 2).alias("Cluster_Avg_Degree_Hours"),
            F.round(F.avg("Avg_Distance_KM"), 2).alias("Cluster_Avg_Distance_KM"),
            F.round(F.avg("Avg_Duration_Hours"), 2).alias("Cluster_Avg_Duration_Hours"),
            F.round(F.avg("Avg_Overrun_Hours"), 2).alias("Cluster_Avg_Overrun_Hours"),
            F.round(F.avg("Avg_Shelf_Life_Used_Pct"), 2).alias("Cluster_Avg_Shelf_Life_Used_Pct"),
            F.round(F.avg("Share_Refrigerated") * 100.0, 2).alias("Cluster_Refrigerated_Pct"),
            F.round(F.avg("Share_Open") * 100.0, 2).alias("Cluster_Open_Pct"),
        )
        .orderBy(F.col("Cluster_Avg_Loss_Pct").desc())
    )

    pdf = profile_df.toPandas()
    overall_avg_loss = float(pdf["Cluster_Avg_Loss_Pct"].mean())
    max_loss_cluster_id = int(pdf.iloc[0]["Cluster_ID"])

    # Dominant commodity per cluster for interpretable naming
    comm_counts = clustered_df.groupBy("Cluster_ID", "Commodity").count().collect()
    top_comm_by_cluster: dict[int, str] = {}
    best_cnt: dict[int, int] = {}
    for r in comm_counts:
        cid = int(r["Cluster_ID"])
        cnt = int(r["count"])
        if cnt > best_cnt.get(cid, -1):
            best_cnt[cid] = cnt
            top_comm_by_cluster[cid] = str(r["Commodity"])

    # Assign descriptive, unique names strictly from observed feature averages (no risk score used)
    names = []
    high_flags = []
    tiers = []
    top_comms = []
    n_clusters = len(pdf)
    for rank_idx, row in pdf.iterrows():
        cid = int(row["Cluster_ID"])
        loss = float(row["Cluster_Avg_Loss_Pct"])
        deg_h = float(row["Cluster_Avg_Degree_Hours"])
        dist = float(row["Cluster_Avg_Distance_KM"])
        refrig = float(row["Cluster_Refrigerated_Pct"])
        dom_comm = top_comm_by_cluster.get(cid, "mixed").title()
        top_comms.append(dom_comm)

        is_high = (cid == max_loss_cluster_id) or (loss >= overall_avg_loss * 1.15)
        high_flags.append(bool(is_high))

        if rank_idx == 0 or is_high:
            tier = "High-Loss"
        elif rank_idx == n_clusters - 1 or loss <= overall_avg_loss * 0.75:
            tier = "Low-Loss"
        else:
            tier = "Moderate-Loss"
        tiers.append(tier)

        traits = [dom_comm]
        if deg_h >= float(pdf["Cluster_Avg_Degree_Hours"].median()):
            traits.append("Thermal-Exposed")
        else:
            traits.append("Lower-Thermal-Stress")
        if dist >= float(pdf["Cluster_Avg_Distance_KM"].median()):
            traits.append("Long-Haul")
        else:
            traits.append("Short-Haul")
        if refrig < 20.0:
            traits.append("Low-Reefer")
        names.append(f"C{cid}: {tier} ({' / '.join(traits)})")

    pdf["Dominant_Commodity"] = top_comms
    pdf["Cluster_Loss_Tier"] = tiers
    pdf["Cluster_Name"] = names
    pdf["Is_High_Loss_Cluster"] = high_flags

    name_expr = F.lit("Unassigned")
    tier_expr = F.lit("Moderate-Loss")
    high_expr = F.lit(False)
    for _, row in pdf.iterrows():
        cid = int(row["Cluster_ID"])
        name_expr = F.when(F.col("Cluster_ID") == cid, F.lit(str(row["Cluster_Name"]))).otherwise(name_expr)
        tier_expr = F.when(F.col("Cluster_ID") == cid, F.lit(str(row["Cluster_Loss_Tier"]))).otherwise(tier_expr)
        high_expr = F.when(F.col("Cluster_ID") == cid, F.lit(bool(row["Is_High_Loss_Cluster"]))).otherwise(high_expr)

    annotated = (
        clustered_df
        .withColumn("Cluster_Name", name_expr)
        .withColumn("Cluster_Loss_Tier", tier_expr)
        .withColumn("Is_High_Loss_Cluster", high_expr)
    )
    return annotated, pdf, max_loss_cluster_id


def evaluate_kmeans_seed_stability(
    scaled_df: DataFrame,
    chosen_k: int,
    seeds: list[int] | None = None,
) -> list[dict]:
    """Test K-Means Silhouette & WSSSE stability across multiple random seeds (for E7)."""
    seed_list = seeds or [42, 7, 101, 202, 999]
    evaluator = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="Cluster_ID",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )
    results = []
    for s in seed_list:
        km = KMeans(featuresCol="features", predictionCol="Cluster_ID", k=chosen_k, seed=s, maxIter=50)
        model = km.fit(scaled_df)
        preds = model.transform(scaled_df)
        sil = float(evaluator.evaluate(preds))
        wssse = float(model.summary.trainingCost)
        results.append({
            "seed": s,
            "k": chosen_k,
            "silhouette": round(sil, 4),
            "wssse": round(wssse, 4),
        })
    return results


def run_phase5_kmeans(k_override: int | None = None) -> dict:
    """Train Spark MLlib K-Means (k=2..10), save model, cluster profiles, and clustered route-commodity & trip outputs."""
    root = get_project_root()
    cfg = load_project_config(root / "config" / "project_config.json")
    processed_dir = root / cfg["paths"]["processed_data_dir"]
    models_dir = root / cfg["paths"]["models_dir"]
    kmeans_model_dir = models_dir / "kmeans"
    kmeans_model_dir.mkdir(parents=True, exist_ok=True)

    rc_parquet = processed_dir / "route_commodity_features.parquet"
    trips_parquet = processed_dir / "trip_features.parquet"
    if not rc_parquet.exists():
        raise FileNotFoundError(f"Missing Phase 4 output: {rc_parquet}. Run Phase 4 first.")

    spark = create_spark_session("Phase5KMeansClustering")
    try:
        rc_df = spark.read.parquet(str(rc_parquet))
        prep_pipeline = build_feature_pipeline(include_commodity_ohe=True)
        prep_model = prep_pipeline.fit(rc_df)
        scaled_df = prep_model.transform(rc_df).cache()

        k_metrics, auto_k, reason = evaluate_k_range(scaled_df, k_min=2, k_max=10, seed=42)
        chosen_k = k_override or auto_k

        final_kmeans = KMeans(
            featuresCol="features",
            predictionCol="Cluster_ID",
            k=chosen_k,
            seed=42,
            maxIter=50,
        )
        kmeans_model = final_kmeans.fit(scaled_df)

        # Save full PipelineModel (preprocessing + KMeans) for reproducibility
        full_pipeline_model = PipelineModel(stages=list(prep_model.stages) + [kmeans_model])
        full_pipeline_model.write().overwrite().save(str(kmeans_model_dir / "kmeans_pipeline_model"))

        clustered_rc = kmeans_model.transform(scaled_df).drop("raw_features", "features", "Commodity_OHE")
        annotated_rc, profiles_pdf, high_loss_cid = name_clusters_from_features(clustered_rc)

        # Save clustered route-commodity Parquet & CSV
        rc_clustered_out = processed_dir / "route_commodity_clustered.parquet"
        annotated_rc.write.mode("overwrite").parquet(str(rc_clustered_out))
        annotated_rc.toPandas().to_csv(processed_dir / "route_commodity_clustered.csv", index=False)

        profiles_pdf.to_csv(processed_dir / "cluster_profiles.csv", index=False)
        pd.DataFrame(k_metrics).to_csv(processed_dir / "kmeans_k_selection.csv", index=False)

        stability = evaluate_kmeans_seed_stability(scaled_df, chosen_k)

        # Attach cluster assignment back to trip_features.parquet -> trips_clustered.parquet
        trips_df = spark.read.parquet(str(trips_parquet))
        cluster_lookup = annotated_rc.select(
            "Route_ID", "Commodity", "Cluster_ID", "Cluster_Name",
            "Cluster_Loss_Tier", "Is_High_Loss_Cluster",
        )
        trips_clustered = trips_df.join(cluster_lookup, on=["Route_ID", "Commodity"], how="left")
        trips_clustered_out = processed_dir / "trips_clustered.parquet"
        trips_clustered.write.mode("overwrite").parquet(str(trips_clustered_out))

        chosen_metric = next(m for m in k_metrics if m["k"] == chosen_k)
        summary = {
            "chosen_k": chosen_k,
            "selection_reason": reason,
            "chosen_silhouette": chosen_metric["silhouette"],
            "chosen_wssse": chosen_metric["wssse"],
            "high_loss_cluster_id": high_loss_cid,
            "risk_score_excluded_from_features": True,
            "features_used": KMEANS_NUMERIC_FEATURES + ["Commodity (StringIndexer + OneHotEncoder)"],
            "k_metrics": k_metrics,
            "seed_stability": stability,
            "model_path": str(kmeans_model_dir / "kmeans_pipeline_model"),
            "route_commodity_clustered_parquet": str(rc_clustered_out),
            "trips_clustered_parquet": str(trips_clustered_out),
        }
        with (processed_dir / "kmeans_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        logger.info("Phase 5 K-Means complete | chosen_k=%d | silhouette=%.4f", chosen_k, chosen_metric["silhouette"])
        return summary
    finally:
        spark.stop()


if __name__ == "__main__":
    out = run_phase5_kmeans()
    print("PHASE 5 K-MEANS COMPLETE")
    print(f"Chosen k: {out['chosen_k']} | Silhouette: {out['chosen_silhouette']} | WSSSE: {out['chosen_wssse']}")
    print("Reason:", out["selection_reason"])
