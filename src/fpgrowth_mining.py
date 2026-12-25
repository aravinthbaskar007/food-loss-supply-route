"""Phase 6 FP-Growth Pattern Mining (Spark MLlib) and ALS eligibility check."""

import json
from pathlib import Path

import pandas as pd
from pyspark.ml.fpm import FPGrowth, FPGrowthModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.logging_utils import get_logger
from src.spark_session import create_spark_session, load_project_config
from src.windows_hadoop import get_project_root

logger = get_logger(__name__, log_file="logs/phase6_fpgrowth.log")

SYNTHETIC_PATTERN_NOTE = (
    "Notice: FP-Growth association rules show co-occurrence, not causation. "
    "Patterns mined from synthetic records partly reflect the synthetic data generator rules "
    "and must not be presented as independent real-world discoveries."
)


def discretize_trips_to_items(df: DataFrame) -> DataFrame:
    """Discretize trip conditions into transaction item arrays for FP-Growth."""
    temp_item = (
        F.when(F.col("Degrees_Outside_Range") >= 5.0, F.lit("temp=high"))
        .when(F.col("Degrees_Outside_Range") > 0.0, F.lit("temp=slight_dev"))
        .otherwise(F.lit("temp=optimal"))
    )

    duration_item = (
        F.when(F.col("Duration_Hours") >= 16.0, F.lit("duration=long"))
        .when(F.col("Is_Over_Planned_Duration"), F.lit("duration=delayed"))
        .otherwise(F.lit("duration=on_time"))
    )

    distance_item = (
        F.when(F.col("Distance_KM") >= 400.0, F.lit("distance=long"))
        .when(F.col("Distance_KM") >= 200.0, F.lit("distance=medium"))
        .otherwise(F.lit("distance=short"))
    )

    storage_item = F.concat(F.lit("storage="), F.col("Storage_Type"))
    commodity_item = F.concat(F.lit("commodity="), F.col("Commodity"))
    season_item = F.concat(F.lit("season="), F.col("Season"))

    loss_item = (
        F.when(F.col("Food_Loss_Percentage") >= 20.0, F.lit("loss=high"))
        .when(F.col("Food_Loss_Percentage") >= 10.0, F.lit("loss=medium"))
        .otherwise(F.lit("loss=low"))
    )

    raw_items = F.array(
        temp_item,
        duration_item,
        distance_item,
        storage_item,
        commodity_item,
        season_item,
        loss_item,
    )
    return df.withColumn("items", F.array_distinct(F.array_compact(raw_items)))


def check_als_eligibility(interventions_dir: Path) -> dict:
    """Check whether real operator-action feedback history exists for ALS collaborative filtering.

    ALS is run ONLY if genuine operator-action history exists; otherwise returns why not.
    """
    op_history_file = interventions_dir / "operator_action_history.csv"
    if not op_history_file.is_file():
        return {
            "als_executed": False,
            "reason": (
                "ALS collaborative filtering was NOT executed because no real operator-action "
                "rating/outcome history file exists (expected real operator actions in "
                "data/interventions/operator_action_history.csv). Running ALS on synthetic "
                "trips without real operator feedback would fabricate action preferences."
            ),
        }

    try:
        pdf = pd.read_csv(op_history_file)
        if len(pdf) < 20:
            return {
                "als_executed": False,
                "reason": (
                    f"ALS collaborative filtering was NOT executed because only {len(pdf)} "
                    "operator-action records exist (minimum 20 real operator interactions required)."
                ),
            }
    except Exception as exc:
        return {
            "als_executed": False,
            "reason": f"ALS skipped: unable to read operator action history ({exc}).",
        }

    return {"als_executed": True, "reason": "Real operator-action history meets minimum threshold."}


def run_phase6_fpgrowth(min_support: float = 0.04, min_confidence: float = 0.35) -> dict:
    """Train Spark MLlib FP-Growth, filter consequent='loss=high' and lift>1, and save outputs."""
    root = get_project_root()
    cfg = load_project_config(root / "config" / "project_config.json")
    processed_dir = root / cfg["paths"]["processed_data_dir"]
    interventions_dir = root / cfg["paths"]["interventions_dir"]
    fpg_model_dir = root / cfg["paths"]["models_dir"] / "fpgrowth"
    fpg_model_dir.mkdir(parents=True, exist_ok=True)
    interventions_dir.mkdir(parents=True, exist_ok=True)

    in_parquet = processed_dir / "trips_clustered.parquet"
    if not in_parquet.exists():
        raise FileNotFoundError(f"Missing Phase 5 output: {in_parquet}. Run Phase 5 first.")

    spark = create_spark_session("Phase6FPGrowthMining")
    try:
        df = spark.read.parquet(str(in_parquet))
        tx_df = discretize_trips_to_items(df)

        fpg = FPGrowth(
            itemsCol="items",
            minSupport=float(min_support),
            minConfidence=float(min_confidence),
        )
        model = fpg.fit(tx_df)
        model.write().overwrite().save(str(fpg_model_dir / "fpgrowth_model"))

        # Frequent itemsets
        itemsets_df = (
            model.freqItemsets
            .withColumn("itemset_str", F.concat_ws(" + ", F.col("items")))
            .withColumn("support", F.round(F.col("freq") / F.lit(float(tx_df.count())), 4))
            .orderBy(F.col("freq").desc())
        )
        itemsets_out = processed_dir / "fpgrowth_itemsets.parquet"
        itemsets_df.write.mode("overwrite").parquet(str(itemsets_out))
        itemsets_df.select("itemset_str", "freq", "support").toPandas().to_csv(
            processed_dir / "fpgrowth_itemsets.csv", index=False
        )

        # Association rules filtered strictly to consequent == ['loss=high'] and lift > 1
        total_rules_raw = model.associationRules.count()
        high_loss_rules = (
            model.associationRules
            .filter(
                (F.size(F.col("consequent")) == 1)
                & (F.col("consequent")[0] == "loss=high")
                & (F.col("lift") > 1.0)
            )
            .withColumn("antecedent_str", F.concat_ws(" + ", F.col("antecedent")))
            .withColumn("consequent_str", F.concat_ws(" + ", F.col("consequent")))
            .withColumn("confidence", F.round(F.col("confidence"), 4))
            .withColumn("lift", F.round(F.col("lift"), 4))
            .withColumn("support", F.round(F.col("support"), 4))
            .orderBy(F.col("lift").desc(), F.col("confidence").desc())
        )

        rules_out = processed_dir / "fpgrowth_rules.parquet"
        high_loss_rules.write.mode("overwrite").parquet(str(rules_out))
        rules_pdf = high_loss_rules.select(
            "antecedent_str", "consequent_str", "support", "confidence", "lift"
        ).toPandas()
        rules_pdf["provenance_note"] = SYNTHETIC_PATTERN_NOTE
        rules_pdf.to_csv(processed_dir / "fpgrowth_rules.csv", index=False)

        als_status = check_als_eligibility(interventions_dir)
        with (processed_dir / "als_status.json").open("w", encoding="utf-8") as f:
            json.dump(als_status, f, indent=2)

        top_rules = rules_pdf.head(10).to_dict(orient="records")
        summary = {
            "min_support": float(min_support),
            "min_confidence": float(min_confidence),
            "total_transactions": int(tx_df.count()),
            "total_frequent_itemsets": int(itemsets_df.count()),
            "total_rules_before_filter": int(total_rules_raw),
            "high_loss_rules_count": int(len(rules_pdf)),
            "filter_criteria": "consequent == ['loss=high'] AND lift > 1.0",
            "provenance_warning": SYNTHETIC_PATTERN_NOTE,
            "als_status": als_status,
            "top_rules": top_rules,
            "model_path": str(fpg_model_dir / "fpgrowth_model"),
            "rules_parquet": str(rules_out),
            "rules_csv": str(processed_dir / "fpgrowth_rules.csv"),
        }
        with (processed_dir / "fpgrowth_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        logger.info(
            "Phase 6 FP-Growth complete | rules=%d | als_executed=%s",
            len(rules_pdf),
            als_status["als_executed"],
        )
        return summary
    finally:
        spark.stop()


if __name__ == "__main__":
    out = run_phase6_fpgrowth()
    print("PHASE 6 FP-GROWTH COMPLETE")
    print(f"High-loss rules (lift > 1): {out['high_loss_rules_count']}")
    print("ALS executed:", out["als_status"]["als_executed"])
    print("Note:", out["provenance_warning"])
