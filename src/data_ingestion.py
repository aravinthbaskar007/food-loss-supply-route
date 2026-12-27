"""Phase 2 data collection, FAO reference extraction, strict joins, and CSV upload ingestion."""

import csv
import json
from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType

from src.logging_utils import get_logger
from src.schemas import (
    AGMARKNET_SCHEMA,
    FAO_REFERENCE_SCHEMA,
    REQUIRED_TRIP_COLUMNS,
    SENSOR_LOG_SCHEMA,
    TRIP_RAW_SCHEMA,
)
from src.spark_session import create_spark_session, load_project_config
from src.synthetic_generator import ensure_synthetic_datasets
from src.windows_hadoop import get_project_root

logger = get_logger(__name__, log_file="logs/phase2_ingestion.log")

FAO_COMMODITY_PATTERNS = {
    "tomato": ["tomato"],
    "mango": ["mango"],
    "banana": ["banana"],
    "onion": ["onion"],
    "potato": ["potato"],
    "other": ["vegetable", "fruit", "cabbage", "cauliflower", "okra", "apple", "orange", "grape"],
}


def build_fao_reference_ranges(
    spark: SparkSession,
    fao_csv_path: Path,
    out_parquet_path: Path,
    out_csv_path: Path | None = None,
) -> DataFrame:
    """Extract Global and India reference loss ranges from the FAO Food Loss Database.

    FAO observations are reference ranges only and are NEVER copied into individual trips.
    """
    if not fao_csv_path.is_file():
        raise FileNotFoundError(
            f"FAO dataset not found at {fao_csv_path}. Download it from "
            "https://www.fao.org/platform-food-loss-waste/flw-data/en/ into data/raw/."
        )

    pdf = pd.read_csv(fao_csv_path, low_memory=False)
    pdf["commodity_lc"] = pdf["commodity"].astype(str).str.lower()
    pdf["country_lc"] = pdf["country"].astype(str).str.lower()
    pdf["loss_num"] = pd.to_numeric(pdf["loss_percentage"], errors="coerce")
    pdf = pdf.dropna(subset=["loss_num"])

    rows = []
    for comm_group, keywords in FAO_COMMODITY_PATTERNS.items():
        mask = pdf["commodity_lc"].apply(lambda val: any(k in val for k in keywords))
        subset_global = pdf[mask]
        subset_india = subset_global[subset_global["country_lc"].str.contains("india", na=False)]

        for scope_name, sub_df in [("Global", subset_global), ("India", subset_india)]:
            if len(sub_df) == 0:
                rows.append((
                    comm_group, scope_name, 0, None, None, None, None, None,
                    "FAO FLW Database (reference range only; no matching records in scope)",
                ))
            else:
                q = sub_df["loss_num"].quantile([0.0, 0.25, 0.5, 0.75, 1.0])
                rows.append((
                    comm_group,
                    scope_name,
                    int(len(sub_df)),
                    round(float(q.loc[0.0]), 3),
                    round(float(q.loc[0.25]), 3),
                    round(float(q.loc[0.5]), 3),
                    round(float(q.loc[0.75]), 3),
                    round(float(q.loc[1.0]), 3),
                    "FAO FLW Database (reference range only; never measured trip loss)",
                ))

    csv_target = out_csv_path or (out_parquet_path.parent / "_tmp_fao_ref.csv")
    csv_target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=[f.name for f in FAO_REFERENCE_SCHEMA.fields]).to_csv(
        csv_target, index=False
    )
    ref_df = (
        spark.read
        .option("header", "true")
        .schema(FAO_REFERENCE_SCHEMA)
        .csv(str(csv_target))
    )
    out_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    ref_df.write.mode("overwrite").parquet(str(out_parquet_path))
    if out_csv_path is None and csv_target.exists():
        csv_target.unlink()
    logger.info("Saved FAO reference ranges (%d rows) to %s", len(rows), out_parquet_path)
    return ref_df


def validate_uploaded_trips_csv(csv_path: Path) -> tuple[bool, list[str]]:
    """Validate that an uploaded trip CSV contains all required columns and readable rows."""
    if not csv_path.is_file():
        return False, [f"File does not exist: {csv_path}"]

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return False, ["CSV file is empty or missing header row."]
            cleaned_header = [h.strip() for h in header]
            missing = [col for col in REQUIRED_TRIP_COLUMNS if col not in cleaned_header]
            if missing:
                return False, [f"Missing required columns: {', '.join(missing)}"]
            first_data_row = next(reader, None)
            if first_data_row is None:
                return False, ["CSV contains header only and zero data rows."]
    except Exception as exc:
        return False, [f"Unable to parse CSV: {exc}"]

    return True, []


def load_agmarknet_prices(spark: SparkSession, agmarknet_dir: Path) -> DataFrame:
    """Load any Agmarknet/OGD mandi price CSVs from data/raw/agmarknet/."""
    csv_files = [p for p in sorted(agmarknet_dir.glob("*.csv")) if not p.name.startswith("_tmp_")] if agmarknet_dir.is_dir() else []
    if not csv_files:
        logger.info("No Agmarknet CSV files found in %s; returning empty Agmarknet table.", agmarknet_dir)
        return spark.createDataFrame([], schema=AGMARKNET_SCHEMA)

    frames = []
    for path in csv_files:
        pdf = pd.read_csv(path)
        if pdf.empty:
            continue
        col_map = {c.strip().lower(): c for c in pdf.columns}
        comm_col = col_map.get("commodity")
        mkt_col = col_map.get("market")
        date_col = col_map.get("date") or col_map.get("arrival_date")
        price_col = col_map.get("modal_price") or col_map.get("modal_x0020_price")
        unit_col = col_map.get("price_unit")
        src_col = col_map.get("price_source")

        if not (comm_col and mkt_col and date_col and price_col):
            logger.warning("Skipping %s: missing Commodity/Market/Date/Modal_Price columns.", path.name)
            continue

        norm = pd.DataFrame({
            "Commodity": pdf[comm_col].astype(str).str.strip().str.lower(),
            "Market": pdf[mkt_col].astype(str).str.strip(),
            "Date": pd.to_datetime(pdf[date_col], errors="coerce").dt.date,
            "Modal_Price": pd.to_numeric(pdf[price_col], errors="coerce"),
            "Price_Unit": pdf[unit_col].fillna("Rs/Quintal").astype(str) if unit_col else "Rs/Quintal",
            "Price_Source": pdf[src_col].fillna(f"Agmarknet:{path.name}").astype(str) if src_col else f"Agmarknet:{path.name}",
        }).dropna(subset=["Commodity", "Market", "Date", "Modal_Price"])
        frames.append(norm)

    if not frames:
        return spark.createDataFrame([], schema=AGMARKNET_SCHEMA)

    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["Commodity", "Market", "Date"])
    tmp_ag_csv = agmarknet_dir / "_tmp_agmarknet_normalized.csv"
    combined.to_csv(tmp_ag_csv, index=False)
    return (
        spark.read
        .option("header", "true")
        .schema(AGMARKNET_SCHEMA)
        .csv(str(tmp_ag_csv))
    )


def join_agmarknet_strict(trips_df: DataFrame, agmarknet_df: DataFrame) -> DataFrame:
    """Join Agmarknet prices ONLY on exact (Commodity, Market == Destination, Date).

    Never forces a join. Leaves unmatched values empty (null) when no existing
    Modal_Price is present, and converts Rs/Quintal to Price_Per_KG = Modal_Price / 100.
    """
    t = trips_df.withColumn("_comm_key", F.lower(F.trim(F.col("Commodity")))) \
                .withColumn("_mkt_key", F.lower(F.trim(F.col("Destination")))) \
                .withColumn("_date_key", F.col("Date"))

    a = agmarknet_df.select(
        F.lower(F.trim(F.col("Commodity"))).alias("_a_comm"),
        F.lower(F.trim(F.col("Market"))).alias("_a_mkt"),
        F.col("Date").alias("_a_date"),
        F.col("Modal_Price").alias("_ag_modal_price"),
        F.col("Price_Unit").alias("_ag_price_unit"),
        F.col("Price_Source").alias("_ag_price_source"),
    )

    joined = t.join(
        a,
        on=(
            (t["_comm_key"] == a["_a_comm"])
            & (t["_mkt_key"] == a["_a_mkt"])
            & (t["_date_key"] == a["_a_date"])
        ),
        how="left",
    )

    resolved_price = F.coalesce(F.col("_ag_modal_price"), F.col("Modal_Price"))
    price_source = (
        F.when(F.col("_ag_modal_price").isNotNull(), F.col("_ag_price_source"))
        .when(
            F.col("Modal_Price").isNotNull() & (F.col("Record_Type") == "Synthetic"),
            F.lit("Synthetic generator (not official Agmarknet)"),
        )
        .when(F.col("Modal_Price").isNotNull(), F.lit("Trip upload CSV"))
        .otherwise(F.lit(None).cast(StringType()))
    )

    # Convert quintal price to per-kg (modal price per quintal / 100)
    is_kg_unit = F.lower(F.coalesce(F.col("_ag_price_unit"), F.lit("rs/quintal"))).contains("kg")
    price_per_kg = F.when(
        resolved_price.isNull(), F.lit(None).cast(DoubleType())
    ).when(
        is_kg_unit, resolved_price
    ).otherwise(F.round(resolved_price / F.lit(100.0), 4))

    return (
        joined
        .withColumn("Modal_Price", resolved_price)
        .withColumn("Price_Per_KG", price_per_kg)
        .withColumn("Price_Source", price_source)
        .drop("_comm_key", "_mkt_key", "_date_key", "_a_comm", "_a_mkt", "_a_date",
              "_ag_modal_price", "_ag_price_unit", "_ag_price_source")
    )


def load_sensor_logs(spark: SparkSession, sensors_dir: Path, synthetic_sensors_csv: Path) -> DataFrame:
    """Load synthetic and any real uploaded sensor log CSVs into explicit SENSOR_LOG_SCHEMA."""
    candidate_files = []
    if synthetic_sensors_csv.is_file():
        candidate_files.append(synthetic_sensors_csv)
    if sensors_dir.is_dir():
        candidate_files.extend(sorted(sensors_dir.glob("*.csv")))

    dfs = []
    for path in candidate_files:
        raw = spark.read.option("header", "true").csv(str(path))
        if raw.limit(1).count() == 0:
            continue
        cols = set(raw.columns)
        norm = raw.select(
            (F.col("Trip_ID").cast(StringType()) if "Trip_ID" in cols else F.lit(None).cast(StringType())).alias("Trip_ID"),
            (F.col("Facility_ID").cast(StringType()) if "Facility_ID" in cols else F.lit(None).cast(StringType())).alias("Facility_ID"),
            F.to_timestamp(F.col("Timestamp")).alias("Timestamp"),
            F.col("Temperature_C").cast(DoubleType()).alias("Temperature_C"),
            F.col("Relative_Humidity_Percent").cast(DoubleType()).alias("Relative_Humidity_Percent"),
            F.col("Sensor_ID").cast(StringType()).alias("Sensor_ID"),
            (F.col("Record_Type").cast(StringType()) if "Record_Type" in cols else F.lit("Actual")).alias("Record_Type"),
        )
        dfs.append(norm)

    if not dfs:
        return spark.createDataFrame([], schema=SENSOR_LOG_SCHEMA)

    combined = dfs[0]
    for other in dfs[1:]:
        combined = combined.unionByName(other)
    return combined


def join_sensor_logs_strict(trips_df: DataFrame, sensors_df: DataFrame) -> DataFrame:
    """Join sensor logs on Trip_ID first, or on (Facility_ID, Time_Window) when Trip_ID is absent.

    Never forces a join. Trips without matching sensor rows keep Has_Sensor_Log=False
    and null sensor temperature/humidity fields.
    """
    # 1. Aggregate sensor rows that carry Trip_ID
    trip_sensors = sensors_df.filter(F.col("Trip_ID").isNotNull() & (F.trim(F.col("Trip_ID")) != ""))
    agg_by_trip = trip_sensors.groupBy("Trip_ID").agg(
        F.count("*").alias("_t_cnt"),
        F.round(F.avg("Temperature_C"), 2).alias("_t_mean_temp"),
        F.round(F.min("Temperature_C"), 2).alias("_t_min_temp"),
        F.round(F.max("Temperature_C"), 2).alias("_t_max_temp"),
        F.round(F.avg("Relative_Humidity_Percent"), 2).alias("_t_mean_rh"),
        F.first("Record_Type", ignorenulls=True).alias("_t_rec_type"),
    )

    with_trip_match = trips_df.join(agg_by_trip, on="Trip_ID", how="left")

    # 2. Aggregate facility-based sensors (only where Trip_ID is null and Facility_ID is present)
    fac_sensors = sensors_df.filter(
        (F.col("Trip_ID").isNull() | (F.trim(F.col("Trip_ID")) == ""))
        & F.col("Facility_ID").isNotNull()
        & (F.trim(F.col("Facility_ID")) != "")
        & F.col("Timestamp").isNotNull()
    )

    if fac_sensors.limit(1).count() > 0:
        trip_win = with_trip_match.select(
            F.col("Trip_ID").alias("_w_trip_id"),
            F.lower(F.trim(F.col("Source"))).alias("_w_src"),
            F.lower(F.trim(F.col("Destination"))).alias("_w_dst"),
            F.to_timestamp(F.col("Date")).alias("_w_start"),
            F.expr("to_timestamp(Date) + make_interval(0, 0, 0, 0, CAST(CEIL(COALESCE(Duration_Hours, 24.0)) AS INT), 0, 0)").alias("_w_end"),
        )
        fac_norm = fac_sensors.withColumn("_f_id", F.lower(F.trim(F.col("Facility_ID"))))
        fac_matched = trip_win.join(
            fac_norm,
            on=(
                ((trip_win["_w_src"] == fac_norm["_f_id"]) | (trip_win["_w_dst"] == fac_norm["_f_id"]))
                & (fac_norm["Timestamp"] >= trip_win["_w_start"])
                & (fac_norm["Timestamp"] <= trip_win["_w_end"])
            ),
            how="inner",
        ).groupBy("_w_trip_id").agg(
            F.count("*").alias("_f_cnt"),
            F.round(F.avg("Temperature_C"), 2).alias("_f_mean_temp"),
            F.round(F.min("Temperature_C"), 2).alias("_f_min_temp"),
            F.round(F.max("Temperature_C"), 2).alias("_f_max_temp"),
            F.round(F.avg("Relative_Humidity_Percent"), 2).alias("_f_mean_rh"),
            F.first("Record_Type", ignorenulls=True).alias("_f_rec_type"),
        )
        combined = with_trip_match.join(
            fac_matched,
            on=with_trip_match["Trip_ID"] == fac_matched["_w_trip_id"],
            how="left",
        ).drop("_w_trip_id")
    else:
        combined = (
            with_trip_match
            .withColumn("_f_cnt", F.lit(None).cast("long"))
            .withColumn("_f_mean_temp", F.lit(None).cast(DoubleType()))
            .withColumn("_f_min_temp", F.lit(None).cast(DoubleType()))
            .withColumn("_f_max_temp", F.lit(None).cast(DoubleType()))
            .withColumn("_f_mean_rh", F.lit(None).cast(DoubleType()))
            .withColumn("_f_rec_type", F.lit(None).cast(StringType()))
        )

    has_trip = F.col("_t_cnt").isNotNull() & (F.col("_t_cnt") > 0)
    has_fac = F.col("_f_cnt").isNotNull() & (F.col("_f_cnt") > 0)

    return (
        combined
        .withColumn("Has_Sensor_Log", has_trip | has_fac)
        .withColumn("Sensor_Reading_Count", F.coalesce(F.col("_t_cnt"), F.col("_f_cnt"), F.lit(0).cast("long")))
        .withColumn("Sensor_Mean_Temp_C", F.coalesce(F.col("_t_mean_temp"), F.col("_f_mean_temp")))
        .withColumn("Sensor_Min_Temp_C", F.coalesce(F.col("_t_min_temp"), F.col("_f_min_temp")))
        .withColumn("Sensor_Max_Temp_C", F.coalesce(F.col("_t_max_temp"), F.col("_f_max_temp")))
        .withColumn("Sensor_Mean_Humidity_Pct", F.coalesce(F.col("_t_mean_rh"), F.col("_f_mean_rh")))
        .withColumn("Sensor_Record_Type", F.coalesce(F.col("_t_rec_type"), F.col("_f_rec_type")))
        .withColumn(
            "Sensor_Join_Method",
            F.when(has_trip, F.lit("Trip_ID"))
            .when(has_fac, F.lit("Facility_ID+Time_Window"))
            .otherwise(F.lit("None")),
        )
        .drop(
            "_t_cnt", "_t_mean_temp", "_t_min_temp", "_t_max_temp", "_t_mean_rh", "_t_rec_type",
            "_f_cnt", "_f_mean_temp", "_f_min_temp", "_f_max_temp", "_f_mean_rh", "_f_rec_type",
        )
    )


def load_trip_csvs(spark: SparkSession, csv_paths: list[Path]) -> DataFrame:
    """Load one or more trip CSV files using explicit TRIP_RAW_SCHEMA and parse Date."""
    if not csv_paths:
        return spark.createDataFrame([], schema=TRIP_RAW_SCHEMA).withColumn("Date", F.to_date(F.col("Date")))

    df = (
        spark.read
        .option("header", "true")
        .schema(TRIP_RAW_SCHEMA)
        .csv([str(p) for p in csv_paths])
    )
    return df.withColumn("Date", F.to_date(F.trim(F.col("Date")), "yyyy-MM-dd"))


def run_phase2_ingestion(
    include_synthetic_when_real_exists: bool = True,
    extra_upload_csv: Path | None = None,
) -> dict:
    """Execute full Phase 2 ingestion pipeline and persist Parquet outputs."""
    root = get_project_root()
    cfg = load_project_config(root / "config" / "project_config.json")
    paths_cfg = cfg["paths"]
    data_cfg = cfg["data"]

    uploads_dir = root / paths_cfg["uploads_dir"]
    agmarknet_dir = root / paths_cfg["agmarknet_dir"]
    sensors_dir = root / paths_cfg["sensors_dir"]
    processed_dir = root / paths_cfg["processed_data_dir"]
    sample_dir = root / paths_cfg["sample_data_dir"]

    for folder in (uploads_dir, agmarknet_dir, sensors_dir, processed_dir, sample_dir):
        folder.mkdir(parents=True, exist_ok=True)

    synth_trips_csv, synth_sensors_csv = ensure_synthetic_datasets(root)

    upload_csvs = sorted(uploads_dir.glob("*.csv"))
    if extra_upload_csv is not None:
        ok, errs = validate_uploaded_trips_csv(extra_upload_csv)
        if not ok:
            raise ValueError(f"Uploaded CSV failed validation: {'; '.join(errs)}")
        upload_csvs.append(extra_upload_csv)

    valid_uploads = []
    for path in upload_csvs:
        ok, errs = validate_uploaded_trips_csv(path)
        if ok:
            valid_uploads.append(path)
        else:
            logger.warning("Skipping invalid upload %s: %s", path.name, "; ".join(errs))

    trip_sources = list(valid_uploads)
    if not trip_sources or include_synthetic_when_real_exists:
        trip_sources.append(synth_trips_csv)

    spark = create_spark_session("Phase2DataIngestion")
    try:
        # 1. FAO reference ranges
        fao_df = build_fao_reference_ranges(
            spark=spark,
            fao_csv_path=root / data_cfg["fao_csv"],
            out_parquet_path=processed_dir / "fao_reference_ranges.parquet",
            out_csv_path=processed_dir / "fao_reference_ranges.csv",
        )

        # 2. Trips + strict Agmarknet & sensor joins
        raw_trips_df = load_trip_csvs(spark, trip_sources)
        agmarknet_df = load_agmarknet_prices(spark, agmarknet_dir)
        trips_with_prices = join_agmarknet_strict(raw_trips_df, agmarknet_df)

        sensors_df = load_sensor_logs(spark, sensors_dir, synth_sensors_csv)
        sensors_out = processed_dir / "sensor_logs.parquet"
        sensors_df.write.mode("overwrite").parquet(str(sensors_out))

        ingested_df = join_sensor_logs_strict(trips_with_prices, sensors_df)
        ingested_out = processed_dir / "ingested_trips.parquet"
        ingested_df.write.mode("overwrite").parquet(str(ingested_out))

        # 3. Create 50-row sample CSV for quick inspection
        sample_pdf = pd.read_csv(synth_trips_csv, nrows=50)
        sample_pdf.to_csv(sample_dir / "sample_trips_50.csv", index=False)

        total_trips = ingested_df.count()
        total_sensors = sensors_df.count()
        total_fao_groups = fao_df.count()
        rec_counts = {
            row["Record_Type"]: row["count"]
            for row in ingested_df.groupBy("Record_Type").count().collect()
        }

        summary = {
            "total_trips": total_trips,
            "total_sensors": total_sensors,
            "fao_reference_rows": total_fao_groups,
            "record_type_counts": rec_counts,
            "ingested_parquet": str(ingested_out),
            "sensors_parquet": str(sensors_out),
            "fao_parquet": str(processed_dir / "fao_reference_ranges.parquet"),
        }
        logger.info("Phase 2 ingestion summary: %s", summary)
        return summary
    finally:
        spark.stop()


if __name__ == "__main__":
    result = run_phase2_ingestion()
    print("PHASE 2 INGESTION COMPLETE")
    for k, v in result.items():
        print(f"{k}: {v}")
