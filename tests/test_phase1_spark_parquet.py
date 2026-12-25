"""Phase 1 verification script: verifies Python, Java, winutils, Spark local mode, and Parquet I/O."""

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

from src.logging_utils import get_logger
from src.spark_session import create_spark_session
from src.windows_hadoop import get_project_root

logger = get_logger("phase1_verify", log_file="logs/phase1_verify.log")


def run_phase1_parquet_verification() -> bool:
    """Create a Spark DataFrame with an explicit schema, write to Parquet, read it back, and validate."""
    root = get_project_root()
    output_dir = root / "data" / "processed" / "phase1_verify.parquet"

    if output_dir.exists():
        shutil.rmtree(output_dir)

    spark = None
    try:
        spark = create_spark_session("Phase1ParquetVerification")

        schema = StructType([
            StructField("Trip_ID", StringType(), nullable=False),
            StructField("Route_ID", StringType(), nullable=False),
            StructField("Commodity", StringType(), nullable=False),
            StructField("Distance_KM", DoubleType(), nullable=False),
            StructField("Temperature", DoubleType(), nullable=False),
            StructField("Record_Type", StringType(), nullable=False),
            StructField("Row_Check", IntegerType(), nullable=False),
        ])

        sample_rows = [
            ("TEST_001", "R001", "tomato", 250.0, 22.5, "Synthetic", 1),
            ("TEST_002", "R002", "mango", 400.0, 13.0, "Synthetic", 2),
            ("TEST_003", "R003", "potato", 150.0, 8.5, "Synthetic", 3),
        ]

        df = spark.createDataFrame(sample_rows, schema=schema)
        df.write.mode("overwrite").parquet(str(output_dir))
        logger.info("Successfully wrote Parquet file to %s", output_dir)

        df_read = spark.read.parquet(str(output_dir))
        row_count = df_read.count()
        assert row_count == 3, f"Expected 3 rows, got {row_count}"

        expected_types = [(f.name, f.dataType) for f in schema.fields]
        actual_types = [(f.name, f.dataType) for f in df_read.schema.fields]
        assert actual_types == expected_types, (
            f"Schema mismatch after reading Parquet! Expected {expected_types}, got {actual_types}"
        )

        collected = {row["Trip_ID"]: row["Commodity"] for row in df_read.collect()}
        assert collected == {
            "TEST_001": "tomato",
            "TEST_002": "mango",
            "TEST_003": "potato",
        }, f"Unexpected data read back: {collected}"

        parquet_parts = list(output_dir.glob("*.parquet"))
        assert len(parquet_parts) >= 1, "No .parquet part files found on disk!"

        logger.info(
            "Phase 1 Parquet verification PASSED | rows=%d | parquet_files=%d | spark=%s",
            row_count,
            len(parquet_parts),
            spark.version,
        )
        print("PHASE 1 VERIFICATION PASSED")
        print(f"Spark Version : {spark.version}")
        print(f"Parquet Path  : {output_dir}")
        print(f"Rows Verified : {row_count}")
        print(f"Part Files    : {len(parquet_parts)}")
        return True
    finally:
        if spark is not None:
            spark.stop()
            logger.info("SparkSession stopped cleanly.")


if __name__ == "__main__":
    run_phase1_parquet_verification()
