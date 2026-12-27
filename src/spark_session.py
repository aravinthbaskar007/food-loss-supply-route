"""SparkSession factory for local-mode PySpark execution on Windows."""

import json
import os
from pathlib import Path
from pyspark.sql import SparkSession

from src.logging_utils import get_logger
from src.windows_hadoop import configure_windows_spark_env, get_project_root

logger = get_logger(__name__, log_file="logs/spark_session.log")


def load_project_config(config_path: Path | None = None) -> dict:
    """Load the JSON project configuration file.

    Args:
        config_path: Optional path to project_config.json.

    Returns:
        Parsed configuration dictionary.
    """
    path = config_path or (get_project_root() / "config" / "project_config.json")
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def create_spark_session(app_name: str | None = None) -> SparkSession:
    """Create or retrieve a configured SparkSession in local mode.

    Args:
        app_name: Optional override for Spark application name.

    Returns:
        Active SparkSession instance.
    """
    root = get_project_root()
    config = load_project_config(root / "config" / "project_config.json")
    env_cfg = config["environment"]

    env_info = configure_windows_spark_env(root)
    resolved_name = app_name or env_cfg.get("spark_app_name", "FoodLossRouteProfiler")
    master = os.environ.get("SPARK_MASTER", env_cfg.get("spark_master", "local[*]"))
    driver_memory = os.environ.get("SPARK_DRIVER_MEMORY", env_cfg.get("spark_driver_memory", "2g"))
    shuffle_partitions = str(os.environ.get("SPARK_SHUFFLE_PARTITIONS", env_cfg.get("spark_shuffle_partitions", 8)))

    builder = (
        SparkSession.builder
        .appName(resolved_name)
        .master(master)
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", shuffle_partitions)
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.ui.showConsoleProgress", "false")
    )

    if env_info.get("hadoop_home"):
        hadoop_uri = env_info["hadoop_home"].replace("\\", "/")
        builder = builder.config("spark.driver.extraJavaOptions", f"-Dhadoop.home.dir={hadoop_uri}")

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    logger.info(
        "SparkSession started | version=%s | master=%s | app=%s",
        spark.version,
        spark.sparkContext.master,
        resolved_name,
    )
    return spark
