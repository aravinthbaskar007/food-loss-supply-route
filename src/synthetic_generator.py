"""Reproducible synthetic trip and sensor data generator (fixed seed = 42).

Used only when real trip observations are unavailable. All generated records
are explicitly labelled Record_Type = 'Synthetic' and
Loss_Source = 'Synthetic generator; not measured trip loss'.
In synthetic records, Arrival_Quantity represents the trip load (kg).
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.logging_utils import get_logger
from src.schemas import REQUIRED_TRIP_COLUMNS, derive_season_from_month
from src.windows_hadoop import get_project_root

logger = get_logger(__name__, log_file="logs/phase2_ingestion.log")

CORRIDORS = [
    ("Hosur", "Chennai", 310.0),
    ("Dindigul", "Madurai", 66.0),
    ("Madurai", "Chennai", 460.0),
    ("Mysuru", "Bengaluru", 145.0),
    ("Mysuru", "Coimbatore", 205.0),
    ("Erode", "Chennai", 395.0),
    ("Salem", "Bengaluru", 200.0),
    ("Trichy", "Chennai", 330.0),
    ("Coimbatore", "Kochi", 190.0),
    ("Thanjavur", "Chennai", 345.0),
    ("Vellore", "Chennai", 140.0),
    ("Tirunelveli", "Madurai", 160.0),
    ("Cuddalore", "Chennai", 185.0),
    ("Bengaluru", "Chennai", 345.0),
    ("Kochi", "Coimbatore", 190.0),
]

COMMODITIES = ["tomato", "mango", "banana", "onion", "potato", "other"]
COMMODITY_WEIGHTS = [0.22, 0.14, 0.16, 0.17, 0.17, 0.14]

STORAGE_TYPES = ["refrigerated", "insulated", "ventilated", "open"]
STORAGE_WEIGHTS = [0.20, 0.25, 0.30, 0.25]

# Placeholder generation anchors (not validated clinical/lab limits)
COMMODITY_RULES = {
    "tomato": {"tmin": 12.5, "tmax": 15.0, "base_loss": 5.5, "temp_sens": 1.15, "price_qtl": 1800.0},
    "mango": {"tmin": 10.0, "tmax": 13.0, "base_loss": 5.0, "temp_sens": 1.05, "price_qtl": 4500.0},
    "banana": {"tmin": 13.0, "tmax": 15.0, "base_loss": 4.8, "temp_sens": 1.00, "price_qtl": 1900.0},
    "onion": {"tmin": 0.0, "tmax": 2.0, "base_loss": 2.2, "temp_sens": 0.45, "price_qtl": 2100.0},
    "potato": {"tmin": 7.0, "tmax": 10.0, "base_loss": 2.0, "temp_sens": 0.42, "price_qtl": 1600.0},
    "other": {"tmin": 8.0, "tmax": 14.0, "base_loss": 4.0, "temp_sens": 0.80, "price_qtl": 2500.0},
}

STORAGE_TEMP_OFFSET = {
    "refrigerated": 0.5,
    "insulated": 7.0,
    "ventilated": 12.5,
    "open": 15.5,
}

STORAGE_LOSS_MULT = {
    "refrigerated": 0.45,
    "insulated": 0.85,
    "ventilated": 1.15,
    "open": 1.45,
}

SEASON_TEMP_MOD = {
    "Winter": -3.0,
    "Summer": 5.5,
    "Monsoon": 1.5,
    "Post-monsoon": 0.0,
}


def generate_synthetic_datasets(
    n_trips: int = 10000,
    n_routes: int = 150,
    seed: int = 42,
    start_date: str = "2024-01-01",
    end_date: str = "2025-12-31",
    trips_out_csv: Path | None = None,
    sensors_out_csv: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic trip records and 3-per-trip sensor logs with documented rules.

    Args:
        n_trips: Number of trip rows to generate (~10,000).
        n_routes: Number of distinct Route_IDs (150).
        seed: Fixed random seed for reproducibility (42).
        start_date: Inclusive ISO start date.
        end_date: Inclusive ISO end date.
        trips_out_csv: Optional path to save trip CSV.
        sensors_out_csv: Optional path to save sensor CSV.

    Returns:
        Tuple of (trips_df, sensors_df).
    """
    rng = np.random.default_rng(seed)

    routes = []
    for idx in range(1, n_routes + 1):
        src, dst, base_dist = CORRIDORS[(idx - 1) % len(CORRIDORS)]
        dist = round(float(base_dist * rng.uniform(0.82, 1.25)), 2)
        routes.append((f"R{idx:03d}", src, dst, dist))

    dt_start = datetime.strptime(start_date, "%Y-%m-%d")
    dt_end = datetime.strptime(end_date, "%Y-%m-%d")
    total_days = (dt_end - dt_start).days + 1

    trip_rows = []
    sensor_rows = []

    for i in range(1, n_trips + 1):
        trip_id = f"TRIP{i:05d}"
        route_id, src, dst, dist_km = routes[int(rng.integers(0, n_routes))]
        commodity = str(rng.choice(COMMODITIES, p=COMMODITY_WEIGHTS))
        storage = str(rng.choice(STORAGE_TYPES, p=STORAGE_WEIGHTS))

        day_offset = int(rng.integers(0, total_days))
        trip_date = dt_start + timedelta(days=day_offset)
        season = derive_season_from_month(trip_date.month)

        rule = COMMODITY_RULES[commodity]
        target_mid = (rule["tmin"] + rule["tmax"]) / 2.0

        if storage == "refrigerated":
            temp_c = target_mid + rng.normal(0.5, 1.8)
        else:
            ambient_base = 24.0 + SEASON_TEMP_MOD[season] + rng.normal(0.0, 3.0)
            offset_factor = STORAGE_TEMP_OFFSET[storage] / 15.5
            temp_c = target_mid + (ambient_base - target_mid) * offset_factor + rng.normal(0.0, 1.8)
        temp_c = round(float(np.clip(temp_c, -4.0, 42.0)), 2)

        planned_hours = round(float(max(1.5, dist_km / rng.uniform(32.0, 45.0))), 2)
        delay_factor = rng.uniform(0.88, 1.55)
        duration_hours = round(float(max(1.5, planned_hours * delay_factor)), 2)

        # Arrival_Quantity represents trip load (kg) in synthetic records
        arrival_qty = round(float(rng.uniform(500.0, 15000.0)), 1)
        seasonal_price_mult = 1.15 if season == "Monsoon" else (1.08 if season == "Summer" else 0.95)
        modal_price = round(float(rule["price_qtl"] * seasonal_price_mult * rng.uniform(0.75, 1.35)), 2)

        deg_outside = max(0.0, temp_c - rule["tmax"], rule["tmin"] - temp_c)
        overrun_hours = max(0.0, duration_hours - planned_hours)

        raw_loss = (
            rule["base_loss"] * STORAGE_LOSS_MULT[storage]
            + deg_outside * 0.65 * rule["temp_sens"]
            + overrun_hours * 0.85
            + (dist_km / 1000.0) * 4.5
            + rng.normal(0.0, 2.2)
        )
        loss_pct = round(float(np.clip(raw_loss, 0.2, 60.0)), 2)

        trip_rows.append({
            "Trip_ID": trip_id,
            "Route_ID": route_id,
            "Source": src,
            "Destination": dst,
            "Commodity": commodity,
            "Distance_KM": dist_km,
            "Temperature": temp_c,
            "Duration_Hours": duration_hours,
            "Planned_Duration_Hours": planned_hours,
            "Storage_Type": storage,
            "Arrival_Quantity": arrival_qty,
            "Quantity_Unit": "kg",
            "Modal_Price": modal_price,
            "Food_Loss_Percentage": loss_pct,
            "Date": trip_date.strftime("%Y-%m-%d"),
            "Season": season,
            "Record_Type": "Synthetic",
            "Loss_Source": "Synthetic generator; not measured trip loss",
        })

        sensor_id = f"S{int(rng.integers(1, 51)):03d}"
        for step_idx in range(3):
            ts = trip_date + timedelta(hours=float(duration_hours) * (step_idx / 2.0))
            s_temp = round(float(temp_c + rng.normal(0.0, 0.6)), 2)
            s_rh = round(float(np.clip(70.0 + (8.0 if season == "Monsoon" else -5.0) + rng.normal(0.0, 6.0), 35.0, 98.0)), 2)
            sensor_rows.append({
                "Trip_ID": trip_id,
                "Timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "Temperature_C": s_temp,
                "Relative_Humidity_Percent": s_rh,
                "Sensor_ID": sensor_id,
                "Record_Type": "Synthetic",
            })

    trips_df = pd.DataFrame(trip_rows, columns=REQUIRED_TRIP_COLUMNS)
    sensors_df = pd.DataFrame(sensor_rows)

    if trips_out_csv is not None:
        trips_out_csv.parent.mkdir(parents=True, exist_ok=True)
        trips_df.to_csv(trips_out_csv, index=False)
        logger.info("Saved generated synthetic trips (%d rows) to %s", len(trips_df), trips_out_csv)

    if sensors_out_csv is not None:
        sensors_out_csv.parent.mkdir(parents=True, exist_ok=True)
        sensors_df.to_csv(sensors_out_csv, index=False)
        logger.info("Saved generated synthetic sensor logs (%d rows) to %s", len(sensors_df), sensors_out_csv)

    return trips_df, sensors_df


def ensure_synthetic_datasets(project_root: Path | None = None) -> tuple[Path, Path]:
    """Ensure synthetic trip and sensor CSVs exist in data/raw/, generating with seed 42 if missing."""
    root = project_root or get_project_root()
    with (root / "config" / "project_config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)["data"]

    trips_path = root / cfg["synthetic_trips_csv"]
    sensors_path = root / cfg["synthetic_sensors_csv"]

    if trips_path.is_file() and sensors_path.is_file():
        logger.info("Using existing synthetic datasets: %s and %s", trips_path.name, sensors_path.name)
        return trips_path, sensors_path

    logger.info("Synthetic datasets missing; generating with fixed seed=%d", cfg.get("synthetic_seed", 42))
    generate_synthetic_datasets(
        n_trips=int(cfg.get("synthetic_trip_count", 10000)),
        n_routes=int(cfg.get("synthetic_route_count", 150)),
        seed=int(cfg.get("synthetic_seed", 42)),
        trips_out_csv=trips_path,
        sensors_out_csv=sensors_path,
    )
    return trips_path, sensors_path
