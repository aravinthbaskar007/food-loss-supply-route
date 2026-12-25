"""Explicit PySpark StructType schemas and domain constants."""

from pyspark.sql.types import (
    BooleanType,
    DateType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

REQUIRED_TRIP_COLUMNS = [
    "Trip_ID",
    "Route_ID",
    "Source",
    "Destination",
    "Commodity",
    "Distance_KM",
    "Temperature",
    "Duration_Hours",
    "Planned_Duration_Hours",
    "Storage_Type",
    "Arrival_Quantity",
    "Quantity_Unit",
    "Modal_Price",
    "Food_Loss_Percentage",
    "Date",
    "Season",
    "Record_Type",
    "Loss_Source",
]

TRIP_RAW_SCHEMA = StructType([
    StructField("Trip_ID", StringType(), nullable=True),
    StructField("Route_ID", StringType(), nullable=True),
    StructField("Source", StringType(), nullable=True),
    StructField("Destination", StringType(), nullable=True),
    StructField("Commodity", StringType(), nullable=True),
    StructField("Distance_KM", DoubleType(), nullable=True),
    StructField("Temperature", DoubleType(), nullable=True),
    StructField("Duration_Hours", DoubleType(), nullable=True),
    StructField("Planned_Duration_Hours", DoubleType(), nullable=True),
    StructField("Storage_Type", StringType(), nullable=True),
    StructField("Arrival_Quantity", DoubleType(), nullable=True),
    StructField("Quantity_Unit", StringType(), nullable=True),
    StructField("Modal_Price", DoubleType(), nullable=True),
    StructField("Food_Loss_Percentage", DoubleType(), nullable=True),
    StructField("Date", StringType(), nullable=True),
    StructField("Season", StringType(), nullable=True),
    StructField("Record_Type", StringType(), nullable=True),
    StructField("Loss_Source", StringType(), nullable=True),
])

INGESTED_TRIP_SCHEMA = StructType([
    StructField("Trip_ID", StringType(), nullable=True),
    StructField("Route_ID", StringType(), nullable=True),
    StructField("Source", StringType(), nullable=True),
    StructField("Destination", StringType(), nullable=True),
    StructField("Commodity", StringType(), nullable=True),
    StructField("Distance_KM", DoubleType(), nullable=True),
    StructField("Temperature", DoubleType(), nullable=True),
    StructField("Duration_Hours", DoubleType(), nullable=True),
    StructField("Planned_Duration_Hours", DoubleType(), nullable=True),
    StructField("Storage_Type", StringType(), nullable=True),
    StructField("Arrival_Quantity", DoubleType(), nullable=True),
    StructField("Quantity_Unit", StringType(), nullable=True),
    StructField("Modal_Price", DoubleType(), nullable=True),
    StructField("Price_Per_KG", DoubleType(), nullable=True),
    StructField("Price_Source", StringType(), nullable=True),
    StructField("Food_Loss_Percentage", DoubleType(), nullable=True),
    StructField("Date", DateType(), nullable=True),
    StructField("Season", StringType(), nullable=True),
    StructField("Record_Type", StringType(), nullable=True),
    StructField("Loss_Source", StringType(), nullable=True),
    StructField("Has_Sensor_Log", BooleanType(), nullable=False),
    StructField("Sensor_Reading_Count", LongType(), nullable=False),
    StructField("Sensor_Mean_Temp_C", DoubleType(), nullable=True),
    StructField("Sensor_Min_Temp_C", DoubleType(), nullable=True),
    StructField("Sensor_Max_Temp_C", DoubleType(), nullable=True),
    StructField("Sensor_Mean_Humidity_Pct", DoubleType(), nullable=True),
    StructField("Sensor_Record_Type", StringType(), nullable=True),
    StructField("Sensor_Join_Method", StringType(), nullable=True),
])

SENSOR_LOG_SCHEMA = StructType([
    StructField("Trip_ID", StringType(), nullable=True),
    StructField("Facility_ID", StringType(), nullable=True),
    StructField("Timestamp", TimestampType(), nullable=True),
    StructField("Temperature_C", DoubleType(), nullable=True),
    StructField("Relative_Humidity_Percent", DoubleType(), nullable=True),
    StructField("Sensor_ID", StringType(), nullable=True),
    StructField("Record_Type", StringType(), nullable=True),
])

AGMARKNET_SCHEMA = StructType([
    StructField("Commodity", StringType(), nullable=True),
    StructField("Market", StringType(), nullable=True),
    StructField("Date", DateType(), nullable=True),
    StructField("Modal_Price", DoubleType(), nullable=True),
    StructField("Price_Unit", StringType(), nullable=True),
    StructField("Price_Source", StringType(), nullable=True),
])

FAO_REFERENCE_SCHEMA = StructType([
    StructField("Commodity_Group", StringType(), nullable=False),
    StructField("Scope", StringType(), nullable=False),
    StructField("Record_Count", IntegerType(), nullable=False),
    StructField("Min_Loss_Pct", DoubleType(), nullable=True),
    StructField("P25_Loss_Pct", DoubleType(), nullable=True),
    StructField("Median_Loss_Pct", DoubleType(), nullable=True),
    StructField("P75_Loss_Pct", DoubleType(), nullable=True),
    StructField("Max_Loss_Pct", DoubleType(), nullable=True),
    StructField("Source_Note", StringType(), nullable=False),
])


def derive_season_from_month(month: int) -> str:
    """Map calendar month (1..12) to the project's Indian agricultural season."""
    if month in (1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    if month in (10, 11, 12):
        return "Post-monsoon"
    raise ValueError(f"Month must be between 1 and 12, got {month}")
