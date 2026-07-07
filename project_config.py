"""
Centralized project configuration loaded from environment variables.
"""

import os


def _get_required_env(name, default=None):
    value = os.getenv(name, default)
    if value is None or value == "":
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def _get_int_env(name, default):
    value = os.getenv(name)
    if value in (None, ""):
        return default

    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"Environment variable {name} must be an integer, got: {value}") from error


DATASET_LOC = _get_required_env("METAVE_DATASET_LOC", "dataset/a2_sensor_dataset.csv")
DATASET_NAME = _get_required_env("METAVE_DATASET_NAME", "a-2")
RANDOM_STATE = _get_int_env("METAVE_RANDOM_STATE", 288)
MR8_SENSOR_TO_REMOVE = _get_required_env(
    "METAVE_MR8_SENSOR_TO_REMOVE",
    "F Entrance Motion Sensor",
)
MR9_EXISTING_SENSOR = _get_required_env(
    "METAVE_MR9_EXISTING_SENSOR",
    MR8_SENSOR_TO_REMOVE,
)
MR9_ADDITIONAL_SENSOR = _get_required_env(
    "METAVE_MR9_ADDITIONAL_SENSOR",
    "F Entrance Sonar Sensor",
)
MR10_START_DATE = _get_required_env("METAVE_MR10_START_DATE", "2025-02-05")
MR10_END_DATE = _get_required_env("METAVE_MR10_END_DATE", "2025-02-07")
