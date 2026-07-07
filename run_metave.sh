#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

export METAVE_RANDOM_STATE=300  # Seed for reproducibility
export METAVE_DATASET_LOC="dataset/synthetic_sensor_timeseries.csv"  # Dataset location
export METAVE_DATASET_NAME="synthetic"  # Dataset name (used for naming output files)

# MR8: sensor removed by remove_sensor(dataframe, sensor_name)
export METAVE_MR8_SENSOR_TO_REMOVE="S2"

# MR9: adding_another_sensor(dataframe, existing_sensor, additional_sensor, ...)
export METAVE_MR9_EXISTING_SENSOR="S2"
export METAVE_MR9_ADDITIONAL_SENSOR="S12"

# MR10: date range used by small_data_volume(dataframe, start_date_str, end_date_str)
# Need to choose a date range that has data in the dataset but smaller than the full range of the dataset.
export METAVE_MR10_START_DATE="2024-01-01"
export METAVE_MR10_END_DATE="2024-01-25"

python3 main.py
