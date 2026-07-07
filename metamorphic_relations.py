"""
Metamorphic Relation Transformations
====================================
This module implements various data transformations that represent metamorphic relations.
Each function modifies the input dataset in a specific way to test system behavior under
different conditions.

"""

import pandas as pd
import numpy as np


def adding_random_noise(data, num_noise_entries, random_state=42):
    """
    MR1: Add random noise entries to the dataset.
    
    Creates new random entries with timestamps within the existing range,
    random sensor names from existing sensors, and random state values.
    
    Args:
        data (pd.DataFrame): Input dataset with columns: datetime, sensor_name, state, seconds
        num_noise_entries (int): Number of random noise entries to add
    
    Returns:
        pd.DataFrame: Dataset with noise entries added and sorted by datetime
    """
    df = data[["datetime", "sensor_name", "state", "seconds"]].copy()
    rng = np.random.default_rng(random_state)
    
    # Generate random timestamps within the min-max datetime range
    min_time, max_time = df["datetime"].min(), df["datetime"].max()
    random_timestamps = min_time + (max_time - min_time) * rng.random(num_noise_entries)
    
    # Generate random sensor names and state values
    random_sensor_names = rng.choice(df["sensor_name"], size=num_noise_entries)
    random_state_values = rng.integers(0, 1, size=num_noise_entries)
    
    # Create new entries for the noise data
    new_noise_entries = pd.DataFrame({
        "datetime": random_timestamps,
        "sensor_name": random_sensor_names,
        "state": random_state_values
    })
    
    # Convert datetime to seconds (Unix timestamp)
    new_noise_entries["seconds"] = new_noise_entries["datetime"].apply(lambda x: x.timestamp())
    
    # Combine and sort by datetime
    result_df = pd.concat([df, new_noise_entries]).sort_values(by="datetime").reset_index(drop=True)
    return result_df


def add_duplicate_data(data, duplicate_percentage=0.7, random_state=42):
    """
    MR2: Add duplicate entries to the dataset.
    
    Randomly selects rows and duplicates them, maintaining data integrity.
    
    Args:
        data (pd.DataFrame): Input dataset
        duplicate_percentage (float): Percentage of rows to duplicate (default: 0.7)
    
    Returns:
        pd.DataFrame: Dataset with duplicated rows
    """
    data_copy = data.copy()
    rng = np.random.default_rng(random_state)
    
    # Calculate number of rows to duplicate
    num_duplicates = int(len(data_copy) * duplicate_percentage)
    
    # Randomly select row indices to duplicate
    duplicate_indices = rng.choice(data_copy.index, size=num_duplicates, replace=False)
    
    # Get the rows to duplicate
    duplicate_data = data_copy.loc[duplicate_indices]
    
    # Combine original and duplicate data, then sort
    result_df = pd.concat([data_copy, duplicate_data], ignore_index=True).sort_index().reset_index(drop=True)
    return result_df


def reverse_partial_data(data, reversal_percentage=0.9, random_state=42):
    """
    MR6: Reverse a portion of the dataset.
    
    Randomly selects a contiguous portion of the data and reverses its order.
    This tests system behavior with reversed temporal sequences.
    
    Args:
        data (pd.DataFrame): Input dataset
        reversal_percentage (float): Percentage of data to reverse (default: 0.9)
    
    Returns:
        pd.DataFrame: Dataset with a reversed portion
    """
    if reversal_percentage is None:
        raise ValueError("MR6 requires a reversal_percentage value, but received None.")

    result_df = data.copy()
    rng = np.random.default_rng(random_state)
    
    # Calculate the portion to reverse
    portion_size = int(len(result_df) * reversal_percentage)
    
    # Select random start index for reversal
    if portion_size > 0 and len(result_df) > portion_size:
        start_index = rng.integers(0, len(result_df) - portion_size)
        
        # Reverse the selected portion
        end_index = start_index + portion_size
        result_df.iloc[start_index:end_index] = result_df.iloc[start_index:end_index].iloc[::-1].values
    
    return result_df


def remove_sensor(data, sensor_name):
    """
    MR8: Remove all entries for a specific sensor.
    
    Filters out all rows where sensor_name matches the given sensor.
    
    Args:
        data (pd.DataFrame): Input dataset with sensor_name column
        sensor_name (str): Name of sensor to remove
    
    Returns:
        pd.DataFrame: Dataset without the specified sensor's entries
    """
    filtered_data = data[data["sensor_name"] != sensor_name].copy()
    return filtered_data


def adding_another_sensor(data, existing_sensor, additional_sensor, random_state=42):
    """
    MR9: Add a new sensor by duplicating an existing sensor's data.
    
    Takes all entries from an existing sensor, renames them to a new sensor,
    and adds small time offsets to create realistic variations.
    
    Args:
        data (pd.DataFrame): Input dataset with datetime, sensor_name, and seconds columns
        existing_sensor (str): Name of the sensor to duplicate from
        additional_sensor (str): Name for the new sensor
    
    Returns:
        pd.DataFrame: Dataset with new sensor entries added and sorted by datetime
    """
    # Get rows for the existing sensor
    sensor_rows = data[data["sensor_name"] == existing_sensor].copy()
    
    # Change sensor name to new sensor
    sensor_rows["sensor_name"] = additional_sensor

    rng = np.random.default_rng(random_state)
    
    # Add small random time offset (1-10 seconds) to create realistic variation
    time_delta_seconds = pd.to_timedelta(rng.integers(1, 10, size=len(sensor_rows)), unit="s")
    sensor_rows["datetime"] = sensor_rows["datetime"] + time_delta_seconds
    
    # Update seconds column to match new datetime
    sensor_rows["seconds"] = sensor_rows["datetime"].apply(lambda x: x.timestamp())
    
    # Combine with original data and sort by datetime
    combined_data = pd.concat([data, sensor_rows]).sort_values(by="datetime").reset_index(drop=True)
    return combined_data


def small_data_volume(data, start_date_str='2025-02-05', end_date_str='2025-02-07'):
    """
    MR10: Small Data Volume Stability - Filter data to a specific time range.
    
    Extracts a subset of data within the specified date range.
    Tests system behavior with smaller datasets.
    
    Args:
        data (pd.DataFrame): Input dataset with datetime column
        start_date_str (str): Start date in YYYY-MM-DD format (default: '2025-01-19')
        end_date_str (str): End date in YYYY-MM-DD format (default: '2024-10-18')
    
    Returns:
        pd.DataFrame: Filtered dataset within the date range
    """
    start_date = pd.to_datetime(start_date_str)
    end_date = pd.to_datetime(end_date_str)
    
    filtered_data = data[(data['datetime'] >= start_date) & (data['datetime'] <= end_date)].copy()
    return filtered_data
