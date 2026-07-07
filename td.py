"""
Normalized Time Delta (N-TD) Algorithm
=======================
Implements the N-TD feature extraction that groups sensor events occurring
within a specified time threshold into clusters.

This file contains both the original and a corrected approach.
`time_delta()` computes the gap between consecutive events as a signed
value, so `time_gap >= threshold` never fires when the gap is negative
(i.e. events are out of chronological order) — the sensor group then never
resets and grows unbounded. Applying the reversal metamorphic relations
(MR5, MR6) surfaced this, since they intentionally feed events out of
order. `corrected_time_delta()` fixes it by taking abs() of the gap, and is
the version actually used by `identify_relation.py`.

"""

from utils import normalize_adjacency_matrix

def time_delta(dataframe, adjacency_matrix, threshold=2):
    """
    Build adjacency matrix based on time delta clustering.
    
    Groups sensor events that occur within a specified time threshold.
    All sensors in the same group (time-based cluster) are connected in
    the adjacency matrix.
    
    Algorithm:
        1. Iterate through dataframe rows in order
        2. When time gap exceeds threshold, reset the current group
        3. For each sensor in current group, increment adjacency to all sensors
           in the group (including itself)
    
    Args:
        dataframe (pd.DataFrame): Sorted dataframe with columns: seconds, sensor_name
        adjacency_matrix (pd.DataFrame): Square adjacency matrix indexed by sensor names
        threshold (int): Time threshold in seconds for grouping events (default: 2)
    
    Returns:
        pd.DataFrame: Updated adjacency matrix with TD scores
    """
    if len(dataframe) == 0:
        return adjacency_matrix

    current_group = []
    previous_row = dataframe.iloc[0]
    
    for _, current_row in dataframe.iterrows():
        # Reset group if time gap exceeds threshold
        time_gap = current_row.seconds - previous_row.seconds
        if time_gap >= threshold:
            current_group = []
        
        # Add current sensor to group if not already present
        if current_row.sensor_name not in current_group:
            current_group.append(current_row.sensor_name)
        
        # Update adjacency matrix: all sensors in group connect to current sensor
        for sensor_in_group in current_group:
            adjacency_matrix.loc[sensor_in_group, current_row.sensor_name] += 1
        
        previous_row = current_row
    
    return normalize_adjacency_matrix(adjacency_matrix)


def corrected_time_delta(dataframe, adjacency_matrix, threshold=2):
    """
    Build adjacency matrix based on time delta clustering.
    
    Groups sensor events that occur within a specified time threshold.
    All sensors in the same group (time-based cluster) are connected in
    the adjacency matrix.
    
    Algorithm:
        1. Iterate through dataframe rows in order
        2. When time gap exceeds threshold, reset the current group
        3. For each sensor in current group, increment adjacency to all sensors
           in the group (including itself)
    
    Args:
        dataframe (pd.DataFrame): Sorted dataframe with columns: seconds, sensor_name
        adjacency_matrix (pd.DataFrame): Square adjacency matrix indexed by sensor names
        threshold (int): Time threshold in seconds for grouping events (default: 2)
    
    Returns:
        pd.DataFrame: Updated adjacency matrix with TD scores
    """
    if len(dataframe) == 0:
        return adjacency_matrix

    current_group = []
    previous_row = dataframe.iloc[0]
    
    for _, current_row in dataframe.iterrows():
        # Reset group if time gap exceeds threshold
        time_gap = abs(current_row.seconds - previous_row.seconds)
        if time_gap >= threshold:
            current_group = []
        
        # Add current sensor to group if not already present
        if current_row.sensor_name not in current_group:
            current_group.append(current_row.sensor_name)
        
        # Update adjacency matrix: all sensors in group connect to current sensor
        for sensor_in_group in current_group:
            adjacency_matrix.loc[sensor_in_group, current_row.sensor_name] += 1
        
        previous_row = current_row
    
    return normalize_adjacency_matrix(adjacency_matrix)
