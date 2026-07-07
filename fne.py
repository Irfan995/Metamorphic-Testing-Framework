"""
Normalized Frequent Next Event (N-FNE) Algorithm
===================================
Implements the N-FNE feature extraction that builds an adjacency matrix
based on sensor transition frequencies and the time between transitions.

This file contains both the original and a corrected approach.
`frequent_next_event()` computes the time delta between consecutive events
as a signed value, which silently collapses to a floor of 1.0 whenever the
delta is negative (i.e. events are out of chronological order). Applying
the reversal metamorphic relations (MR5, MR6) surfaced this, since they
intentionally feed events out of order. `corrected_frequent_next_event()`
fixes it by taking abs() of the delta, and is the version actually used by
`identify_relation.py`.

"""

from math import ceil
from utils import normalize_adjacency_matrix


def frequent_next_event(dataframe, adjacency_matrix):
    """
    Build adjacency matrix based on frequent sensor transitions.
    
    For each sensor transition, increments the adjacency matrix value by 1/t
    where t is the minimum time (in seconds) between the two sensor events.
    This captures both transition frequency and timing proximity.
    
    Algorithm:
        1. Iterate through sorted dataframe rows
        2. When sensor changes from row i to row i+1:
            - Calculate time delta: t = max(current_seconds - previous_seconds, 1)
            - Increment adjacency[previous_sensor][current_sensor] by 1/t
    
    Args:
        dataframe (pd.DataFrame): Sorted dataframe with columns: sensor_name, seconds
        adjacency_matrix (pd.DataFrame): Square adjacency matrix indexed by sensor names
    
    Returns:
        pd.DataFrame: Updated adjacency matrix with FNE scores
    """
    if len(dataframe) == 0:
        return adjacency_matrix
    
    previous_row = dataframe.iloc[0]
    
    for _, current_row in dataframe.iterrows():
        # Check if sensor changed between consecutive rows
        if current_row.sensor_name != previous_row.sensor_name:
            # Calculate time delta between sensor events
            time_delta = max(ceil(current_row.seconds - previous_row.seconds), 1.0)
            
            # Update adjacency matrix with frequency-weighted by inverse of time delta
            adjacency_matrix.loc[previous_row.sensor_name, current_row.sensor_name] += 1 / time_delta
        
        previous_row = current_row
    
    return normalize_adjacency_matrix(adjacency_matrix)


def corrected_frequent_next_event(dataframe, adjacency_matrix):
    """
    Build adjacency matrix based on frequent sensor transitions.
    
    For each sensor transition, increments the adjacency matrix value by 1/t
    where t is the minimum time (in seconds) between the two sensor events.
    This captures both transition frequency and timing proximity.
    
    Algorithm:
        1. Iterate through sorted dataframe rows
        2. When sensor changes from row i to row i+1:
            - Calculate time delta: t = max(current_seconds - previous_seconds, 1)
            - Increment adjacency[previous_sensor][current_sensor] by 1/t
    
    Args:
        dataframe (pd.DataFrame): Sorted dataframe with columns: sensor_name, seconds
        adjacency_matrix (pd.DataFrame): Square adjacency matrix indexed by sensor names
    
    Returns:
        pd.DataFrame: Updated adjacency matrix with FNE scores
    """
    if len(dataframe) == 0:
        return adjacency_matrix
    
    previous_row = dataframe.iloc[0]
    
    for _, current_row in dataframe.iterrows():
        # Check if sensor changed between consecutive rows
        if current_row.sensor_name != previous_row.sensor_name:
            # Calculate time delta between sensor events
            time_delta = abs(current_row.seconds - previous_row.seconds)
            if time_delta == 0:
                time_delta = 1
            # Update adjacency matrix with frequency-weighted by inverse of time delta
            adjacency_matrix.loc[previous_row.sensor_name, current_row.sensor_name] += 1 / time_delta
        
        previous_row = current_row
    
    return normalize_adjacency_matrix(adjacency_matrix)
