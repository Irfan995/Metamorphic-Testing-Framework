"""
Neighbor Group Analysis
======================
Provides functions for analyzing sensor clusters and extracting neighbor groups
from adjacency matrices.

Author: MetaVe Project
"""

import pandas as pd


def get_cluster_sensor_list(cluster_labels, adjacency_matrix):
    """
    Group sensors by their assigned cluster labels.
    
    Creates a dictionary mapping each cluster ID to a list of sensors
    assigned to that cluster.
    
    Args:
        cluster_labels (array-like): Cluster label for each sensor (from clustering algorithm)
        adjacency_matrix (pd.DataFrame): Adjacency matrix indexed by sensor names
    
    Returns:
        dict: Mapping of cluster_id -> list of sensor names in that cluster
    
    Example:
        >>> cluster_dict = get_cluster_sensor_list([0, 0, 1, 1], adj_matrix)
        >>> cluster_dict[0]  # Sensors in cluster 0
        ['sensor1', 'sensor2']
    """
    cluster_dataframe = pd.DataFrame(cluster_labels, index=adjacency_matrix.index)
    cluster_mapping = {}
    
    # Build dictionary mapping cluster ID to list of sensors
    for sensor_index, row in cluster_dataframe.iterrows():
        for cluster_id in row:
            if cluster_id not in cluster_mapping:
                cluster_mapping[cluster_id] = []
            cluster_mapping[cluster_id].append(sensor_index)
    
    # Print cluster composition for debugging
    for cluster_id, sensors in cluster_mapping.items():
        print(f"Cluster {cluster_id}: {sensors}")
    
    return cluster_mapping


def get_adjacency_matrix_list(cluster_mapping, adjacency_matrix):
    """
    Extract sub-adjacency matrices for each cluster.
    
    For each cluster, creates a sub-matrix containing only the sensors
    in that cluster and their mutual adjacency values.
    
    Args:
        cluster_mapping (dict): Mapping of cluster_id -> list of sensor names (from get_cluster_sensor_list)
        adjacency_matrix (pd.DataFrame): Full adjacency matrix
    
    Returns:
        tuple: (list of adjacency matrices, list of sensor lists)
               - Each adjacency matrix corresponds to one cluster
               - Each sensor list is the sensors in that cluster
    """
    adjacency_matrix_list = []
    sensor_lists = []
    
    for cluster_id in sorted(cluster_mapping.keys()):
        sensors_in_cluster = cluster_mapping[cluster_id]
        
        # Create sub-matrix for this cluster
        cluster_adjacency = pd.DataFrame(
            0.0,
            columns=sensors_in_cluster,
            index=sensors_in_cluster
        )
        
        # Copy adjacency values for sensors in this cluster
        for sensor_i in sensors_in_cluster:
            for sensor_j in sensors_in_cluster:
                cluster_adjacency.loc[sensor_i, sensor_j] = adjacency_matrix.loc[sensor_i, sensor_j]
        
        adjacency_matrix_list.append(cluster_adjacency)
        sensor_lists.append(sensors_in_cluster)
    
    return adjacency_matrix_list, sensor_lists


def get_neighbour_group_adjacency_matrix(sensor_groups, adjacency_matrix):
    """
    Extract adjacency matrix for a specific group of sensors.
    
    Args:
        sensor_groups (list): List of sensor names to extract
        adjacency_matrix (pd.DataFrame): Full adjacency matrix
    
    Returns:
        pd.DataFrame: Sub-adjacency matrix for the specified sensors
    """
    group_adjacency = pd.DataFrame(
        0.0,
        columns=sensor_groups,
        index=sensor_groups
    )
    
    for sensor_i in sensor_groups:
        for sensor_j in sensor_groups:
            group_adjacency.loc[sensor_i, sensor_j] = adjacency_matrix.loc[sensor_i, sensor_j]
    
    return group_adjacency


def get_groups(adjacency_matrix, number_of_sensors, unique_sensors):
    """
    Group sensors based on their top adjacent sensors.
    
    For each sensor, finds its top N neighbors (excluding itself) based on
    adjacency values, creating a neighbor group of size 1 + N sensors.
    
    Args:
        adjacency_matrix (pd.DataFrame): Adjacency matrix
        number_of_sensors (int): Number of neighbors to include per sensor
        unique_sensors (list): List of all unique sensor names
    
    Returns:
        set: Unique sensor groups (each group is a tuple of sensor names)
    """
    sensor_groups = []
    
    for sensor_index, row in adjacency_matrix.iterrows():
        # Create mapping of sensors to their adjacency values
        sensor_to_value = {}
        for value_index, value in enumerate(row):
            sensor_to_value[unique_sensors[value_index]] = value
        
        # Sort sensors by adjacency value (descending)
        sorted_sensor_pairs = sorted(
            sensor_to_value.items(),
            reverse=True,
            key=lambda x: x[1]
        )
        
        # Build group starting with current sensor
        group = [sensor_index]
        neighbor_count = 0
        
        for sensor_name, _ in sorted_sensor_pairs:
            if sensor_name != sensor_index:
                neighbor_count += 1
                group.append(sensor_name)
            
            # Stop after collecting target number of neighbors
            if neighbor_count >= number_of_sensors - 1:
                break
        
        # Sort group for consistent representation
        group = sorted(group)
        sensor_groups.append(group)
    
    # Remove duplicates by converting to set of tuples
    unique_groups = set()
    for group in sensor_groups:
        unique_groups.add(tuple(group))
    
    print(f"Number of unique groups: {len(unique_groups)}")
    for group in unique_groups:
        print(group)
    
    return unique_groups


def get_groups_sensor_count(adjacency_matrix, number_of_sensors, unique_sensors):
    """
    Group sensors with variable neighbor count.
    
    Groups sensors with a specific number of neighbors. Handles edge cases
    where number_of_sensors is 1 or greater.
    
    Args:
        adjacency_matrix (pd.DataFrame): Adjacency matrix
        number_of_sensors (int): Maximum number of neighbors to include (1-indexed)
        unique_sensors (list): List of all unique sensor names
    
    Returns:
        set: Unique sensor groups (each group is a tuple of sensor names)
    """
    sensor_groups = []
    
    # Special case: groups of size 1 (single sensors only)
    if number_of_sensors == 1:
        for sensor_index in adjacency_matrix.index:
            sensor_groups.append([sensor_index])
    else:
        # Include neighbors up to specified count
        for sensor_index, row in adjacency_matrix.iterrows():
            # Create mapping of sensors to their adjacency values
            sensor_to_value = {}
            for value_index, value in enumerate(row):
                sensor_to_value[unique_sensors[value_index]] = value
            
            # Sort sensors by adjacency value (descending)
            sorted_sensor_pairs = sorted(
                sensor_to_value.items(),
                reverse=True,
                key=lambda x: x[1]
            )
            
            # Build group starting with current sensor
            group = [sensor_index]
            neighbor_count = 0
            
            for sensor_name, _ in sorted_sensor_pairs:
                if sensor_name != sensor_index:
                    neighbor_count += 1
                    group.append(sensor_name)
                
                # Stop after collecting target number of neighbors
                if neighbor_count >= number_of_sensors - 1:
                    break
            
            # Sort group for consistent representation
            group = sorted(group)
            sensor_groups.append(group)
    
    # Remove duplicates by converting to set of tuples
    unique_groups = set()
    for group in sensor_groups:
        unique_groups.add(tuple(group))
    
    print(f"Number of unique groups: {len(unique_groups)}")
    for group in unique_groups:
        print(group)
    
    return unique_groups


def get_groups_knee(adjacency_matrix, unique_sensors):
    """
    Group sensors using the knee detection heuristic.
    
    For each sensor, identifies the optimal number of neighbors by finding
    the point where the adjacency values have the largest drop-off (knee point).
    This automatically determines group size without manual specification.
    
    Args:
        adjacency_matrix (pd.DataFrame): Adjacency matrix
        unique_sensors (list): List of all unique sensor names
    
    Returns:
        set: Unique sensor groups determined by knee point analysis
    """
    sensor_groups = []
    
    for sensor_index, row in adjacency_matrix.iterrows():
        # Create mapping of sensors to their adjacency values
        sensor_to_value = {}
        for value_index, value in enumerate(row):
            sensor_to_value[unique_sensors[value_index]] = value
        
        # Sort sensors by adjacency value (descending)
        sorted_sensor_pairs = sorted(
            sensor_to_value.items(),
            reverse=True,
            key=lambda x: x[1]
        )
        
        # Extract sorted adjacency values
        sorted_values = [value for _, value in sorted_sensor_pairs]
        
        # Find knee point: largest drop between consecutive values
        max_drop = float('-inf')
        knee_point_index = 0
        
        for i in range(len(sorted_values) - 1):
            drop = sorted_values[i] - sorted_values[i + 1]
            if drop > max_drop:
                max_drop = drop
                knee_point_index = i + 1
        
        # Build group using knee point
        group = [sensor_index]
        neighbor_count = 0
        
        for sensor_name, _ in sorted_sensor_pairs:
            if sensor_name != sensor_index:
                neighbor_count += 1
                group.append(sensor_name)
            
            # Stop at knee point
            if neighbor_count >= knee_point_index:
                break
        
        # Sort group for consistent representation
        group = sorted(group)
        sensor_groups.append(group)
    
    # Remove duplicates by converting to set of tuples
    unique_groups = set()
    for group in sensor_groups:
        unique_groups.add(tuple(group))
    
    print(f"Number of unique groups (knee method): {len(unique_groups)}")
    for group in unique_groups:
        print(group)
    
    return unique_groups
