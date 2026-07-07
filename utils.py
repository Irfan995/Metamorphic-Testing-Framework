"""
Utility Functions for MetaVe Framework
======================================
Provides common utility functions for directory creation, data normalization,
and other shared operations.

"""

import os


def create_directory(directory_path):
    """
    Create a directory if it doesn't already exist.
    
    Uses os.mkdir which creates a single directory. Does not raise an error
    if the directory already exists.
    
    Args:
        directory_path (str): Path to the directory to create
    
    Raises:
        OSError: If directory creation fails (e.g., permission denied)
    """
    if not os.path.isdir(directory_path):
        try:
            os.mkdir(directory_path)
        except OSError as error:
            print(f"Error creating directory '{directory_path}': {error}")
            raise


def normalize_adjacency_matrix(adjacency_matrix_df):
    """
    Normalize an adjacency matrix using min-max normalization.
    
    Scales all values in the matrix to the range [0, 1] using:
        normalized_value = (value - min) / (max - min)
    
    This is useful for comparing adjacency matrices with different scales.
    
    Args:
        adjacency_matrix_df (pd.DataFrame): Adjacency matrix to normalize
    
    Returns:
        pd.DataFrame: Normalized adjacency matrix with values in range [0, 1]
    """
    normalized_matrix = adjacency_matrix_df.copy()
    
    row_index = 0
    for index, row in normalized_matrix.iterrows():
        column_index = 0
        row_min = row.min()
        row_max = row.max()
        
        # Avoid division by zero
        if row_max - row_min == 0:
            normalized_matrix.iloc[row_index, :] = 0
        else:
            for value in row:
                normalized_value = (value - row_min) / (row_max - row_min)
                normalized_matrix.iloc[row_index, column_index] = normalized_value
                column_index += 1
        
        row_index += 1
    
    return normalized_matrix
