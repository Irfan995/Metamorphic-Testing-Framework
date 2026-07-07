"""
Metamorphic Relation Identification and Analysis
===============================================
Sensor grouping implementation module that implements N-FNE and N-TD adjacency generation and
supports multiple clustering backends for downstream evaluation.

"""

import os

import pandas as pd

from clustering import (
    cluster_adjacency_matrix,
    compute_clustering_metrics,
    format_metric_lines,
)
from fne import frequent_next_event, corrected_frequent_next_event
from metamorphic_relations import (
    add_duplicate_data,
    adding_another_sensor,
    adding_random_noise,
    remove_sensor,
    reverse_partial_data,
    small_data_volume,
)
from neighbor_group import get_adjacency_matrix_list, get_cluster_sensor_list
from td import time_delta, corrected_time_delta
from project_config import (
    MR8_SENSOR_TO_REMOVE,
    MR9_ADDITIONAL_SENSOR,
    MR9_EXISTING_SENSOR,
    MR10_END_DATE,
    MR10_START_DATE,
    RANDOM_STATE,
)
from utils import create_directory

def run_fne(
    cluster_number=2,
    clustering_method="spectral",
    cluster_affinity="precomputed",
    metamorphic_relation="MR7",
    dataset_loc="dataset/apartment-1_dataset.csv",
    scaling_factor=None,
    dataset_name=None,
    random_noise_percent=None,
    duplicate_data_percent=None,
    reversal_percent=None,
):
    """Run the FNE pipeline and cluster the resulting adjacency matrix."""
    adjacency_matrix_dir = "adjacency_matrix"
    fne_adj_dir = adjacency_matrix_dir + "/fne"
    cluster_dir = "cluster"
    fne_cluster_dir = cluster_dir + "/fne"
    method_output_dir = build_method_output_dir(fne_cluster_dir, clustering_method, cluster_affinity)
    ch_score_filename = "score.txt"

    dataframe = prepare_dataframe(
        dataset_loc,
        metamorphic_relation,
        random_noise_percent=random_noise_percent,
        duplicate_data_percent=duplicate_data_percent,
        reversal_percent=reversal_percent,
    )
    unique_sensors = dataframe.sensor_name.unique()
    adjacency_matrix = pd.DataFrame(0.0, columns=unique_sensors, index=unique_sensors)

    print("Frequent next event starts")
    print("---------------------------")
    # adjacency_matrix = frequent_next_event(dataframe, adjacency_matrix)
    adjacency_matrix = corrected_frequent_next_event(dataframe, adjacency_matrix)
    adjacency_matrix = 0.5 * (adjacency_matrix + adjacency_matrix.T)

    if metamorphic_relation == "MR4" and scaling_factor:
        adjacency_matrix = scaling_factor * adjacency_matrix

    print("---------------------------")
    print("Frequent next event ends")

    adjacency_matrix_filename = fne_adj_dir + "/" + metamorphic_relation + "_cluster_" + str(cluster_number) + ".csv"
    save_dataframe_with_directories(adjacency_matrix, adjacency_matrix_filename, [adjacency_matrix_dir, fne_adj_dir], "FNE adjacency matrix")

    return cluster_and_save_results(
        adjacency_matrix=adjacency_matrix,
        cluster_number=cluster_number,
        clustering_method=clustering_method,
        cluster_affinity=cluster_affinity,
        dataset_name=dataset_name,
        metamorphic_relation=metamorphic_relation,
        cluster_dir=cluster_dir,
        method_output_dir=method_output_dir,
        cluster_filename=method_output_dir + "/" + dataset_name + "_cluster_" + str(cluster_number) + ".csv",
        score_filename=method_output_dir + "/" + ch_score_filename,
        flow_label="FNE",
    )


def run_td(
    cluster_number=2,
    clustering_method="spectral",
    cluster_affinity="precomputed",
    threshold=3,
    metamorphic_relation="MR7",
    dataset_loc="dataset/apartment-1_dataset.csv",
    scaling_factor=None,
    dataset_name=None,
    random_noise_percent=None,
    duplicate_data_percent=None,
    reversal_percent=None,
):
    """Run the TD pipeline and cluster the resulting adjacency matrix."""
    adjacency_matrix_dir = "adjacency_matrix"
    td_adj_dir = adjacency_matrix_dir + "/td"
    cluster_dir = "cluster"
    td_cluster_dir = cluster_dir + "/td"
    method_output_dir = build_method_output_dir(td_cluster_dir, clustering_method, cluster_affinity)
    threshold_output_dir = method_output_dir + "/threshold_" + str(threshold)
    ch_score_filename = "score.txt"

    dataframe = prepare_dataframe(
        dataset_loc,
        metamorphic_relation,
        random_noise_percent=random_noise_percent,
        duplicate_data_percent=duplicate_data_percent,
        reversal_percent=reversal_percent,
    )
    unique_sensors = dataframe.sensor_name.unique()
    adjacency_matrix = pd.DataFrame(0.0, columns=unique_sensors, index=unique_sensors)

    print("Time Delta starts")
    print("---------------------------")
    # adjacency_matrix = time_delta(dataframe, adjacency_matrix, threshold=threshold)
    adjacency_matrix = corrected_time_delta(dataframe, adjacency_matrix, threshold=threshold)
    adjacency_matrix = 0.5 * (adjacency_matrix + adjacency_matrix.T)

    if metamorphic_relation == "MR4" and scaling_factor:
        adjacency_matrix = scaling_factor * adjacency_matrix

    print("---------------------------")
    print("Time Delta ends")

    adjacency_matrix_filename = td_adj_dir + "/" + metamorphic_relation + "_cluster_" + str(cluster_number) + ".csv"
    save_dataframe_with_directories(adjacency_matrix, adjacency_matrix_filename, [adjacency_matrix_dir, td_adj_dir], "TD adjacency matrix")

    return cluster_and_save_results(
        adjacency_matrix=adjacency_matrix,
        cluster_number=cluster_number,
        clustering_method=clustering_method,
        cluster_affinity=cluster_affinity,
        dataset_name=dataset_name,
        metamorphic_relation=metamorphic_relation,
        cluster_dir=cluster_dir,
        method_output_dir=threshold_output_dir,
        cluster_filename=threshold_output_dir + "/" + metamorphic_relation + "_cluster_" + str(cluster_number) + ".csv",
        score_filename=threshold_output_dir + "/" + ch_score_filename,
        flow_label="TD",
    )


def prepare_dataframe(
    dataset_loc,
    metamorphic_relation,
    random_noise_percent=None,
    duplicate_data_percent=None,
    reversal_percent=None,
):
    """Load the dataset and apply the selected metamorphic relation."""
    dataframe = pd.read_csv(dataset_loc)
    dataframe["datetime"] = pd.to_datetime(dataframe["seconds"], unit="s")
    dataframe = dataframe.sort_values(by="datetime", ascending=False if metamorphic_relation == "MR5" else True)

    if metamorphic_relation == "MR1":
        dataframe = adding_random_noise(dataframe, random_noise_percent, random_state=RANDOM_STATE)
    if metamorphic_relation == "MR2":
        dataframe = add_duplicate_data(dataframe, duplicate_data_percent, random_state=RANDOM_STATE)
    if metamorphic_relation == "MR6":
        dataframe = reverse_partial_data(dataframe, reversal_percent, random_state=RANDOM_STATE)
    if metamorphic_relation == "MR7":
        dataframe["state"] = dataframe["state"].astype(object)
        dataframe.loc[dataframe["state"] == 1.0, "state"] = "X"
        dataframe.loc[dataframe["state"] == 0.0, "state"] = 1.0
        dataframe.loc[dataframe["state"] == "X", "state"] = 0.0
    if metamorphic_relation == "MR8":
        dataframe = remove_sensor(dataframe, MR8_SENSOR_TO_REMOVE)
    if metamorphic_relation == "MR9":
        dataframe = adding_another_sensor(
            dataframe,
            MR9_EXISTING_SENSOR,
            MR9_ADDITIONAL_SENSOR,
            random_state=RANDOM_STATE,
        )
    if metamorphic_relation == "MR10":
        dataframe = small_data_volume(
            dataframe,
            start_date_str=MR10_START_DATE,
            end_date_str=MR10_END_DATE,
        )

    return dataframe


def cluster_and_save_results(
    adjacency_matrix,
    cluster_number,
    clustering_method,
    cluster_affinity,
    dataset_name,
    metamorphic_relation,
    cluster_dir,
    method_output_dir,
    cluster_filename,
    score_filename,
    flow_label,
):
    """Cluster an adjacency matrix and persist labels and metrics."""
    cluster_score_dict = {}

    print(f"Clustering {flow_label} adjacency matrix using '{clustering_method}'...")
    cluster_labels, metric_features, method_descriptor = cluster_adjacency_matrix(
        adjacency_matrix,
        cluster_number=cluster_number,
        clustering_method=clustering_method,
        cluster_affinity=cluster_affinity,
        random_state=RANDOM_STATE
    )
    cluster_score_dict["cluster_number"] = cluster_number
    cluster_score_dict["clustering_method"] = clustering_method
    cluster_score_dict["cluster"] = cluster_labels.tolist()
    print(cluster_score_dict)

    cluster_dict = get_cluster_sensor_list(cluster_labels, adjacency_matrix)
    adjacency_matrix_list, _ = get_adjacency_matrix_list(cluster_dict, adjacency_matrix)

    ch_score, sl_score, db_score = compute_clustering_metrics(metric_features, cluster_labels)
    score_line, sl_score_line, db_score_line = format_metric_lines(
        dataset_name,
        metamorphic_relation,
        cluster_number,
        method_descriptor,
        ch_score,
        sl_score,
        db_score,
    )

    cluster_dataframe = pd.DataFrame(cluster_labels, index=adjacency_matrix.index)
    save_dataframe_with_directories(cluster_dataframe, cluster_filename, [cluster_dir, method_output_dir], f"{flow_label} cluster file")
    append_unique_score_lines(score_filename, score_line, sl_score_line, db_score_line, cluster_score_dict if flow_label == "TD" else None)

    return score_line, sl_score_line, db_score_line, cluster_dict


def build_method_output_dir(base_dir, clustering_method, cluster_affinity):
    """Build a method-aware output directory path."""
    method_output_dir = base_dir + "/" + clustering_method
    if clustering_method == "spectral":
        method_output_dir = method_output_dir + "/" + cluster_affinity
    return method_output_dir


def save_dataframe_with_directories(dataframe, filename, required_directories, label):
    """Save a dataframe, creating missing directories if necessary."""
    try:
        dataframe.to_csv(filename)
    except OSError as error:
        print(f"Error writing {label}: {error}")
        print("Creating output directories...")
        for directory in required_directories:
            create_nested_directory(directory)

        dataframe.to_csv(filename)
        print(f"Successfully created {label} at {filename}")


def append_unique_score_lines(score_filename, score_line, sl_score_line, db_score_line, metadata=None):
    """Append score lines once, even across repeated runs."""
    existing_lines = []
    try:
        with open(score_filename, "r") as score_file:
            existing_lines = score_file.readlines()
    except FileNotFoundError:
        print(f"Score file not found yet (will be created): {score_filename}")
    except IOError as error:
        print(f"Error reading score file: {error}")

    create_nested_directory(os.path.dirname(score_filename))

    with open(score_filename, "a") as score_file:
        if metadata is not None:
            score_file.write("===============================================================================================================\n")
        if score_line not in existing_lines:
            score_file.write(score_line)
        if sl_score_line not in existing_lines:
            score_file.write(sl_score_line)
        if db_score_line not in existing_lines:
            score_file.write(db_score_line)
        if metadata is not None:
            score_file.write(str(metadata) + "\n")
            score_file.write("===============================================================================================================\n")


def create_nested_directory(directory_path):
    """Create nested directories one level at a time using the existing utility."""
    if not directory_path:
        return

    normalized_path = os.path.normpath(directory_path)
    current_path = ""

    for path_part in normalized_path.split(os.sep):
        current_path = path_part if not current_path else os.path.join(current_path, path_part)
        if not os.path.isdir(current_path):
            create_directory(current_path)
