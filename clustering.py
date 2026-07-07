"""
Clustering helpers.

This module turns adjacenct matrices into cluster labels using different
backends so N-FNE and N-TD can stay plug-compatible.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from utils import normalize_adjacency_matrix


SUPPORTED_CLUSTERING_METHODS = ("spectral", "kmeans", "agglomerative", "louvain")


def cluster_adjacency_matrix(
    adjacency_matrix,
    cluster_number=2,
    clustering_method="spectral",
    cluster_affinity="precomputed",
    random_state=42
):
    """
    Cluster an adjacency matrix using one of the supported methods.

    Returns:
        tuple[np.ndarray, np.ndarray, str]:
            - cluster labels
            - features used for metric computation
            - human-readable method descriptor
    """
    clustering_method = clustering_method.lower()
    normalized_matrix = normalize_adjacency_matrix(adjacency_matrix)
    metric_features = SpectralEmbedding(n_components=2, affinity="precomputed", random_state=random_state).fit_transform(adjacency_matrix)

    if clustering_method == "spectral":
        spectral_input = adjacency_matrix if cluster_affinity.startswith("precomputed") else normalized_matrix
        model = SpectralClustering(
            cluster_number,
            affinity=cluster_affinity,
            n_neighbors=2 if cluster_affinity in {"precomputed_nearest_neighbors", "nearest_neighbors", "rbf"} else 10,
            random_state=random_state,
        )
        cluster_labels = model.fit_predict(spectral_input)
        
        return cluster_labels, metric_features, f"spectral/{cluster_affinity}"

    if clustering_method == "kmeans":
        model = KMeans(n_clusters=cluster_number, random_state=random_state, n_init=10)
        cluster_labels = model.fit_predict(normalized_matrix)
        return cluster_labels, metric_features, "kmeans"

    if clustering_method == "agglomerative":
        feature_values = normalized_matrix.values
        try:
            model = AgglomerativeClustering(n_clusters=cluster_number, metric="euclidean", linkage="ward")
        except TypeError:
            model = AgglomerativeClustering(n_clusters=cluster_number, affinity="euclidean", linkage="ward")
        cluster_labels = model.fit_predict(feature_values)
        return cluster_labels, metric_features, "agglomerative"

    if clustering_method == "louvain":
        cluster_labels = run_louvain_clustering(adjacency_matrix.values)
        return cluster_labels, metric_features, "louvain"

    raise ValueError(f"Unsupported clustering method: {clustering_method}")


def compute_clustering_metrics(metric_features, cluster_labels):
    """
    Compute CH, silhouette, and DB metrics safely.

    Some methods can return one cluster or one item per cluster, which makes
    these metrics undefined. In those cases we return readable placeholders.
    """
    unique_labels = np.unique(cluster_labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(cluster_labels):
        return "N/A", "N/A", "N/A"

    ch_score = calinski_harabasz_score(metric_features, cluster_labels)
    sl_score = silhouette_score(metric_features, cluster_labels)
    db_score = davies_bouldin_score(metric_features, cluster_labels)
    return ch_score, sl_score, db_score


def format_metric_lines(dataset_name, metamorphic_relation, cluster_number, method_descriptor, ch_score, sl_score, db_score):
    """Return consistently formatted metric lines for output files."""
    common_prefix = (
        f"Dataset: {dataset_name}, {metamorphic_relation}, Cluster number: {cluster_number}, "
        f"Method: {method_descriptor}, Score: "
    )
    return (
        common_prefix + f"{ch_score}, metric: ch\n",
        common_prefix + f"{sl_score}, metric: sl\n",
        common_prefix + f"{db_score}, metric: db\n",
    )


def run_louvain_clustering(adjacency_matrix, max_iterations=50, tolerance=1e-9):
    """
    Lightweight Louvain-style community detection for small weighted graphs.

    This implementation avoids adding a new dependency while still providing
    modularity-based community detection for MetaVe's sensor graphs.
    """
    current_matrix = np.asarray(adjacency_matrix, dtype=float)
    partition = [{index} for index in range(current_matrix.shape[0])]

    while True:
        labels = local_moving_phase(current_matrix, max_iterations=max_iterations, tolerance=tolerance)
        normalized_labels = normalize_labels(labels)

        if len(set(normalized_labels)) == current_matrix.shape[0]:
            break

        partition = aggregate_partition(partition, normalized_labels)
        next_matrix = aggregate_adjacency_matrix(current_matrix, normalized_labels)

        if next_matrix.shape == current_matrix.shape:
            break

        current_matrix = next_matrix

    final_labels = np.zeros(sum(len(group) for group in partition), dtype=int)
    for community_id, group in enumerate(partition):
        for original_node in group:
            final_labels[original_node] = community_id

    return final_labels


def local_moving_phase(adjacency_matrix, max_iterations=50, tolerance=1e-9):
    labels = list(range(adjacency_matrix.shape[0]))
    best_modularity = compute_modularity(adjacency_matrix, labels)

    for _ in range(max_iterations):
        moved = False

        for node_index in range(adjacency_matrix.shape[0]):
            current_label = labels[node_index]
            neighbor_labels = {
                labels[neighbor_index]
                for neighbor_index, weight in enumerate(adjacency_matrix[node_index])
                if weight > 0
            }
            candidate_labels = neighbor_labels | {current_label}
            best_label = current_label
            best_candidate_modularity = best_modularity

            for candidate_label in candidate_labels:
                trial_labels = labels.copy()
                trial_labels[node_index] = candidate_label
                candidate_modularity = compute_modularity(adjacency_matrix, trial_labels)

                if candidate_modularity > best_candidate_modularity + tolerance:
                    best_candidate_modularity = candidate_modularity
                    best_label = candidate_label

            if best_label != current_label:
                labels[node_index] = best_label
                best_modularity = best_candidate_modularity
                moved = True

        if not moved:
            break

    return labels


def compute_modularity(adjacency_matrix, labels):
    total_weight = adjacency_matrix.sum() / 2.0
    if total_weight == 0:
        return 0.0

    degrees = adjacency_matrix.sum(axis=1)
    modularity = 0.0

    for row_index in range(adjacency_matrix.shape[0]):
        for column_index in range(adjacency_matrix.shape[1]):
            if labels[row_index] == labels[column_index]:
                modularity += adjacency_matrix[row_index, column_index] - (
                    degrees[row_index] * degrees[column_index] / (2.0 * total_weight)
                )

    return modularity / (2.0 * total_weight)


def aggregate_partition(partition, labels):
    grouped_partition = defaultdict(set)
    for group_index, label in enumerate(labels):
        grouped_partition[label].update(partition[group_index])
    return [grouped_partition[label] for label in sorted(grouped_partition)]


def aggregate_adjacency_matrix(adjacency_matrix, labels):
    normalized_labels = normalize_labels(labels)
    community_count = len(set(normalized_labels))
    aggregated_matrix = np.zeros((community_count, community_count), dtype=float)

    for row_index in range(adjacency_matrix.shape[0]):
        for column_index in range(adjacency_matrix.shape[1]):
            aggregated_matrix[normalized_labels[row_index], normalized_labels[column_index]] += adjacency_matrix[row_index, column_index]

    return aggregated_matrix


def normalize_labels(labels):
    label_mapping = {}
    normalized_labels = []

    for label in labels:
        if label not in label_mapping:
            label_mapping[label] = len(label_mapping)
        normalized_labels.append(label_mapping[label])

    return normalized_labels