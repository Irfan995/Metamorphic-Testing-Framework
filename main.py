"""
Metamorphic Testing Framework - Main Execution Script
======================================================
This script evaluates Metamorphic Relations (MRs) using N-FNE and N-TD and
compares multiple clustering backends on the generated adjacency matrices.

"""

import time

from identify_relation import run_fne, run_td
from project_config import DATASET_LOC, DATASET_NAME, RANDOM_STATE


# ==================== CONFIGURATION SECTION ====================

CLUSTERING_METHODS = ["spectral", "kmeans", "agglomerative", "louvain"]

METAMORPHIC_RELATIONS = {
    1: "MR1",
    2: "MR2",
    3: "MR3",
    4: "MR4",
    5: "MR5",
    6: "MR6",
    7: "MR7",
    8: "MR8",
    9: "MR9",
    10: "MR10",
}

FNE_OUTPUT_FILE = f"{DATASET_NAME}_fne_score_{RANDOM_STATE}seed.txt"
TD_OUTPUT_FILE = f"{DATASET_NAME}_td_score_{RANDOM_STATE}seed.txt"


def write_header_to_file(file_path, mr_name, separator_style="="):
    """Write a formatted header for a metamorphic relation."""
    header = f"{separator_style * 50} {mr_name} {separator_style * 50}\n"
    with open(file_path, "a") as output_file:
        output_file.write(header)


def write_footer_to_file(file_path, separator_style="="):
    """Write a footer separator so different MR runs are easy to scan."""
    footer = f"{separator_style * 120}\n"
    with open(file_path, "a") as output_file:
        output_file.write(footer)


def write_scores_to_file(file_path, ch_score, si_score, db_score, adjacency_data):
    """Append metric lines and clustered adjacency details to a result file."""
    with open(file_path, "a") as output_file:
        output_file.write(ch_score)
        output_file.write(si_score)
        output_file.write(db_score)
        output_file.write(str(adjacency_data) + "\n")


def execute_fne_tests(mr_number, mr_name, test_params):
    """Execute FNE tests for one MR across the configured clustering methods."""
    print(f"\n{'=' * 60}")
    print(f"Starting FNE Tests for {mr_name}")
    print(f"{'=' * 60}")

    write_header_to_file(FNE_OUTPUT_FILE, mr_name)

    cluster_num = test_params.get("cluster_number", 3)
    clustering_methods = test_params.get("clustering_methods", CLUSTERING_METHODS)
    affinities = test_params.get("affinities", ["precomputed"])
    scaling_factors = test_params.get("scaling_factors", [None])
    reversal_percents = test_params.get("reversal_percents", [None])
    random_noise_percents = test_params.get("random_noise_percents", [None])
    duplicate_data_percents = test_params.get("duplicate_data_percents", [None])

    iterations = []
    param_name = None

    if len(affinities) > 1:
        iterations = affinities
        param_name = "affinity"
    elif len(random_noise_percents) > 1:
        iterations = random_noise_percents
        param_name = "random_noise_percent"
    elif len(duplicate_data_percents) > 1:
        iterations = duplicate_data_percents
        param_name = "duplicate_data_percent"
    elif len(scaling_factors) > 1:
        iterations = scaling_factors
        param_name = "scaling_factor"
    elif len(reversal_percents) > 1:
        iterations = reversal_percents
        param_name = "reversal_percent"
    else:
        iterations = [None]

    for clustering_method in clustering_methods:
        print(f"  Clustering backend: {clustering_method}")
        spectral_only_parameter = param_name == "affinity"
        method_iterations = iterations if (not spectral_only_parameter or clustering_method == "spectral") else [None]

        for param_value in method_iterations:
            if method_iterations != [None]:
                print(f"    Testing with {param_name}: {param_value}")
                with open(FNE_OUTPUT_FILE, "a") as output_file:
                    output_file.write(f"\t\t Method: {clustering_method}, {param_name}: {str(param_value)} \t\t \n")
            else:
                with open(FNE_OUTPUT_FILE, "a") as output_file:
                    if spectral_only_parameter:
                        output_file.write(f"\t\t Method: {clustering_method}, affinity: default({affinities[0]}) \t\t \n")
                    else:
                        output_file.write(f"\t\t Method: {clustering_method} \t\t \n")

            run_kwargs = {
                "cluster_number": cluster_num,
                "clustering_method": clustering_method,
                "cluster_affinity": param_value if param_name == "affinity" else affinities[0],
                "metamorphic_relation": mr_name,
                "dataset_loc": DATASET_LOC,
                "random_noise_percent": param_value if param_name == "random_noise_percent" else random_noise_percents[0],
                "duplicate_data_percent": param_value if param_name == "duplicate_data_percent" else duplicate_data_percents[0],
                "scaling_factor": param_value if param_name == "scaling_factor" else None,
                "dataset_name": DATASET_NAME,
            }

            if param_name == "reversal_percent":
                run_kwargs["reversal_percent"] = param_value

            ch_score, si_score, db_score, adjacency_matrix_list = run_fne(**run_kwargs)
            write_scores_to_file(FNE_OUTPUT_FILE, ch_score, si_score, db_score, adjacency_matrix_list)

    write_footer_to_file(FNE_OUTPUT_FILE)
    print(f"✓ FNE Tests for {mr_name} completed successfully")


def execute_td_tests(mr_number, mr_name, test_params):
    """Execute TD tests for one MR across the configured clustering methods."""
    print(f"\nStarting TD Tests for {mr_name}")

    write_header_to_file(TD_OUTPUT_FILE, mr_name)

    cluster_num = test_params.get("cluster_number", 3)
    threshold = test_params.get("threshold", 3)
    clustering_methods = test_params.get("clustering_methods", CLUSTERING_METHODS)
    affinities = test_params.get("affinities", ["precomputed"])
    scaling_factors = test_params.get("scaling_factors", [None])
    reversal_percents = test_params.get("reversal_percents", [None])
    random_noise_percents = test_params.get("random_noise_percents", [None])
    duplicate_data_percents = test_params.get("duplicate_data_percents", [None])

    iterations = []
    param_name = None

    if len(affinities) > 1:
        iterations = affinities
        param_name = "affinity"
    elif len(random_noise_percents) > 1:
        iterations = random_noise_percents
        param_name = "random_noise_percent"
    elif len(duplicate_data_percents) > 1:
        iterations = duplicate_data_percents
        param_name = "duplicate_data_percent"
    elif len(scaling_factors) > 1:
        iterations = scaling_factors
        param_name = "scaling_factor"
    elif len(reversal_percents) > 1:
        iterations = reversal_percents
        param_name = "reversal_percent"
    else:
        iterations = [None]

    for clustering_method in clustering_methods:
        print(f"  Clustering backend: {clustering_method}")
        spectral_only_parameter = param_name == "affinity"
        method_iterations = iterations if (not spectral_only_parameter or clustering_method == "spectral") else [None]

        for param_value in method_iterations:
            if method_iterations != [None]:
                print(f"    Testing with {param_name}: {param_value}")
                with open(TD_OUTPUT_FILE, "a") as output_file:
                    output_file.write(f"\t\t Method: {clustering_method}, {param_name}: {str(param_value)} \t\t \n")
            else:
                with open(TD_OUTPUT_FILE, "a") as output_file:
                    if spectral_only_parameter:
                        output_file.write(f"\t\t Method: {clustering_method}, affinity: default({affinities[0]}) \t\t \n")
                    else:
                        output_file.write(f"\t\t Method: {clustering_method} \t\t \n")

            run_kwargs = {
                "cluster_number": cluster_num,
                "clustering_method": clustering_method,
                "cluster_affinity": param_value if param_name == "affinity" else affinities[0],
                "threshold": threshold,
                "metamorphic_relation": mr_name,
                "dataset_loc": DATASET_LOC,
                "random_noise_percent": param_value if param_name == "random_noise_percent" else random_noise_percents[0],
                "duplicate_data_percent": param_value if param_name == "duplicate_data_percent" else duplicate_data_percents[0],
                "scaling_factor": param_value if param_name == "scaling_factor" else None,
                "dataset_name": DATASET_NAME,
            }

            if param_name == "reversal_percent":
                run_kwargs["reversal_percent"] = param_value

            ch_score, si_score, db_score, adjacency_matrix_list = run_td(**run_kwargs)
            write_scores_to_file(TD_OUTPUT_FILE, ch_score, si_score, db_score, adjacency_matrix_list)

    write_footer_to_file(TD_OUTPUT_FILE)
    print(f"✓ TD Tests for {mr_name} completed successfully")


def main():
    """Main execution function that orchestrates all metamorphic testing."""
    print("\n" + "=" * 70)
    print(" METAMORPHIC TESTING FRAMEWORK - MAIN EXECUTION")
    print("=" * 70)
    print("\nConfiguration:")
    print(f"  Dataset Location: {DATASET_LOC}")
    print(f"  Dataset Name: {DATASET_NAME}")
    print(f"  Random State: {RANDOM_STATE}")
    print(f"  FNE Output File: {FNE_OUTPUT_FILE}")
    print(f"  TD Output File: {TD_OUTPUT_FILE}")
    print(f"  Clustering Methods: {', '.join(CLUSTERING_METHODS)}")
    print(f"  Total Metamorphic Relations to Test: {len(METAMORPHIC_RELATIONS)}")
    print("=" * 70 + "\n")

    start_time = time.time()

    for relation_num in METAMORPHIC_RELATIONS:
        mr_name = METAMORPHIC_RELATIONS[relation_num]

        if relation_num == 1:
            test_config = {
                "cluster_number": 3,
                "clustering_methods": CLUSTERING_METHODS,
                # Use a few small noise settings so MR1 is exercised without
                # overwhelming the original dataset.
                "random_noise_percents": [10, 25, 50],
            }
            execute_fne_tests(relation_num, mr_name, test_config)
            execute_td_tests(
                relation_num,
                mr_name,
                {
                    "cluster_number": 3,
                    "threshold": 3,
                    "clustering_methods": CLUSTERING_METHODS,
                    "random_noise_percents": test_config["random_noise_percents"],
                },
            )

        elif relation_num == 2:
            test_config = {
                "cluster_number": 3,
                "clustering_methods": CLUSTERING_METHODS,
                "duplicate_data_percents": [0.3, 0.5, 0.7],
            }
            execute_fne_tests(relation_num, mr_name, test_config)
            execute_td_tests(
                relation_num,
                mr_name,
                {
                    "cluster_number": 3,
                    "threshold": 3,
                    "clustering_methods": CLUSTERING_METHODS,
                    "duplicate_data_percents": test_config["duplicate_data_percents"],
                },
            )

        elif relation_num == 3:
            test_config = {
                "cluster_number": 3,
                "clustering_methods": CLUSTERING_METHODS,
                "affinities": ["precomputed", "precomputed_nearest_neighbors", "nearest_neighbors", "rbf"],
            }
            execute_fne_tests(relation_num, mr_name, test_config)
            execute_td_tests(
                relation_num,
                mr_name,
                {
                    "cluster_number": 3,
                    "threshold": 3,
                    "clustering_methods": CLUSTERING_METHODS,
                    "affinities": test_config["affinities"],
                },
            )

        elif relation_num == 4:
            test_config = {
                "cluster_number": 3,
                "clustering_methods": CLUSTERING_METHODS,
                "scaling_factors": [0.5, 1.0, 1.5, 2.0],
            }
            execute_fne_tests(relation_num, mr_name, test_config)
            execute_td_tests(
                relation_num,
                mr_name,
                {
                    "cluster_number": 3,
                    "threshold": 3,
                    "clustering_methods": CLUSTERING_METHODS,
                    "scaling_factors": test_config["scaling_factors"],
                },
            )

        elif relation_num == 5:
            test_config = {
                "cluster_number": 3,
                "clustering_methods": CLUSTERING_METHODS,
            }
            execute_fne_tests(relation_num, mr_name, test_config)
            execute_td_tests(
                relation_num,
                mr_name,
                {"cluster_number": 3, "threshold": 3, "clustering_methods": CLUSTERING_METHODS},
            )

        elif relation_num == 6:
            test_config = {
                "cluster_number": 3,
                "clustering_methods": CLUSTERING_METHODS,
                "reversal_percents": [0.5, 0.6, 0.7, 0.8, 0.9],
            }
            execute_fne_tests(relation_num, mr_name, test_config)
            execute_td_tests(
                relation_num,
                mr_name,
                {
                    "cluster_number": 3,
                    "threshold": 3,
                    "clustering_methods": CLUSTERING_METHODS,
                    "reversal_percents": test_config["reversal_percents"],
                },
            )

        elif relation_num in [7, 8, 9, 10]:
            test_config = {
                "cluster_number": 3,
                "clustering_methods": CLUSTERING_METHODS,
            }
            execute_fne_tests(relation_num, mr_name, test_config)
            execute_td_tests(
                relation_num,
                mr_name,
                {
                    "cluster_number": 3,
                    "threshold": 3,
                    "clustering_methods": CLUSTERING_METHODS,
                },
            )

    end_time = time.time()
    duration = end_time - start_time

    print("\n" + "=" * 70)
    print(" EXECUTION COMPLETED")
    print("=" * 70)
    print(f"Total Execution Time: {duration:.2f} seconds ({duration / 60:.2f} minutes)")
    print("\nResults saved to:")
    print(f"  - {FNE_OUTPUT_FILE}")
    print(f"  - {TD_OUTPUT_FILE}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
