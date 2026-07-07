# A Metamorphic Testing Framework for Verification and Validation of Unsupervised Sensor Grouping in Smart Spaces via Spectral Clustering

## Overview

A framework for metamorphic testing of unsupervised sensor-based sensor relational grouping systems using two feature extraction approaches: **N-FNE** (Normalized Frequent Next Event) and **N-TD** (Normalized Time Delta). It evaluates 10 different metamorphic relations (MRs) using two testing approaches: verification and validation.

## Supported Metamorphic Relations

| MR  | Name                        | Description                                       |
|-----|-----------------------------|---------------------------------------------------|
| MR1 | Adding Random Noise         | Add random noise entries to dataset                |
| MR2 | Duplicate Data Addition     | Duplicate random rows in dataset                  |
| MR3 | Affinity Change             | Test different affinity metrics                   |
| MR4 | Scaling                     | Scale adjacency matrix by factors                 |
| MR5 | Reversing Whole Data        | Reverse entire dataset order                      |
| MR6 | Partial Data Reversal       | Reverse random portion of data                    |
| MR7 | Data Reflection             | Flip binary state values (0↔1)                    |
| MR8 | Removing One Sensor         | Remove specific sensor entries                    |
| MR9 | Adding New Sensor           | Duplicate specific sensor as new sensor           |
| MR10| Small Data Volume Stability | Filter to specific date range                     |

---

## Prerequisites

- **Python 3.12** or higher
- **pip** (Python package manager)
- **pipenv** (optional but recommended for virtual environments)

---

## Installation

### Option 1: Using Pipenv (Recommended)

```bash
cd /path/to/MetaVe
pipenv install
pipenv shell
```

### Option 2: Manual pip Installation

```bash
pip install -r requirements.txt
```

---

## Project Structure

```
MetaVe/
├── run_metave.sh                # Recommended execution script and run config
├── project_config.py             # Environment-backed configuration defaults
├── main.py                      # Main execution script
├── identify_relation.py          # Core analysis functions (run_fne, run_td)
├── metamorphic_relations.py      # MR transformation functions
├── clustering.py                 # Clustering backends and metric helpers
├── fne.py                        # Normalized Frequent Next Event algorithm
├── td.py                         # Normalized Time Delta algorithm
├── neighbor_group.py             # Sensor grouping utilities
├── utils.py                      # General utility functions
├── Pipfile                       # Pipenv dependencies
├── requirements.txt              # pip dependencies
└── README.md                     # This file
```

### Output Directories (Auto-created)

```
MetaVe/
├── adjacency_matrix/
│   ├── fne/                      # FNE adjacency matrices
│   └── td/                       # TD adjacency matrices
└── cluster/
    ├── fne/
    │   ├── precomputed/          # Cluster results by affinity
    │   ├── precomputed_nearest_neighbors/
    │   ├── nearest_neighbors/
    │   └── rbf/
    └── td/
        └── [affinity_types]/
            └── threshold_[value]/
```

---

## Running the Framework

### Recommended Execution

```bash
./run_metave.sh
```

This will:
1. Execute all enabled metamorphic relation tests
2. Generate N-FNE and N-TD analysis for each relation
3. Create clustering evaluation metrics (CH-score, Silhouette, Davies-Bouldin)
4. Save results to output files

If you see `Permission denied`, make the script executable once:

```bash
chmod +x run_metave.sh
./run_metave.sh
```

### Direct Python Execution

You can also run:

```bash
python3 main.py
```

When run this way, `main.py` reads defaults from `project_config.py` unless you
export the same `METAVE_*` environment variables yourself before running it.

### Configuration

For normal runs, edit `run_metave.sh`:

```bash
export METAVE_RANDOM_STATE=300
export METAVE_DATASET_LOC="dataset/synthetic_sensor_timeseries.csv"
export METAVE_DATASET_NAME="synthetic"

# MR8: remove this sensor
export METAVE_MR8_SENSOR_TO_REMOVE="S2"

# MR9: duplicate an existing sensor under a new sensor name
export METAVE_MR9_EXISTING_SENSOR="S2"
export METAVE_MR9_ADDITIONAL_SENSOR="S12"

# MR10: filter data to this date range
export METAVE_MR10_START_DATE="2024-01-01"
export METAVE_MR10_END_DATE="2024-01-25"
```

These values are read by `project_config.py` and then used by `main.py` and
`identify_relation.py`.

Edit `main.py` only when you want to change the experiment design itself:

```python
# Clustering backends used for each MR
CLUSTERING_METHODS = ["spectral", "kmeans", "agglomerative", "louvain"]

# Test parameters for each MR
# Example for MR6 (Partial Data Reversal):
test_config = {
    "cluster_number": 3,
    "clustering_methods": CLUSTERING_METHODS,
    "reversal_percents": [0.5, 0.6, 0.7, 0.8, 0.9],
}
```

Output summary filenames are generated automatically from the dataset name and
random seed:

```python
FNE_OUTPUT_FILE = f"{DATASET_NAME}_fne_score_{RANDOM_STATE}seed.txt"
TD_OUTPUT_FILE = f"{DATASET_NAME}_td_score_{RANDOM_STATE}seed.txt"
```

### Expected Output

```
======================================================================
 METAMORPHIC TESTING FRAMEWORK - MAIN EXECUTION
======================================================================

Configuration:
  Dataset Location: dataset/synthetic_sensor_timeseries.csv
  Dataset Name: synthetic
  Random State: 300
  FNE Output File: synthetic_fne_score_300seed.txt
  TD Output File: synthetic_td_score_300seed.txt
  Clustering Methods: spectral, kmeans, agglomerative, louvain
  Total Metamorphic Relations to Test: 10
======================================================================

============================================================
Starting FNE Tests for MR1
============================================================
  Clustering backend: spectral
    Testing with random_noise_percent: 10
  ...
✓ FNE Tests for MR1 completed successfully

...

======================================================================
 EXECUTION COMPLETED
======================================================================
Total Execution Time: 123.45 seconds (2.06 minutes)

Results saved to:
  - synthetic_fne_score_300seed.txt
  - synthetic_td_score_300seed.txt
======================================================================
```

---

## Input Dataset Format

Your dataset should be a CSV file with the following columns:

| Column       | Type      | Description                          |
|--------------|-----------|--------------------------------------|
| datetime     | datetime  | Timestamp of sensor event            |
| sensor_name  | string    | Name of the sensor                   |
| state        | int/float | Sensor state (typically 0 or 1)      |
| seconds      | float     | Unix timestamp (seconds since epoch) |

### Example Data

```csv
datetime,sensor_name,state,seconds
2025-01-19 10:00:00,Office Door Motion Sensor,1,1737267600
2025-01-19 10:00:05,Office Window Sensor,0,1737267605
2025-01-19 10:00:10,Office Door Motion Sensor,0,1737267610
```

---

## Key Functions

### Metamorphic Relations (`metamorphic_relations.py`)

- `adding_random_noise(data, num_noise_entries)` - MR1
- `add_duplicate_data(data, duplicate_percentage)` - MR2
- `reverse_partial_data(data, reversal_percentage)` - MR6
- `remove_sensor(data, sensor_name)` - MR8
- `adding_another_sensor(data, existing_sensor, additional_sensor)` - MR9
- `small_data_volume(data, start_date_str, end_date_str)` - MR10

### Analysis Algorithms

- `frequent_next_event(dataframe, adjacency_matrix)` - N-FNE algorithm
- `time_delta(dataframe, adjacency_matrix, threshold)` - N-TD algorithm

`identify_relation.py` actually calls the `corrected_frequent_next_event()`/
`corrected_time_delta()` variants of these, not the originals — see
[README.md](README.md#implementation-notes) for why both versions exist.

### Utilities

- `create_directory(directory_path)` - Safe directory creation
- `normalize_adjacency_matrix(adjacency_matrix_df)` - Min-max normalization (0-1)

---

## Output Files

### FNE Results (`{dataset_name}_fne_score_{random_state}seed.txt`)

```
================================================== MR3 ==================================================
Dataset: synthetic, MR3, Cluster number: 3, Method: spectral/precomputed, Score: 542.3, metric: ch
Dataset: synthetic, MR3, Cluster number: 3, Method: spectral/precomputed, Score: 0.631, metric: sl
Dataset: synthetic, MR3, Cluster number: 3, Method: spectral/precomputed, Score: 1.245, metric: db
{'0': ['sensor1', 'sensor2'], '1': ['sensor3', 'sensor4']}
================================================== MR5 ==================================================
...
```

### TD Results (`{dataset_name}_td_score_{random_state}seed.txt`)

TD output has the same summary format as FNE output.

### Clustering Results

Stored in `cluster/fne/` and `cluster/td/` directories:
- `.csv` files containing cluster assignments for each sensor
- Scores in `score.txt` files

### Adjacency Matrices

Stored in `adjacency_matrix/fne/` and `adjacency_matrix/td/` directories:
- `.csv` files with pairwise sensor relationships
- Useful for visualizing sensor interaction patterns

---

## Metrics Explained

### Clustering Evaluation Metrics

1. **Calinski-Harabasz (CH) Index**
   - Higher is better (range: 0 to ∞)
   - Ratio of between-cluster to within-cluster variance
   
2. **Silhouette Score**
   - Range: -1 to 1 (higher is better)
   - Measures how similar clusters are to their neighbors
   - Values > 0.5 indicate good separation
   
3. **Davies-Bouldin Index**
   - Lower is better (range: 0 to ∞)
   - Average similarity of each cluster with its most similar cluster
   - Smaller values indicate better cluster separation

---

## Troubleshooting

### Missing Dataset File

**Error:** `FileNotFoundError: dataset/synthetic_sensor_timeseries.csv`

**Solution:** 
- Ensure your CSV file exists at the specified path
- Update `METAVE_DATASET_LOC` in `run_metave.sh` with the correct path
- If running `python3 main.py` directly, either export `METAVE_DATASET_LOC`
  first or update the default in `project_config.py`

### Wrong MR8, MR9, or MR10 Inputs

**Symptom:** MR8/MR9 fails or MR10 produces very small/empty results.

**Solution:**
- Check that `METAVE_MR8_SENSOR_TO_REMOVE` and `METAVE_MR9_EXISTING_SENSOR`
  exactly match sensor names in the dataset
- Choose an MR10 date range that exists in the dataset and is smaller than the
  full dataset range

### Changing Cluster Counts or MR Parameter Sweeps

**Symptom:** Editing `run_metave.sh` does not change cluster counts,
thresholds, affinities, reversal percentages, scaling factors, noise
percentages, or duplicate-data percentages.

**Solution:** Those experiment-design settings are defined in `main.py`.


## Citation

If you use this approach or any metamorphic relations in your research, please cite:
```

```

Also, if you techniques such as N-FNE or N-TD used in SeReIn-M, please cite:
```
@INPROCEEDINGS{10454867,
  author={Irfan, Fahim Ahmed and Iqbal, Razib and Siddiqua, Ayesha},
  booktitle={2024 IEEE 21st Consumer Communications & Networking Conference (CCNC)}, 
  title={SeReIn-M: Sensor Relationship Inference in Multi-Resident Smart Homes}, 
  year={2024},
  volume={},
  number={},
  pages={1-6},
  keywords={Actuators;Time series analysis;Smart homes;Sensor phenomena and characterization;Feature extraction;Object recognition;Data mining;Policy generation;sensor groups;sensor proximity;spectral clustering;time series data},
  doi={10.1109/CCNC51664.2024.10454867}
  }
```

---


