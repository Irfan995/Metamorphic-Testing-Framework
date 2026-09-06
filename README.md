# A Metamorphic Testing Framework for Verification and Validation of Unsupervised Sensor Grouping in Smart Spaces via Spectral Clustering

A framework for metamorphic testing of unsupervised sensor-based sensor relational grouping systems using two feature extraction approaches: **N-FNE** (Normalized Frequent Next Event) and **N-TD** (Normalized Time Delta). It evaluates 10 different metamorphic relations (MRs) using two testing approaches: verification and validation.

## Quick Start

```bash
# 1. Install dependencies
pipenv install
# or: pip install -r requirements.txt

# 2. Prepare your dataset (CSV format with: datetime, sensor_name, state, seconds)

# 3. Update the dataset and MR-specific run values in run_metave.sh

# 4. Run the framework
./run_metave.sh
```

## Dataset

The dataset(s) used in this project are publicly available at: `https://doi.org/10.5281/zenodo.21267247`

## Configuring Runs

The recommended entry point is `run_metave.sh`. It exports environment variables
and then calls `python3 main.py`.

Update `run_metave.sh` when you want to change:

- `METAVE_DATASET_LOC` - input CSV path
- `METAVE_DATASET_NAME` - dataset label used in output filenames
- `METAVE_RANDOM_STATE` - seed for reproducible random transformations/clustering
- `METAVE_MR8_SENSOR_TO_REMOVE` - sensor removed for MR8
- `METAVE_MR9_EXISTING_SENSOR` - sensor duplicated for MR9
- `METAVE_MR9_ADDITIONAL_SENSOR` - new sensor name created for MR9
- `METAVE_MR10_START_DATE` - start date for MR10 filtering
- `METAVE_MR10_END_DATE` - end date for MR10 filtering

`project_config.py` reads those values and provides defaults when `main.py` is
run directly. You usually do not need to edit `project_config.py`; prefer
setting values in `run_metave.sh`.

Edit `main.py` only when you want to change the experiment design itself, such
as enabled metamorphic relations, clustering methods, cluster count, thresholds,
affinity values, reversal percentages, scaling factors, noise percentages, or
duplicate-data percentages.

You can also run `python3 main.py` directly, but then the defaults in
`project_config.py` are used unless you export the same `METAVE_*` variables in
your shell first.

## Documentation

For complete documentation, setup instructions, and usage examples, see:
- **[SETUP_GUIDE.md](SETUP_GUIDE.md)** - Comprehensive guide with examples and troubleshooting

## Features

- 10 comprehensive metamorphic relations (MR1-MR10)
- Two analysis algorithms: N-FNE and N-TD
- Multiple clustering backends: spectral, kmeans, agglomerative, and louvain
- Automatic clustering evaluation with 3 metrics: CH, silhouette, and DB
- Batch processing with configurable MR parameters
- Auto-organized output directories and results files

## Key Functions

### Analysis
- `run_fne()` - Execute FNE analysis
- `run_td()` - Execute TD analysis

### Data Transformations (MRs)
- `adding_random_noise()` - MR1
- `add_duplicate_data()` - MR2
- `reverse_partial_data()` - MR6
- `remove_sensor()` - MR8
- `adding_another_sensor()` - MR9
- `small_data_volume()` - MR10
- Inline transformations are made for MR3 in `main.py`; MR4-MR5 and MR7 in `identify_relation.py`

### Utilities
- `frequent_next_event()` - N-FNE feature extraction implementation
- `time_delta()` - N-TD feature extraction implementation
- `normalize_adjacency_matrix()` - Data normalization

## Implementation Notes

`fne.py` and `td.py` each ship two versions of their algorithm: the original
(`frequent_next_event()`, `time_delta()`) and a `corrected_*` variant
(`corrected_frequent_next_event()`, `corrected_time_delta()`). `identify_relation.py`
calls only the `corrected_*` versions; the originals are kept, commented out,
for reference.

The bug that prompted the fix was found by using this framework's own
metamorphic relations: both originals compute the time delta between
consecutive sensor events as a signed value and never take its absolute
value, which is safe only when data is in chronological order. MR5 (reverse
whole dataset) and MR6 (`reverse_partial_data`) intentionally feed events out
of chronological order, so applying them exposed inconsistent results caused
by negative time deltas. The `corrected_*` versions fix this with `abs(...)`
before the delta is used.

## Output

Results are automatically organized:
```
adjacency_matrix/     # Sensor relationship matrices
cluster/             # Clustering results and metrics
*_fne_score_*seed.txt # FNE score summaries
*_td_score_*seed.txt  # TD score summaries
```

## Requirements

- Python 3.12+
- pandas, numpy, scikit-learn, matplotlib

---

## Citation

If you use this approach or any metamorphic relations in your research, please cite:
```
@article{https://doi.org/10.1002/stvr.70029,
author = {Ahmed Irfan, Fahim and Tanvir, Asif and Rahman Fahad, Abdur and Iqbal, Razib},
title = {A Metamorphic Testing Framework for Verification and Validation of Unsupervised Sensor Grouping in Smart Spaces via Spectral Clustering},
journal = {Software Testing, Verification and Reliability},
volume = {36},
number = {7},
pages = {e70029},
keywords = {adjacency matrix, clustering, metamorphic relation, oracle problem, sensor group, time series data},
doi = {https://doi.org/10.1002/stvr.70029},
url = {https://onlinelibrary.wiley.com/doi/abs/10.1002/stvr.70029},
eprint = {https://onlinelibrary.wiley.com/doi/pdf/10.1002/stvr.70029},
year = {2026}
}



```

If you use techniques such as N-FNE or N-TD used in SeReIn-M, please cite:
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

See **[SETUP_GUIDE.md](SETUP_GUIDE.md)** for detailed installation, configuration, and troubleshooting information.
