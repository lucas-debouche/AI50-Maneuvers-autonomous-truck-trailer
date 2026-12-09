# metrics

Python package to store and reload training metrics for reinforcement-learning
sessions (tractor–trailer environment: per-episode summaries plus per-step
rollout records). Metrics are persisted as `;`-delimited CSV files and lazily
loaded on first access.

## Usage

```python
from pathlib import Path
from metrics import TrainingMetricsDirectory
from metrics.objects import TrainingEpisodeMetrics, TrainingEpisodeStepMetrics

# Open (or create) a metrics root
metrics = TrainingMetricsDirectory(Path("~/trainings").expanduser())
metrics.load_all_methods()          # optional: preload all methods found on disk

# A "method" is one training run; get_element lazily loads or creates it
method = metrics.get_element("myrun")

# --- Per-episode summary (episodes_results.csv) ---
episodes = method.episodes_file
episodes.add_record(TrainingEpisodeMetrics(
    episode_id=3, reward=12.5, loss=0.02,
    was_success=True, precision=0.9, stability=0.8,
))

# --- Per-step rollout of one episode (episodes/<id>.csv) ---
steps = method.episodes_directory.get_element(3)
steps.add_row(TrainingEpisodeStepMetrics(
    episode_id=3,
    course="course_a", direction="forward",
    obs_tractor_heading_err=0.1, obs_trailer_heading_err=0.05,
    # ... remaining obs_*, action_steer, reward, next_obs_*, and flags
    terminated=False, truncated=False, success=True,
))

# --- Reading back ---
for record in method.episodes_file.all_records:
    print(record.episode_id, record.reward, record.was_success)

steps.load_all_episodes()           # preload every episode file of this method
episode_rows = method.episodes_directory.get_element(3).all_records
```

## Implementation details

### On-disk layout

The root is a `TrainingMetricsDirectory`. Each training *method* lives in a
directory named `<method>.csv` under the root:

```
<root>/
└── <method 1>.csv/
|   ├── episodes_results.csv        # one row per episode (summary)
|   └── episodes/
|       ├── 0.csv                   # one row per step of episode 0
|       ├── 1.csv
|       └── ...
└── <method 2>.csv/
    ├── episodes_results.csv        # one row per episode (summary)
    └── episodes/
        ├── 0.csv                   # one row per step of episode 0
        ├── 1.csv
        └── ...
```

A method is registered by its name. `load_all_methods()` scans the root for
entries whose name ends in `.csv`; a missing method is created on first access
(`get_element`) with the same layout.

### CSV formats

Both formats use `;` as delimiter and are validated against their exact header
list on load; a missing file is created with the header row. Bool values are
read from `true` / `1` / `yes` (case-insensitive).

#### `episodes_results.csv`

| header      | type  |
|-------------|-------|
| episode_id  | int   |
| reward      | float |
| loss        | float |
| success     | bool  |
| precision   | float |
| stability   | float |

One row per completed episode.

#### `episodes/<episode_id>.csv`

One row per environment step, describing the observation before the action,
the action, the reward, the resulting observation, and how the step ended:

| header                          | type  |
|---------------------------------|-------|
| episode_id                      | int   |
| course                          | str   |
| direction                       | str   |
| obs_tractor_heading_err         | float |
| obs_trailer_heading_err         | float |
| obs_trailer_lat_err             | float |
| obs_hitch                       | float |
| obs_steering                    | float |
| obs_velocity                    | float |
| obs_preview_x1 / obs_preview_y1 | float |
| obs_preview_x2 / obs_preview_y2 | float |
| obs_preview_x3 / obs_preview_y3 | float |
| obs_goal_x / obs_goal_y         | float |
| obs_goal_heading                | float |
| action_steer                    | float |
| reward                          | float |
| next_obs_*                      | float | (same fields as `obs_*`, after the action)
| terminated                      | bool  |
| truncated                       | bool  |
| success                         | bool  |

### Class overview

| class | role |
|-------|------|
| `TrainingMetricsRepertory[_D, _K]` | generic lazy cache: `register_element`, `get_element` (creates on miss via `_new_element`), `knows_element` |
| `TrainingMetricsDirectory` | root repertory keyed by method name (`str`) |
| `TrainingMethodMetricsDirectory` | one method: holds its episodes file + episodes directory |
| `TrainingEpisodesMetricsFile` | per-episode summary CSV (`episodes_results.csv`) |
| `TrainingEpisodesMetricsDirectory` | repertory of episode step files, keyed by episode id (`int`) |
| `TrainingEpisodeFile` | per-episode step CSV (`<episode_id>.csv`) |
| `TrainingMetricsEpisodesDocument` / `TrainingEpisodeStepsMetricsDocument` | in-memory records containers |
| `TrainingEpisodeMetrics` | frozen dataclass, one episode summary |
| `TrainingEpisodeStepMetrics` | frozen dataclass, one environment step |

Requires Python 3.9+.