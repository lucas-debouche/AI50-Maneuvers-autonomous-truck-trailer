import pandas as pd
import json

from gym_truck_backerupper.metrics.model.training_run_episode_metrics import TrainingRunEpisodeMetrics
from gym_truck_backerupper.metrics.model.training_run_metrics import TrainingRunMetrics

# load a run parameters from a json file and return a dictionary
def load_params_from_json(file_path: str):
    """Load parameters from a JSON file."""
    try:
        with open(file_path, "r") as f:
                return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return None


# A function to loadt the training run metrics from a csv file and return a TrainingRunMetrics object
def load_training_run_data(file_path: str) -> TrainingRunMetrics:
    df = pd.read_csv(file_path + "/metrics.csv")
    # run_name is contained in the name of the parent directory, we can extract it from the file_path
    run_folder = file_path.split("/")[-1]
    run_name = run_folder
    # run_params are the parameters of the run, they are contained in the file params.json
    run_params = load_params_from_json(run_folder + "/params.json")


    training_episodes = []
    for _, row in df.iterrows():
        episode_metrics = TrainingRunEpisodeMetrics(
            ep_id=row["episode_id"],            
            reward=row["reward"],
            loss=row["loss"],
            success=row["success"],
            stop_reason=row["stop_reason"],
            precision=row["precision"],
            steps_nb=row["steps_nb"],
            total_steps=row["total_steps"],
            stability=row["stability"]            
        )
        training_episodes.append(episode_metrics)

    return TrainingRunMetrics(run_name=run_name, training_episodes=training_episodes, run_params=run_params)