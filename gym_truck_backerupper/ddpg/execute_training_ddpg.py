# This is a script to execute the DDPG training algorithm.
#
# It will execute 8 predefined training runs :
# - Straight ;  Forward (2.012 m/s) ; 300 episodes ; seed 0 ; warmup 5000 ; eval every 25 ; run name ddpg_straight_fwd_s0
# - Straight ;  Backward (-2.012 m/s) ; 300 episodes ; seed 1 ; warmup 5000 ; eval every 25 ; run name ddpg_straight_bwd_s1
# - Turn ;  Forward (2.012 m/s) ; 300 episodes ; seed 2 ; warmup 5000 ; eval every 25 ; run name ddpg_turn_fwd_s2
# - Turn ;  Backward (-2.012 m/s) ; 300 episodes ; seed 3 ; warmup 5000 ; eval every 25 ; run name ddpg_turn_bwd_s3
# - S-Curve ;  Forward (2.012 m/s) ; 300 episodes ; seed 4 ; warmup 5000 ; eval every 25 ; run name ddpg_scurve_fwd_s4
# - S-Curve ;  Backward (-2.012 m/s) ; 300 episodes ; seed 5 ; warmup 5000 ; eval every 25 ; run name ddpg_scurve_bwd_s5
# - Random ;  Forward (2.012 m/s) ; 500 episodes ; seed 6 ; warmup 5000 ; eval every 50 ; run name ddpg_random_fwd_s6
# - Random ;  Backward (-2.012 m/s) ; 500 episodes ; seed 7 ; warmup 5000 ; eval every 50 ; run name ddpg_random_bwd_s7
# python -u -m ddpg.train_ddpg --course random --velocity 2.012 --episodes 1000 --seed 0  --warmup 5000 --eval-every 50 --run-name ddpg_random_fwd_s0

import subprocess
import sys


runs = [
    {
        "course": "straight",
        "velocity": "2.012",
        "episodes": "300",
        "seed": "0",
        "warmup": "5000",
        "eval_every": "25",
    },
    {
        "course": "straight",
        "velocity": "-2.012",
        "episodes": "300",
        "seed": "1",
        "warmup": "5000",
        "eval_every": "25",
    },
    {
        "course": "turn",
        "velocity": "2.012",
        "episodes": "300",
        "seed": "2",
        "warmup": "5000",
        "eval_every": "25",
    },
    {
        "course": "turn",
        "velocity": "-2.012",
        "episodes": "300",
        "seed": "3",
        "warmup": "5000",
        "eval_every": "25",
    },
    {
        "course": "scurve",
        "velocity": "2.012",
        "episodes": "300",
        "seed": "4",
        "warmup": "5000",
        "eval_every": "25",
    },
    {
        "course": "scurve",
        "velocity": "-2.012",
        "episodes": "300",
        "seed": "5",
        "warmup": "5000",
        "eval_every": "25",
    },
    {
        "course": "random",
        "velocity": "2.012",
        "episodes": "500",
        "seed": "6",
        "warmup": "5000",
        "eval_every": "50",
    },
    {
        "course": "random",
        "velocity": "-2.012",
        "episodes": "500",
        "seed": "7",
        "warmup": "5000",
        "eval_every": "50",
    }
]

if __name__ == "__main__":
    for run in runs:
        try:
            print(f"Executing training run: {run}", flush=True)
            subprocess.run([
                sys.executable, "-u", "-m",
                "ddpg.train_ddpg",
                "--course", run["course"],
                "--velocity", run["velocity"],
                "--episodes", run["episodes"],
                "--seed", run["seed"],
                "--warmup", run["warmup"],
                "--eval-every", run["eval_every"],
                "--run-name", f"ddpg_{run['course']}_{'fwd' if float(run['velocity']) > 0 else 'bwd'}_s{run['seed']}"
            ], check=True)
        
        except subprocess.CalledProcessError as e:
            print(f"Training run failed: {run}")
            print(f"Error: {e}")