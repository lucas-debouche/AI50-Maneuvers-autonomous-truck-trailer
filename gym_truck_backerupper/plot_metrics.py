# This is a script to generate plots for the training runs
import argparse
import os

from gym_truck_backerupper.metrics.load_metrics import load_training_run_data
from gym_truck_backerupper.metrics.plot_runs import plot_reward, plot_loss, plot_success_rate, plot_stop_reasons, plot_precision, plot_stability, plot_all

# path of the project root directory
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runs_dir = os.path.join(root_dir, "gym_truck_backerupper", "runs")


# A function to generate a plot review as a Markdown file for a given training run, including all the plots for the metrics
def generate_plot_review(plots_dir: str):
    # Create a Markdown file to summarize the plots
    markdown_file_path = os.path.join(plots_dir, "plot_review.md")
    with open(markdown_file_path, "w") as md_file:
        md_file.write("# Training Run Plot Review\n\n")
        md_file.write("This document summarizes the plots generated for the training run.\n\n")

        # List all the plot files in the directory
        plot_files = [f for f in os.listdir(plots_dir) if f.endswith(".png")]
        plot_files.sort()  # Sort the files alphabetically

        for plot_file in plot_files:
            md_file.write(f"## {plot_file}\n\n")
            md_file.write(f"![{plot_file}]({plot_file})\n\n")

    print(f"Plot review generated at: {markdown_file_path}")



def create_plot(metrics_path: str, out_dir: str, ep_metrics: str, show=False):
    # Read the metrics from the CSV file
    # Generate the plot
    run_metrics = load_training_run_data(metrics_path)
    if not show:
        os.makedirs(out_dir, exist_ok=True)

    if ep_metrics == '*':
        plot_all(run_metrics, show, out_dir)       
    elif ep_metrics == "reward":
        plot_reward(run_metrics, show, out_dir)
    elif ep_metrics == "loss":
        plot_loss(run_metrics, show, out_dir)
    elif ep_metrics ==   "success_rate":
        plot_success_rate(run_metrics, show, out_dir)
    elif ep_metrics == "stop_reasons":
        plot_stop_reasons(run_metrics, show, out_dir)
    elif ep_metrics == "precision":
        plot_precision(run_metrics, show, out_dir)
    elif ep_metrics == "stability":
        plot_stability(run_metrics, show, out_dir)
    else:
        print(f"Unknown metric: {ep_metrics}. Skipping.")
    
    

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=str, help="run name to plot")
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--ep_metric", type=str, default="*", help="metric to plot (default: all). Can be one of: reward, loss, success_rate, stop_reasons, precision, stability. Multiple metrics can be specified separated by space.")
    p.add_argument("--show", default=False, action="store_true", help="show the plot instead of saving it")
    p.add_argument("--generate_review", default=False, action="store_true", help="generate a Markdown plot review for the run")
    args = p.parse_args()

    run_path = runs_dir + "/" + args.run
    # Unix-style path separator for Windows
    run_path = run_path.replace("\\", "/")

    if not os.path.exists(run_path):
        print(f"Run path {run_path} does not exist.")
        return

    if args.out_dir is None:
        args.out_dir = run_path + "/plots/"

    create_plot(run_path, args.out_dir, args.ep_metric)

    if args.generate_review:
        generate_plot_review(args.out_dir)


if __name__ == "__main__":
    main()
