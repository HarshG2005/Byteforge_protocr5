"""
NeuroNav Experiment Comparison & Analysis
Generates comparison plots and statistics from experiment results.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


def load_experiment_results(results_dir: str) -> Dict:
    """Load all experiment results from a directory."""
    results = {}
    
    for exp_dir in Path(results_dir).iterdir():
        if exp_dir.is_dir():
            exp_name = exp_dir.name
            
            # Load metrics
            metrics_path = exp_dir / f"{exp_name}_metrics.json"
            summary_path = exp_dir / "summary.json"
            
            if metrics_path.exists():
                with open(metrics_path, "r") as f:
                    results[exp_name] = {
                        "metrics": json.load(f)
                    }
            
            if summary_path.exists():
                with open(summary_path, "r") as f:
                    if exp_name not in results:
                        results[exp_name] = {}
                    results[exp_name]["summary"] = json.load(f)
    
    return results


def plot_learning_curves(results: Dict, output_path: str):
    """Plot learning curves for all experiments."""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = {
        "baseline": "#888888",
        "exploration": "#2ecc71", 
        "memory": "#ef233c",
    }
    
    # Plot 1: Episode Rewards
    ax1 = axes[0]
    for exp_name, data in results.items():
        if "metrics" not in data:
            continue
        
        metrics = data["metrics"]
        timesteps = metrics.get("timesteps", [])
        rewards = metrics.get("episode_rewards", [])
        
        if not timesteps or not rewards:
            continue
        
        # Smooth with rolling average
        window = min(50, len(rewards) // 10) if len(rewards) > 10 else 1
        rewards_smooth = pd.Series(rewards).rolling(window=window, min_periods=1).mean()
        
        color = colors.get(exp_name, "#666666")
        ax1.plot(timesteps, rewards_smooth, label=exp_name.capitalize(), color=color, linewidth=2)
        ax1.fill_between(timesteps, rewards_smooth * 0.9, rewards_smooth * 1.1, alpha=0.1, color=color)
    
    ax1.set_xlabel("Timesteps", fontsize=12)
    ax1.set_ylabel("Episode Reward (smoothed)", fontsize=12)
    ax1.set_title("Learning Curves: Episode Rewards", fontsize=14)
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.3)
    
    # Plot 2: Episode Length
    ax2 = axes[1]
    for exp_name, data in results.items():
        if "metrics" not in data:
            continue
        
        metrics = data["metrics"]
        timesteps = metrics.get("timesteps", [])
        lengths = metrics.get("episode_lengths", [])
        
        if not timesteps or not lengths:
            continue
        
        window = min(50, len(lengths) // 10) if len(lengths) > 10 else 1
        lengths_smooth = pd.Series(lengths).rolling(window=window, min_periods=1).mean()
        
        color = colors.get(exp_name, "#666666")
        ax2.plot(timesteps, lengths_smooth, label=exp_name.capitalize(), color=color, linewidth=2)
    
    ax2.set_xlabel("Timesteps", fontsize=12)
    ax2.set_ylabel("Episode Length (smoothed)", fontsize=12)
    ax2.set_title("Learning Curves: Episode Duration", fontsize=14)
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"📊 Learning curves saved to {output_path}")


def plot_coverage_comparison(results: Dict, output_path: str):
    """Plot exploration coverage over time."""
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = {
        "baseline": "#888888",
        "exploration": "#2ecc71",
        "memory": "#ef233c",
    }
    
    has_data = False
    for exp_name, data in results.items():
        if "metrics" not in data:
            continue
        
        metrics = data["metrics"]
        timesteps = metrics.get("timesteps", [])
        coverage = metrics.get("coverage", [])
        
        if not coverage:
            continue
        
        has_data = True
        
        # Align lengths
        min_len = min(len(timesteps), len(coverage))
        timesteps = timesteps[:min_len]
        coverage = coverage[:min_len]
        
        # Convert to percentage
        coverage_pct = [c * 100 for c in coverage]
        
        window = min(20, len(coverage_pct) // 5) if len(coverage_pct) > 5 else 1
        coverage_smooth = pd.Series(coverage_pct).rolling(window=window, min_periods=1).mean()
        
        color = colors.get(exp_name, "#666666")
        ax.plot(timesteps, coverage_smooth, label=exp_name.capitalize(), color=color, linewidth=2)
    
    if has_data:
        ax.set_xlabel("Timesteps", fontsize=12)
        ax.set_ylabel("Coverage (%)", fontsize=12)
        ax.set_title("Exploration Coverage Over Training", fontsize=14)
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 100)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"📊 Coverage comparison saved to {output_path}")
    else:
        print("⚠️ No coverage data available")
    
    plt.close()


def plot_final_comparison(results: Dict, output_path: str):
    """Create bar chart comparing final performance."""
    
    experiments = []
    mean_rewards = []
    std_rewards = []
    
    colors = {
        "baseline": "#888888",
        "exploration": "#2ecc71",
        "memory": "#ef233c",
    }
    
    for exp_name, data in results.items():
        if "summary" in data:
            experiments.append(exp_name.capitalize())
            mean_rewards.append(data["summary"].get("final_mean_reward", 0))
            std_rewards.append(data["summary"].get("final_std_reward", 0))
    
    if not experiments:
        print("⚠️ No summary data available for comparison")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(experiments))
    bar_colors = [colors.get(e.lower(), "#666666") for e in experiments]
    
    bars = ax.bar(x, mean_rewards, yerr=std_rewards, capsize=5, color=bar_colors, edgecolor="white", linewidth=2)
    
    ax.set_xlabel("Experiment", fontsize=12)
    ax.set_ylabel("Mean Reward", fontsize=12)
    ax.set_title("Final Performance Comparison", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(experiments, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    
    # Add value labels
    for bar, mean, std in zip(bars, mean_rewards, std_rewards):
        ax.annotate(
            f"{mean:.1f}±{std:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"📊 Final comparison saved to {output_path}")


def generate_report(results: Dict, output_path: str):
    """Generate a markdown report of experiment results."""
    
    lines = [
        "# NeuroNav Experiment Results",
        "",
        f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Summary",
        "",
        "| Experiment | Mean Reward | Std Reward | Training Time |",
        "|------------|-------------|------------|---------------|",
    ]
    
    for exp_name, data in results.items():
        if "summary" in data:
            s = data["summary"]
            mean = s.get("final_mean_reward", "N/A")
            std = s.get("final_std_reward", "N/A")
            time_min = s.get("training_time_seconds", 0) / 60
            
            if isinstance(mean, float):
                mean = f"{mean:.2f}"
            if isinstance(std, float):
                std = f"{std:.2f}"
            
            lines.append(f"| {exp_name.capitalize()} | {mean} | {std} | {time_min:.1f} min |")
    
    lines.extend([
        "",
        "## Learning Curves",
        "",
        "![Learning Curves](learning_curves.png)",
        "",
        "## Coverage Comparison",
        "",
        "![Coverage](coverage_comparison.png)",
        "",
        "## Final Performance",
        "",
        "![Final Comparison](final_comparison.png)",
        "",
    ])
    
    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    
    print(f"📝 Report saved to {output_path}")


def analyze_experiments(results_dir: str = "experiments/results"):
    """Run full analysis on experiment results."""
    
    print("\n" + "="*60)
    print("📊 NeuroNav Experiment Analysis")
    print("="*60 + "\n")
    
    # Load results
    results = load_experiment_results(results_dir)
    
    if not results:
        print(f"❌ No results found in {results_dir}")
        return
    
    print(f"Found {len(results)} experiments: {list(results.keys())}")
    
    # Create output directory
    analysis_dir = os.path.join(results_dir, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)
    
    # Generate plots
    plot_learning_curves(results, os.path.join(analysis_dir, "learning_curves.png"))
    plot_coverage_comparison(results, os.path.join(analysis_dir, "coverage_comparison.png"))
    plot_final_comparison(results, os.path.join(analysis_dir, "final_comparison.png"))
    
    # Generate report
    generate_report(results, os.path.join(analysis_dir, "report.md"))
    
    print(f"\n✅ Analysis complete! Results in {analysis_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroNav Experiment Analysis")
    parser.add_argument(
        "--results-dir",
        type=str,
        default="experiments/results",
        help="Directory containing experiment results"
    )
    
    args = parser.parse_args()
    analyze_experiments(args.results_dir)
