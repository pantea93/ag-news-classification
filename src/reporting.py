"""Small CPU-only helpers for inspecting the recorded experiment evidence."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def load_recorded_results(repo_root):
    directory = Path(repo_root) / "results/recorded"
    return {
        "experiments": pd.read_csv(directory / "experiment_summary.csv"),
        "test": pd.read_csv(directory / "final_test_comparison.csv"),
        "audit": json.loads((directory / "test_data_audit.json").read_text()),
        "demo": pd.read_csv(directory / "workplace_automation_demo.csv"),
    }


def plot_test_comparison(test_results):
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    values = test_results["test_accuracy"] * 100
    bars = ax.bar(["BiLSTM\nRNN-004", "DistilBERT\nTRANS-002"], values,
                  color=["#4477AA", "#228833"], width=0.55)
    ax.bar_label(bars, labels=[f"{x:.2f}%" for x in values], padding=5)
    ax.set(ylim=(0, 100), ylabel="Official test accuracy (%)",
           title="AG News: recorded results on 7,600 test articles")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    return fig


def plot_confusion_matrices(repo_root):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, experiment_id in zip(axes, ["RNN-004", "TRANS-002"]):
        matrix = pd.read_csv(
            Path(repo_root) / f"results/recorded/{experiment_id}_confusion_matrix.csv",
            index_col=0,
        ).to_numpy()
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1900)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > 950 else "black")
        ax.set(xticks=range(4), yticks=range(4), xticklabels=LABELS,
               yticklabels=LABELS, xlabel="Predicted category", ylabel="Actual category",
               title=experiment_id)
        ax.tick_params(axis="x", rotation=30)
    return fig


def metrics_from_confusion(matrix):
    """Compute exact aggregate metrics without per-article predictions."""
    matrix = np.asarray(matrix, dtype=float)
    diagonal = np.diag(matrix)
    precision = np.divide(diagonal, matrix.sum(0), out=np.zeros(4), where=matrix.sum(0) != 0)
    recall = np.divide(diagonal, matrix.sum(1), out=np.zeros(4), where=matrix.sum(1) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(4), where=(precision + recall) != 0)
    return {"accuracy": diagonal.sum() / matrix.sum(),
            "macro_precision": precision.mean(), "macro_recall": recall.mean(),
            "macro_f1": f1.mean()}
