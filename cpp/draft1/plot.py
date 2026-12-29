"""Plots the output of ./main (losses.csv, s_curves.csv), like main.ipynb.

Usage: python plot.py [directory with the CSVs]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

directory = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")

losses = np.genfromtxt(directory / "losses.csv", delimiter=",", names=True)
for column, title in [
    ("rotation_error", "Rotation Errors"),
    ("integral", "Integrated error after first crossing of target angle"),
    ("crossings", "Number of target angle crossings after first crossing of target angle"),
]:
    plt.plot(losses[column])
    plt.title(title)
    plt.show()

s_curves = np.genfromtxt(directory / "s_curves.csv", delimiter=",", names=True)
for i in np.unique(s_curves["log"]).astype(int):
    angles = s_curves["rotation_error"][s_curves["log"] == i]
    plt.plot(angles, label=i)
    plt.plot(np.zeros(len(angles)))
plt.legend()
plt.show()
