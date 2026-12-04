"""Make two PNG plots from a simulation's CSV files."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save images without opening a window.
import matplotlib.pyplot as plt


def plot_trajectories(folder):
    paths = {}  # particle ID -> list of (x, y, z) positions

    with (folder / "trajectories.csv").open(newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            particle_id = int(row["id"])
            if particle_id not in paths:
                paths[particle_id] = []
            paths[particle_id].append(
                (float(row["x"]), float(row["y"]), float(row["z"]))
            )

    if not paths:
        raise ValueError("trajectories.csv has no particles")

    figure = plt.figure(figsize=(8, 7))
    axes = figure.add_subplot(111, projection="3d")

    for particle_id, points in paths.items():
        x = [point[0] for point in points]
        y = [point[1] for point in points]
        z = [point[2] for point in points]
        axes.plot(x, y, z, label=f"Particle {particle_id}")
        axes.scatter(x[-1], y[-1], z[-1], s=20)

    axes.set_title("Particle paths")
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    axes.set_zlabel("z")
    if len(paths) <= 10:
        axes.legend()
    figure.tight_layout()
    figure.savefig(folder / "trajectories.png")
    plt.close(figure)


def plot_energy(folder):
    times = []
    kinetic = []
    potential = []
    total = []

    with (folder / "diagnostics.csv").open(newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            times.append(float(row["time"]))
            kinetic.append(float(row["kinetic"]))
            potential.append(float(row["potential"]))
            total.append(float(row["total_energy"]))

    if not times:
        raise ValueError("diagnostics.csv has no samples")

    figure, axes = plt.subplots(figsize=(8, 5))
    axes.plot(times, kinetic, label="Kinetic")
    axes.plot(times, potential, label="Potential")
    axes.plot(times, total, label="Total")
    axes.set_title("Energy over time")
    axes.set_xlabel("Time")
    axes.set_ylabel("Energy")
    axes.grid(True)
    axes.legend()
    figure.tight_layout()
    figure.savefig(folder / "energy.png")
    plt.close(figure)


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/cpu_binary")
    plot_trajectories(folder)
    plot_energy(folder)
    print(f"Saved trajectories.png and energy.png in {folder}")


if __name__ == "__main__":
    main()
