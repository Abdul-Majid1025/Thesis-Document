
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


nblock = [144, 512, 1024, 2048]

calls = [
    5_560_000,
    1_568_000,
    784_000,
    392_000
]



optimized_runs = {
    144: [240.526348, 245.696797, 245.888472],
    512: [113.470259, 114.311685, 114.194707],
    1024: [80.039215, 78.951011, 80.327681],
    2048: [63.292761, 63.273864, 63.302958]
}

unoptimized_time_s = [
    1406.495295,
    428.699505,
    245.484284,
    154.333613
]



optimized_time_s = [
    np.mean(optimized_runs[n])
    for n in nblock
]

optimized_std_s = [
    np.std(optimized_runs[n], ddof=1)
    for n in nblock
]



optimized_wall_runs = {
    144: [852, 854, 861],
    512: [816, 811, 813],
    1024: [803, 800, 806],
    2048: [973, 971, 972]
}


unoptimized_wall_s = [
    2081,
    1143,
    978,
    1068
]


cpu_wall_runs = {
    144: [637, 665, 658],
    512: [717, 766, 764],
    1024: [758, 789, 787],
    2048: [962, 1004, 1006]
}
cpu_wall_s = [np.mean(cpu_wall_runs[n]) for n in nblock]
cpu_wall_std_s = [np.std(cpu_wall_runs[n], ddof=1) for n in nblock]


optimized_wall_s = [
    np.mean(optimized_wall_runs[n])
    for n in nblock
]

optimized_wall_std_s = [
    np.std(optimized_wall_runs[n], ddof=1)
    for n in nblock
]



cpu_vumat_runs = {
    144: [72.974085, 72.427981, 71.913684],
    512: [69.730882, 69.725015, 69.615145],
    1024: [67.857844, 69.425863, 68.060614],
    2048: [97.205610, 96.941449, 95.974053]
}
cpu_vumat_time_s = [np.mean(cpu_vumat_runs[n]) for n in nblock]
cpu_vumat_std_s = [np.std(cpu_vumat_runs[n], ddof=1) for n in nblock]


unoptimized_cpp_elapsed_s = unoptimized_time_s.copy()
unoptimized_time_s = [1420.697, 432.529, 247.299, 155.134]


optimized_avg_us = [
    t / c * 1e6
    for t, c in zip(optimized_time_s, calls)
]

optimized_avg_std_us = [
    t / c * 1e6
    for t, c in zip(optimized_std_s, calls)
]

unoptimized_avg_us = [
    t / c * 1e6
    for t, c in zip(unoptimized_time_s, calls)
]

cpu_avg_us = [
    t / c * 1e6
    for t, c in zip(cpu_vumat_time_s, calls)
]


fig, ax = plt.subplots(
    figsize=(7.2, 4.6),
    constrained_layout=True
)

ax.errorbar(
    nblock,
    optimized_time_s,
    yerr=optimized_std_s,
    marker="o",
    linewidth=1.8,
    markersize=6,
    capsize=4,
    label="GPU Optimised"
)

ax.plot(
    nblock,
    unoptimized_time_s,
    marker="s",
    linewidth=1.8,
    markersize=6,
    label="GPU Unoptimised"
)

ax.set_xlabel("nblock")
ax.set_ylabel("Accumulated GPU wrapper CPU time (s)")
ax.set_xticks(nblock)

ax.grid(
    axis="y",
    linestyle=":",
    linewidth=0.7,
    alpha=0.7
)

ax.legend(frameon=False)

fig.savefig(
    FIG_DIR / "gpu_vumat_time.png",
    dpi=600,
    bbox_inches="tight"
)
fig.savefig(FIG_DIR / "gpu_vumat_time.svg", bbox_inches="tight")

plt.close(fig)



fig, ax = plt.subplots(
    figsize=(7.2, 4.6),
    constrained_layout=True
)

ax.errorbar(
    nblock,
    optimized_avg_us,
    yerr=optimized_avg_std_us,
    marker="o",
    linewidth=1.8,
    markersize=6,
    capsize=4,
    label="GPU Optimised"
)

ax.plot(
    nblock,
    unoptimized_avg_us,
    marker="s",
    linewidth=1.8,
    markersize=6,
    label="GPU Unoptimised"
)

ax.set_xlabel("nblock")
ax.set_ylabel(r"Average GPU wrapper CPU time ($\mu$s/call)")
ax.set_xticks(nblock)

ax.grid(
    axis="y",
    linestyle=":",
    linewidth=0.7,
    alpha=0.7
)

ax.legend(frameon=False)

fig.savefig(
    FIG_DIR / "average_call_time.png",
    dpi=600,
    bbox_inches="tight"
)
fig.savefig(FIG_DIR / "average_call_time.svg", bbox_inches="tight")

plt.close(fig)



x = np.arange(len(nblock))
width = 0.24

fig, ax = plt.subplots(
    figsize=(8.2, 4.8),
    constrained_layout=True
)

ax.bar(
    x - width,
    cpu_wall_s,
    width,
    yerr=cpu_wall_std_s,
    capsize=3,
    label="CPU Fortran"
)

ax.bar(
    x,
    optimized_wall_s,
    width,
    yerr=optimized_wall_std_s,
    capsize=3,
    label="GPU Optimised"
)

ax.bar(
    x + width,
    unoptimized_wall_s,
    width,
    label="GPU Unoptimised"
)

ax.set_xlabel("nblock")
ax.set_ylabel("Abaqus wall-clock time (s)")

ax.set_xticks(x)
ax.set_xticklabels([str(v) for v in nblock])

ax.grid(
    axis="y",
    linestyle=":",
    linewidth=0.7,
    alpha=0.7
)

ax.legend(frameon=False)

fig.savefig(
    FIG_DIR / "abaqus_wallclock.png",
    dpi=600,
    bbox_inches="tight"
)
fig.savefig(FIG_DIR / "abaqus_wallclock.svg", bbox_inches="tight")

plt.close(fig)



csv_file = ROOT / "benchmark_data.csv"

with csv_file.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    w = csv.writer(f)

    w.writerow([
        "nblock",
        "vumat_calls",
        "cpu_vumat_s",
        "optimized_vumat_mean_s",
        "optimized_vumat_std_s",
        "unoptimized_vumat_s",
        "cpu_wallclock_s",
        "optimized_wallclock_mean_s",
        "optimized_wallclock_std_s",
        "unoptimized_wallclock_s",
        "cpu_avg_call_us",
        "optimized_avg_call_us",
        "optimized_avg_call_std_us",
        "unoptimized_avg_call_us",
        "cpu_vumat_std_s",
        "cpu_wallclock_std_s",
        "unoptimized_cpp_elapsed_s"
    ])

    for i in range(len(nblock)):

        w.writerow([
            nblock[i],
            calls[i],
            cpu_vumat_time_s[i],
            optimized_time_s[i],
            optimized_std_s[i],
            unoptimized_time_s[i],
            cpu_wall_s[i],
            optimized_wall_s[i],
            optimized_wall_std_s[i],
            unoptimized_wall_s[i],
            cpu_avg_us[i],
            optimized_avg_us[i],
            optimized_avg_std_us[i],
            unoptimized_avg_us[i],
            cpu_vumat_std_s[i],
            cpu_wall_std_s[i],
            unoptimized_cpp_elapsed_s[i]
        ])



with (ROOT / "cpu_baseline.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow([
        "implementation", "nblock", "vumat_calls",
        "accumulated_vumat_time_s", "average_call_time_us",
        "abaqus_wallclock_s", "run_count", "vumat_cpu_time_std_s",
        "abaqus_wallclock_std_s"
    ])
    w.writerow([
        "CPU Fortran baseline (three-run mean)", nblock[0], calls[0],
        cpu_vumat_time_s[0], cpu_avg_us[0], cpu_wall_s[0],
        len(cpu_wall_runs[nblock[0]]), cpu_vumat_std_s[0], cpu_wall_std_s[0]
    ])

for name in ("gpu_vumat_time", "average_call_time", "abaqus_wallclock"):
    svg_path = FIG_DIR / f"{name}.svg"
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8"
    )

print("\nGPU VUMAT execution time summary")
print("-" * 75)

print(
    f"{'nblock':>8} "
    f"{'Optimised (s)':>18} "
    f"{'Unoptimised (s)':>20} "
    f"{'Improvement':>15}"
)

for i in range(len(nblock)):

    improvement = (
        1 - optimized_time_s[i] / unoptimized_time_s[i]
    ) * 100

    print(
        f"{nblock[i]:>8} "
        f"{optimized_time_s[i]:>18.3f} "
        f"{unoptimized_time_s[i]:>20.3f} "
        f"{improvement:>14.2f}%"
    )


print("\nFigures saved in:", FIG_DIR)
print("CSV saved in:", csv_file)
