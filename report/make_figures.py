"""Figures of the report. Every sub-command reads log / result files and writes one figure.

    python report/make_figures.py training --run $P2_ARTIFACTS/runs/<name> --out report/figures/training.pdf
                                           [--window 25] [--fp32 100=<result file> ...]
    python report/make_figures.py caps     --results "Original=<result file>" "GRPO=<result file>"
                                           --out report/figures/caps.pdf
    python report/make_figures.py frontier --sweep "<panel title>=<sweep.json>" [...] --out report/figures/frontier.pdf

Inputs
  training  a GRPO run directory with train_log.jsonl and val_log.jsonl (written by p2/grpo/trainer.py).
            --fp32 ITERATION=FILE adds the float32 evaluation of the model exported at that iteration
            (a result file of p2.eval.run_eval); the validation inside the trainer runs in bfloat16.
  caps      result files (layout: p2/common/results.py); the figure reads summary["by_cap"]: the accuracy
            when every greedy response is cut after N generated tokens.
  frontier  sweep files written by p2.medusa.simulate: {"rows": [{"policy": {...}, "rho", "S_calls", "frontier"}]}.
            A point is one policy; "frontier" marks the policies that no other policy beats in both numbers.
The output format follows the file name (.pdf for the report). Sizes are in inches and the text is 8 pt: include the
PDF without scaling (the text width of the report is 6.5 in).
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")                     # no display needed
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Series colours in a fixed order (blue, orange, aqua): a palette checked for colour-blind separation on white.
# LIGHT_BLUE is a lighter step of the same blue, for a second measure of the same kind. Text and axes stay gray.
# Colour never works alone: every series also has its own marker shape and is named in a legend (print in gray).
BLUE, ORANGE, AQUA, LIGHT_BLUE = "#257de0", "#f47230", "#00b894", "#84b9f3"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RING = dict(markeredgecolor="white", markeredgewidth=0.8)     # white ring: markers stay readable on top of lines


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "legend.frameon": False, "text.color": INK, "axes.labelcolor": INK_2,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.5, "lines.markersize": 6,
        "pdf.fonttype": 42, "savefig.dpi": 200})


def read_json(path):
    with open(path) as f:
        return json.load(f)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def labelled(items):
    """["Label=path", ...] -> [("Label", "path"), ...]"""
    return [tuple(item.split("=", 1)) for item in items]


def moving_average(values, window):
    """Centred moving average. Near both ends the window shrinks to the values that exist (nothing is padded)."""
    half = window // 2
    parts = [values[max(0, i - half):i + half + 1] for i in range(len(values))]
    return [sum(part) / len(part) for part in parts]


def spread(ys, gap):
    """Positions for text labels next to the values `ys`: moved apart until neighbours are at least `gap` apart."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for _ in range(50):
        for a, b in zip(order, order[1:]):
            missing = gap - (out[b] - out[a])
            if missing > 0:
                out[a], out[b] = out[a] - missing / 2, out[b] + missing / 2
    return out


def legend_above(ax, handles, labels, max_width):
    """Legend in the free band above the axes: as many columns as fit into `max_width` inches."""
    renderer = ax.figure.canvas.get_renderer()
    for ncol in range(len(handles), 0, -1):
        legend = ax.legend(handles, labels, ncol=ncol, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.2,
                           handlelength=1.6, columnspacing=1.2)
        if ncol == 1 or legend.get_window_extent(renderer).width <= max_width * ax.figure.dpi:
            return legend


def save(fig, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    print("wrote", path)


def training(args):
    """Left: mean reward and finished rate of the sampled rollouts, per iteration (thin) and as a moving average
    (thick). Right: greedy validation at the iterations where the trainer validated, with the first and the last
    value written out, and the float32 exports given with --fp32 (open diamonds)."""
    train = read_jsonl(os.path.join(args.run, "train_log.jsonl"))
    val = read_jsonl(os.path.join(args.run, "val_log.jsonl"))
    assert train and val, "the run has no training iteration or no validation yet"
    fig, (left, right) = plt.subplots(1, 2, figsize=args.size, constrained_layout=True)
    room = args.size[0] / 2 - 0.45                             # inches a legend may take above one panel

    iterations = [row["iteration"] for row in train]
    for key, label, color in (("mean_reward", "mean reward", BLUE),
                              ("frac_finished", "finished within the cap", ORANGE)):
        values = [row[key] for row in train]
        left.plot(iterations, values, color=color, linewidth=0.5, alpha=0.35)
        left.plot(iterations, moving_average(values, args.window), color=color, label=label)
    left.set(xlabel="iteration", ylabel="mean over sampled rollouts", ylim=(0, 1.02),
             xlim=(0, iterations[-1]))
    legend_above(left, *left.get_legend_handles_labels(), room)

    series = (("accuracy", "accuracy", BLUE, "o"), ("accuracy_strict", "strict accuracy", LIGHT_BLUE, "s"),
              ("finished_rate", "finished", ORANGE, "^"))
    x = [row["iteration"] for row in val]
    ends = []                                                  # (x, y) of the first and last point of every series
    for key, label, color, marker in series:
        y = [100 * row[key] for row in val]
        right.plot(x, y, color=color, marker=marker, label=label, **RING)
        ends += [(x[0], y[0]), (x[-1], y[-1])] if len(x) > 1 else [(x[0], y[0])]
    for item in args.fp32:                                     # float32 exports: open diamonds in the series colour
        iteration, path = item.split("=", 1)
        summary = read_json(path)["summary"]
        for key, _, color, _ in series:
            right.plot(int(iteration), 100 * summary[key], marker="D", markersize=5, linestyle="none",
                       markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.2, zorder=4)
    low, high = right.get_ylim()
    for (px, py), ty in zip(ends, spread([py for _, py in ends], 0.07 * (high - low))):
        first = px == x[0] and len(x) > 1
        right.annotate(f"{py:.1f}", (px, ty), xytext=(5 if first else -5, 6), textcoords="offset points",
                       ha="left" if first else "right", va="bottom", fontsize=7.5)
    right.set(xlabel="iteration", ylabel=f"greedy validation, n = {val[0]['n']} (%)",
              ylim=(low, high + 0.12 * (high - low)))
    handles, labels = right.get_legend_handles_labels()
    if args.fp32:
        handles.append(Line2D([], [], marker="D", markersize=5, linestyle="none", markerfacecolor="white",
                              markeredgecolor=INK_2, markeredgewidth=1.2))
        labels.append("float32 export")
    legend_above(right, handles, labels, room)
    save(fig, args.out)


def caps(args):
    """Accuracy against the number of generated tokens a response may use, one line per result file."""
    files = labelled(args.results)
    assert len(files) <= 3, "at most three result files (three validated colours)"
    summaries = [read_json(path)["summary"] for _, path in files]
    same_n = len({summary["n"] for summary in summaries}) == 1  # then n is not repeated in every legend entry
    fig, ax = plt.subplots(figsize=args.size, constrained_layout=True)
    ends = []                                                  # last point of every line: its value is written out
    for (label, _), summary, color, marker in zip(files, summaries, (BLUE, ORANGE, AQUA), "os^"):
        limits = sorted(int(cap) for cap in summary["by_cap"])
        accuracy = [100 * summary["by_cap"][str(cap)] for cap in limits]
        ax.plot(limits, accuracy, color=color, marker=marker, **RING,
                label=label if same_n else f"{label} (n = {summary['n']})")
        ends.append((limits[-1], accuracy[-1]))
    low, high = ax.get_ylim()
    largest = max(px for px, _ in ends)                        # lines that end there get their label on the right,
    at_edge = [end for end in ends if end[0] == largest]       # a line that ends earlier gets it above its last point
    for (px, py), ty in zip(at_edge, spread([py for _, py in at_edge], 0.09 * (high - low))):
        ax.annotate(f"{py:.1f}", (px, ty), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5)
    for px, py in set(ends) - set(at_edge):
        ax.annotate(f"{py:.1f}", (px, py), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.5)
    ax.set(xlabel="generated tokens allowed per response", ylabel="accuracy (%)",
           xticks=sorted({int(cap) for summary in summaries for cap in summary["by_cap"]}))
    ax.margins(x=0.12)
    if len(files) > 1:                                         # one line needs no legend: the caption names it
        legend_above(ax, *ax.get_legend_handles_labels(), args.size[0] - 0.45)
    save(fig, args.out)


def is_chain(policy):
    return all(c == 1 for c in policy["c_max"][:policy["max_depth"]])


def policy_label(policy):
    """Candidates per node at depth 1, 2, ... and the gate threshold of depth 1, e.g. "3·2·2 | 0.9"."""
    depth = policy["max_depth"]
    gate = policy["min_accept"][0]
    return "·".join(str(c) for c in policy["c_max"][:depth]) + (f" | {gate:g}" if gate > 0 else " | no gate")


def frontier(args):
    """One panel per sweep file: every policy as a point (S_calls, rho). Filled markers and the line are the
    policies that no other policy beats in both numbers (row["frontier"]); those carry a text label."""
    sweeps = labelled(args.sweep)
    fig, axes = plt.subplots(1, len(sweeps), figsize=(args.size[0] * len(sweeps), args.size[1]), sharex=True,
                             sharey=True, constrained_layout=True, squeeze=False)
    for ax, (title, path) in zip(axes[0], sweeps):
        rows = read_json(path)["rows"]
        for chain, color, marker in ((True, BLUE, "o"), (False, ORANGE, "s")):
            for row in rows:
                if is_chain(row["policy"]) == chain:
                    filled = row["frontier"]
                    look = (dict(markerfacecolor=color, zorder=3, **RING) if filled else
                            dict(markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.1, zorder=2))
                    ax.plot(row["S_calls"], 100 * row["rho"], marker=marker, linestyle="none", **look)
        front = sorted((row for row in rows if row["frontier"]), key=lambda row: row["S_calls"])
        ax.plot([row["S_calls"] for row in front], [100 * row["rho"] for row in front], color=INK_2, linewidth=0.8,
                zorder=1)
        ax.margins(x=0.08, y=0.12)
        fig.canvas.draw()                                      # fixes the axis limits, so label boxes can be compared
        placed = []
        for row in front:                                      # a label that would cover an earlier one is left out
            text = ax.annotate(policy_label(row["policy"]), (row["S_calls"], 100 * row["rho"]), xytext=(4, 4),
                               textcoords="offset points", fontsize=7, color=INK)
            box = text.get_window_extent()
            if any(box.overlaps(other) for other in placed):
                text.remove()
            else:
                placed.append(box)
        ax.set_title(title, loc="left")
        ax.set_xlabel(r"$S_\mathrm{calls}$ (autoregressive decoding = 1)")
    axes[0][0].set_ylabel(r"acceptance rate $\rho$ (%)")
    keys = [Line2D([], [], marker="o", linestyle="none", markerfacecolor=BLUE, **RING),
            Line2D([], [], marker="s", linestyle="none", markerfacecolor=ORANGE, **RING),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=INK_2)]
    fig.legend(keys, ["chain", "tree", "open: dominated"], loc="outside lower center", ncol=3, handletextpad=0.3,
               columnspacing=1.5)
    save(fig, args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="figure", required=True)
    p = sub.add_parser("training", help="Stage 1: training curves and validation points of one run")
    p.add_argument("--run", required=True, help="run directory with train_log.jsonl and val_log.jsonl")
    p.add_argument("--window", type=int, default=25, help="iterations in the moving average")
    p.add_argument("--fp32", nargs="*", default=[], metavar="ITERATION=FILE",
                   help="result files of float32 exports, drawn at their iteration")
    p.set_defaults(run_figure=training, size=(6.5, 2.0))
    p = sub.add_parser("caps", help="Stage 1: accuracy against the token cap")
    p.add_argument("--results", nargs="+", required=True, metavar="LABEL=FILE", help="result files, at most three")
    p.set_defaults(run_figure=caps, size=(3.15, 1.9))
    p = sub.add_parser("frontier", help="Stage 2: acceptance rate against call speed-up over policies")
    p.add_argument("--sweep", nargs="+", required=True, metavar="TITLE=FILE", help="sweep files, one panel each")
    p.set_defaults(run_figure=frontier, size=(3.15, 1.9))
    for p in sub.choices.values():
        p.add_argument("--out", required=True, help="figure file to write (.pdf)")
        p.add_argument("--size", type=float, nargs=2, metavar=("WIDTH", "HEIGHT"),
                       help="inches (frontier: per panel)")
    args = ap.parse_args()
    style()
    args.run_figure(args)


if __name__ == "__main__":
    main()
