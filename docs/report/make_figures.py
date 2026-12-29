"""Figures of the report. Every sub-command reads log / result files and writes one figure.

    python docs/report/make_figures.py training --run $ARTIFACTS_DIR/runs/<name> --checks 0=<result file> 100=<result file> ...
                                           --out docs/report/figures/training.pdf [--window 25] [--also-cap 2048] [--mark 800]
    python docs/report/make_figures.py caps     --results "Original=<result file>" "GRPO=<result file>"
                                           --out docs/report/figures/caps.pdf
    python docs/report/make_figures.py frontier --sweep "<panel title>=<sweep.json>" [...] --out docs/report/figures/frontier.pdf

Inputs
  training  a GRPO run directory with train_log.jsonl (written by grpo_medusa/grpo/trainer.py) and, for the right panel,
            --checks ITERATION=FILE: validation result files of grpo_medusa.eval.run_eval for checkpoints of the run
            (iteration 0 = the original model). All files hold the same problems. --also-cap N adds the accuracy of
            the same responses cut after N tokens (summary["by_cap"]); --mark names the checkpoint whose value is
            written out (default: the last one).
  caps      result files (layout: grpo_medusa/common/results.py); the figure reads summary["by_cap"]: the accuracy
            when every response is cut after N generated tokens, and the accuracy at the run's own cap.
  frontier  sweep files written by grpo_medusa.medusa.simulate: {"rows": [{"policy": {...}, "rho", "S_calls", "frontier"}]}.
            A point is one policy; "frontier" marks the policies that no other policy beats in both numbers.
The output format follows the file name (.pdf for the report). Sizes are in inches and the text is 8 pt: include the
PDF without scaling (the text width of the report is 6.5 in).
"""
import argparse
import json
import math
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
FONT = 11                                                     # pt at print size: the report's 11pt text
RING = dict(markeredgecolor="white", markeredgewidth=0.8)     # white ring: markers stay readable on top of lines


def style():
    plt.rcParams.update({
        "font.size": FONT, "axes.titlesize": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT,
        "ytick.labelsize": FONT, "legend.fontsize": FONT, "legend.frameon": False, "text.color": INK, "axes.labelcolor": INK_2,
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
    """Left: share of the sampled rollouts that are correct, that finish within the training cap and that give the
    answer in the requested form, as a moving average over --window iterations (single iterations hold 64-128
    rollouts and scatter widely). Right: validation accuracy of the checkpoints given with --checks, each with its
    95% binomial interval; the value of the original model (iteration 0) and of the marked checkpoint are written
    out. A file that was run with a smaller cap than the others appears only in the --also-cap series."""
    train = read_jsonl(os.path.join(args.run, "train_log.jsonl"))
    assert train, "the run has no training iteration yet"
    checks = sorted((int(iteration), read_json(path)) for iteration, path in labelled(args.checks))
    fig, (left, right) = plt.subplots(1, 2, figsize=args.size, constrained_layout=True)
    room = args.size[0] / 2 - 0.45                             # inches a legend may take above one panel

    iterations = [row["iteration"] for row in train]
    for key, label, color, dashes in (("frac_correct", "correct", BLUE, "-"),
                                      ("frac_finished", "finished", ORANGE, (0, (5, 1.5))),
                                      ("frac_strict_format", "#### form", AQUA, (0, (1, 1)))):
        left.plot(iterations, moving_average([row[key] for row in train], args.window), color=color,
                  linestyle=dashes, label=label)
    left.set(xlabel="iteration", ylabel="share of rollouts", ylim=(0, 1.02), xlim=(0, iterations[-1]))
    legend_above(left, *left.get_legend_handles_labels(), room)

    if checks:
        sizes = {check["summary"]["n"] for _, check in checks}
        assert len(sizes) == 1, f"the checks hold different numbers of problems: {sorted(sizes)}"
        n = sizes.pop()
        cap = max(check["meta"]["max_new_tokens"] for _, check in checks)
        own = [(it, 100 * check["summary"]["accuracy"]) for it, check in checks
               if check["meta"]["max_new_tokens"] == cap]
        x, y = [it for it, _ in own], [value for _, value in own]
        half = [1.96 * math.sqrt(value * (100 - value) / n) for value in y]
        right.errorbar(x, y, yerr=half, color=BLUE, marker="o", capsize=2, elinewidth=0.8, capthick=0.8,
                       label=f"cap {cap:,} tokens", zorder=3, **RING)
        if args.also_cap:
            cut = [(it, 100 * check["summary"]["by_cap"][str(args.also_cap)]) for it, check in checks]
            right.plot([it for it, _ in cut], [value for _, value in cut], color=LIGHT_BLUE, marker="s",
                       markersize=5, linestyle=(0, (5, 1.5)), label=f"cut after {args.also_cap:,}", zorder=2, **RING)
        marked = x[-1] if args.mark is None else args.mark
        assert marked in x, f"--mark {marked}: no check of that iteration at cap {cap}"
        for px in dict.fromkeys((x[0], marked)):               # the first value and the marked one, each once
            py, reach = y[x.index(px)], half[x.index(px)]
            right.annotate(f"{py:.1f}", (px, py + reach), xytext=(0, 3), textcoords="offset points", ha="center",
                           va="bottom", fontsize=FONT)
        low, high = right.get_ylim()
        right.set(ylim=(low, high + 0.1 * (high - low)))       # room for the value above the highest interval
        if args.also_cap:                                      # one series needs no legend: the caption names it
            handles, labels = right.get_legend_handles_labels()
            order = sorted(range(len(labels)), key=lambda i: not labels[i].startswith("cap "))
            legend_above(right, [handles[i] for i in order], [labels[i] for i in order], room)
        right.set(ylabel="validation accuracy (%)")
        print(f"checks: n = {n}, cap {cap}, {checks[0][1]['meta']['decoding']}, {checks[0][1]['meta']['dtype']}")
    last = max(iterations[-1], checks[-1][0] if checks else 0)
    right.set(xlabel="iteration", xlim=(-0.04 * last, 1.04 * last))
    save(fig, args.out)


def caps(args):
    """Accuracy against the number of generated tokens a response may use, one line per result file."""
    files = labelled(args.results)
    assert len(files) <= 3, "at most three result files (three validated colours)"
    runs = [read_json(path) for _, path in files]
    summaries = [run["summary"] for run in runs]
    same_n = len({summary["n"] for summary in summaries}) == 1  # then n is not repeated in every legend entry
    fig, ax = plt.subplots(figsize=args.size, constrained_layout=True)
    ends, every_cap = [], set()                                # last point of every line: its value is written out
    for (label, _), run, summary, color, marker in zip(files, runs, summaries, (BLUE, ORANGE, AQUA), "os^"):
        by_cap = {int(cap): value for cap, value in summary["by_cap"].items()}
        by_cap[run["meta"]["max_new_tokens"]] = summary["accuracy"]      # the run's own cap (uncut responses)
        limits = sorted(by_cap)
        accuracy = [100 * by_cap[cap] for cap in limits]
        every_cap.update(limits)
        ax.plot(limits, accuracy, color=color, marker=marker, **RING,
                label=label if same_n else f"{label} (n = {summary['n']})")
        ends.append((limits[-1], accuracy[-1]))
    low, high = ax.get_ylim()
    largest = max(px for px, _ in ends)                        # lines that end there get their label on the right,
    at_edge = [end for end in ends if end[0] == largest]       # a line that ends earlier gets it above its last point
    for (px, py), ty in zip(at_edge, spread([py for _, py in at_edge], 0.16 * (high - low))):
        ax.annotate(f"{py:.1f}", (px, ty), xytext=(6, 0), textcoords="offset points", va="center", fontsize=FONT)
    for px, py in set(ends) - set(at_edge):
        ax.annotate(f"{py:.1f}", (px, py), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=FONT)
    ax.set_xscale("log", base=2)                               # caps double from step to step; labels at powers of 2
    powers = [cap for cap in sorted(every_cap) if cap & (cap - 1) == 0]
    named = powers[::2] if len(powers) > 4 else powers         # at 11pt every second power of two has room
    ax.set_xticks(named, [f"{cap:,}" for cap in named])
    ax.set_xticks([cap for cap in sorted(every_cap) if cap not in named], minor=True)
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.grid(False, axis="x", which="minor")
    ax.set(xlabel="tokens allowed per response", ylabel="accuracy (%)")
    ax.margins(x=0.06)
    ax.set_xlim(right=ax.get_xlim()[1] * 2.2)                  # room on the right for the end labels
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
            right_half = ax.transLimits.transform((row["S_calls"], 100 * row["rho"]))[0] > 0.5
            text = ax.annotate(policy_label(row["policy"]), (row["S_calls"], 100 * row["rho"]),
                               xytext=(-4 if right_half else 4, 5), ha="right" if right_half else "left",
                               textcoords="offset points", fontsize=FONT, color=INK)
            box = text.get_window_extent()
            if any(box.overlaps(other) for other in placed):
                text.remove()
            else:
                placed.append(box)
        if title:
            ax.set_title(title, loc="left")
        ax.set_xlabel(r"$S_\mathrm{calls}$ (AR decoding = 1)")
    axes[0][0].set_ylabel(r"acceptance $\rho$ (%)")
    keys = [Line2D([], [], marker="o", linestyle="none", markerfacecolor=BLUE, **RING),
            Line2D([], [], marker="s", linestyle="none", markerfacecolor=ORANGE, **RING),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=INK_2)]
    fig.legend(keys, ["chain", "tree", "dominated"], loc="outside lower center", ncol=3, handletextpad=0.2,
               columnspacing=0.8)
    save(fig, args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="figure", required=True)
    p = sub.add_parser("training", help="Stage 1: training curves and validation points of one run")
    p.add_argument("--run", required=True, help="run directory with train_log.jsonl")
    p.add_argument("--window", type=int, default=25, help="iterations in the moving average")
    p.add_argument("--checks", nargs="*", default=[], metavar="ITERATION=FILE",
                   help="validation result files of checkpoints, drawn at their iteration (0 = original model)")
    p.add_argument("--also-cap", type=int, help="second series: the same responses cut after this many tokens")
    p.add_argument("--mark", type=int, help="iteration whose accuracy is written out (default: the last check)")
    p.set_defaults(run_figure=training, size=(6.5, 2.3))
    p = sub.add_parser("caps", help="Stage 1: accuracy against the token cap")
    p.add_argument("--results", nargs="+", required=True, metavar="LABEL=FILE", help="result files, at most three")
    p.set_defaults(run_figure=caps, size=(3.15, 2.25))
    p = sub.add_parser("frontier", help="Stage 2: acceptance rate against call speed-up over policies")
    p.add_argument("--sweep", nargs="+", required=True, metavar="TITLE=FILE", help="sweep files, one panel each")
    p.set_defaults(run_figure=frontier, size=(3.15, 2.35))
    for p in sub.choices.values():
        p.add_argument("--out", required=True, help="figure file to write (.pdf)")
        p.add_argument("--size", type=float, nargs=2, metavar=("WIDTH", "HEIGHT"),
                       help="inches (frontier: per panel)")
    args = ap.parse_args()
    style()
    args.run_figure(args)


if __name__ == "__main__":
    main()
