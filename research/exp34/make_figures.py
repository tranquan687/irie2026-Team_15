"""Figures and LaTeX tables for Exp. 3 / Exp. 4 from the output of run_eval.py.

    ~/miniforge3/envs/occbench/bin/python -B research/exp34/make_figures.py [--results DIR] [--out DIR]

Reads   <results>/exp34_{audio,video}.json (either one or both)
Writes  fig_exp3_position, fig_exp4_intensity, fig_top10_overlap, fig_exp4_per_source  (.pdf, .png)
        table_exp3.tex, table_exp4.tex, table_exp3_pairwise.tex  (need \\usepackage{booktabs})
Figures are drawn at single-column width (3.4 in) with 7-8 pt text: include them at that size or larger.
Every number comes from the JSON files. The middle position is never shown for video, because almost
no video query has more than one sentence.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

TASKS = ["audio", "video"]
FUSIONS = {"audio": ["fused", "fused_no_msclap"], "video": ["fused"]}
POSITIONS = {"audio": ["prefix", "middle", "suffix"], "video": ["prefix", "suffix"]}
RATES = ["0", "50", "100", "200"]
SHARE = "share_over_74_tokens"
NAMES = {"fused": "Fused", "fused_no_msclap": "Fused w/o MS-CLAP", "msclap2023": "MS-CLAP 2023",
         "larger_clap_general": "LAION general", "clap-htsat-unfused": "LAION HTSAT-unfused",
         "clap-htsat-fused": "LAION HTSAT-fused", "larger_clap_music_and_speech": "LAION music+speech",
         "bm25": "BM25", "dense": "Dense (Qwen3)", "full": "Dense, desc.+transcript", "caption": "Dense, description"}

INK, INK2, GRID, AXIS = "#191919", "#555555", "#e7e7e7", "#c2c2c2"
STYLE = {"fused": ("#257de0", "o"), "fused_no_msclap": ("#f47230", "s")}
NOISE = {"50": ("#84b9f3", "o"), "100": ("#257de0", "s"), "200": ("#0e3d7e", "D")}  # one hue, light to dark
WIDTH = 3.4
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8,
    "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "text.color": INK,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.constrained_layout.use": True})


# ---------------------------------------------------------------------- input
def load(folder):
    data = {}
    for t in TASKS:
        p = folder / f"exp34_{t}.json"
        if p.exists():
            data[t] = json.load(open(p, encoding="utf-8"))
            check(data[t], t, p)
    if not data:
        sys.exit(f"ERROR: neither exp34_audio.json nor exp34_video.json is in {folder}. Run run_eval.py first.")
    return data


def check(d, task, path):
    """Stop with the file name if something these figures need is absent."""
    try:
        assert d["task"] == task, f"task is {d['task']!r}"
        for exp, conds in [("exp3", POSITIONS[task]), ("exp4", RATES)]:
            for c in conds:
                d[exp][c]["n"], d[exp][c][SHARE]
                for s in FUSIONS[task]:
                    for k in ["score", "delta", "ci95", "wins", "ties", "losses", "top10_overlap", "top10_overlap_ci95"]:
                        d[exp][c]["sources"][s][k]
        for s in FUSIONS[task]:
            d["baseline"][s]["score"], d["exp3_position_comparison"][s]["prefix_minus_suffix_all"]
            for c in POSITIONS[task] if task == "audio" else []:
                for k in ["score", "delta", "ci95", "top10_overlap", "top10_overlap_ci95", SHARE]:
                    d["exp3_position_comparison"][s]["multi_sentence"][c][k]
        d["metric"], d["exp3_position_comparison"]["n_multi_sentence"]
    except (KeyError, AssertionError) as e:
        sys.exit(f"ERROR: {path} is not a complete run_eval.py result ({type(e).__name__}: {e})")


def nice(s):
    return NAMES.get(s, s)


# ---------------------------------------------------------------------- drawing
def interval(ax, x, y, ci, color, marker, horizontal=True, ms=5.5, caps=False):
    a, b = ([ci[0], ci[1]], [y, y]) if horizontal else ([x, x], [ci[0], ci[1]])
    ax.plot(a, b, color=color, lw=1.5, solid_capstyle="butt", zorder=3)
    if caps:
        ax.plot(a, b, color=color, marker="|" if horizontal else "_", ms=6, mew=1, ls="none", zorder=3)
    ax.plot([x], [y], marker=marker, color=color, ms=ms, mec="white", mew=0 if caps else 0.8, ls="none", zorder=4)


def forest(ax, labels, series, zero=True, dodge=0.38, ms=5.5, caps=False):
    """Rows top to bottom. series: [(color, marker, [(value, ci) per row])], dodged inside a row."""
    k = len(series)
    for j, (color, marker, pts) in enumerate(series):
        off = (j - (k - 1) / 2) * (dodge / max(k - 1, 1))
        for i, (v, ci) in enumerate(pts):
            interval(ax, v, i + off, ci, color, marker, ms=ms, caps=caps)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.xaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
    if zero:
        ax.axvline(0, color=INK2, lw=0.9, zorder=2)


def fusion_legend(fig, data):
    if "audio" in data:
        h = [Line2D([], [], color=STYLE[s][0], marker=STYLE[s][1], ms=5.5, mec="white", mew=0.8, lw=1.5,
                    label=nice(s) + (" (audio only)" if s != "fused" and "video" in data else ""))
             for s in FUSIONS["audio"]]
        fig.legend(handles=h, loc="outside upper center", ncols=2, frameon=False, handlelength=1.8, columnspacing=1.4)


def save(fig, out, name):
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"{name}.{ext}", dpi=300)
        print("wrote", out / f"{name}.{ext}")
    plt.close(fig)


def stacked(rows_per_panel, extra=0.62):
    """One column of panels whose row height is the same in every panel."""
    h = sum(rows_per_panel) * 0.24 + len(rows_per_panel) * extra + 0.25
    fig, axes = plt.subplots(len(rows_per_panel), 1, figsize=(WIDTH, h), squeeze=False,
                             gridspec_kw={"height_ratios": rows_per_panel})
    return fig, list(axes[:, 0])


def fig_position(data, out):
    panels = []  # task, title, positions, {source: [(delta, ci)]}
    for t, d in data.items():
        cmp3 = d["exp3_position_comparison"]
        if t == "audio":
            pos = POSITIONS[t]
            panels.append((t, f"Audio, multi-sentence queries (n = {cmp3['n_multi_sentence']})", pos,
                           {s: [cmp3[s]["multi_sentence"][c] for c in pos] for s in FUSIONS[t]}))
        pos = ["prefix", "suffix"]
        panels.append((t, f"{t.capitalize()}, all queries (n = {d['exp3']['prefix']['n']})", pos,
                       {s: [d["exp3"][c]["sources"][s] for c in pos] for s in FUSIONS[t]}))
    fig, axes = stacked([len(p[2]) for p in panels])
    for ax, (t, title, pos, pts) in zip(axes, panels):
        forest(ax, [c.capitalize() for c in pos],
               [(*STYLE[s], [(x["delta"], x["ci95"]) for x in v]) for s, v in pts.items()])
        ax.set_title(title)
        ax.set_xlabel(f"Δ {data[t]['metric']} vs. clean baseline (95% CI)")
    audio = [ax for ax, p in zip(axes, panels) if p[0] == "audio"]
    for ax in audio[1:]:
        ax.sharex(audio[0])
    if audio:
        audio[0].autoscale(axis="x")
        audio[0].set_xlabel("")  # same scale as the panel below
    fusion_legend(fig, data)
    save(fig, out, "fig_exp3_position")


def fig_intensity(data, out):
    k = len(data)
    fig, axes = plt.subplots(2, k, figsize=(WIDTH, 3.5), sharex=True, squeeze=False)
    x = [int(r) for r in RATES]
    for j, (t, d) in enumerate(data.items()):
        top, bot = axes[:, j]
        src = {s: [d["exp4"][r]["sources"][s] for r in RATES] for s in FUSIONS[t]}
        for i, (s, v) in enumerate(src.items()):
            color, marker = STYLE[s]
            top.axhline(d["baseline"][s]["score"], color=color, lw=1, ls=(0, (5, 3)), zorder=2)
            top.plot(x, [e["score"] for e in v], color=color, marker=marker, ms=5.5, mec="white", mew=0.8, lw=1.5, zorder=3)
            xs = [a + (i - (len(src) - 1) / 2) * 9 for a in x]
            bot.plot(xs, [e["delta"] for e in v], color=color, lw=0.8, alpha=0.5, zorder=2)
            for a, e in zip(xs, v):
                interval(bot, a, e["delta"], e["ci95"], color, marker, horizontal=False)
        bot.axhline(0, color=INK2, lw=0.9, zorder=1.5)
        top.set_title(f"{t.capitalize()} (n = {d['exp4']['0']['n']})")
        top.set_ylabel(d["metric"])
        bot.set_ylabel(f"Δ {d['metric']} (95% CI)")
        bot.set_xticks(x, [str(a) for a in x])
        bot.set_xlim(-16, 216)
        for ax in (top, bot):
            ax.grid(axis="y")
            ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
    fig.supxlabel("Added noise (% of clean query words); dashed: clean baseline", fontsize=7.5, color=INK2)
    fusion_legend(fig, data)
    save(fig, out, "fig_exp4_intensity")


def fig_overlap(data, out):
    panels = []  # task, title, groups of (row label, {source: stats})
    for t, d in data.items():
        cmp3, title = d["exp3_position_comparison"], f"{t.capitalize()} (n = {d['n_queries']})"
        everyone = [(c, d["exp3"][c]["sources"]) for c in ["prefix", "suffix"]]
        if t == "audio":  # the three positions are comparable only on the same queries
            k = cmp3["n_multi_sentence"]
            groups = [[(f"Exp. 3, n = {k}: {c}", {s: cmp3[s]["multi_sentence"][c] for s in FUSIONS[t]}) for c in POSITIONS[t]],
                      [(f"Exp. 3, all: {c}", e) for c, e in everyone]]
            title = f"Audio (all: n = {d['n_queries']}; multi-sentence: n = {k})"
        else:
            groups = [[(f"Exp. 3: {c}", e) for c, e in everyone]]
        groups.append([(f"Exp. 4: {r}% noise", d["exp4"][r]["sources"]) for r in RATES])
        panels.append((t, title, groups))
    fig, axes = stacked([sum(map(len, g)) for _, _, g in panels])
    for ax, (t, title, groups) in zip(axes, panels):
        rows = [r for g in groups for r in g]
        forest(ax, [l for l, _ in rows],
               [(*STYLE[s], [(e[s]["top10_overlap"], e[s]["top10_overlap_ci95"]) for _, e in rows])
                for s in FUSIONS[t]], zero=False, ms=2.8, caps=True)  # intervals are narrow: small markers, end caps
        end = 0
        for g in groups[:-1]:
            end += len(g)
            ax.axhline(end - 0.5, color=AXIS, lw=0.6)
        ax.set_xlim(0, 1.03)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(title)
    axes[-1].set_xlabel("Top-10 overlap with clean query (95% CI)")
    fusion_legend(fig, data)
    save(fig, out, "fig_top10_overlap")


def fig_per_source(data, out):
    panels = []
    for t, d in data.items():
        e200 = d["exp4"]["200"]["sources"]
        single = sorted((s for s in e200 if not s.startswith("fused")), key=lambda s: e200[s]["delta"])
        panels.append((t, single + FUSIONS[t], len(single)))  # largest loss at 200% first, fusions last
    fig, axes = stacked([len(p[1]) * 1.5 for p in panels])
    for ax, (t, src, n_single) in zip(axes, panels):
        d = data[t]
        forest(ax, [nice(s) for s in src],
               [(*NOISE[r], [(d["exp4"][r]["sources"][s]["delta"], d["exp4"][r]["sources"][s]["ci95"]) for s in src])
                for r in NOISE], dodge=0.54, ms=4.8)
        ax.axhline(n_single - 0.5, color=AXIS, lw=0.6)
        ax.set_title(f"{t.capitalize()} (n = {d['exp4']['200']['n']})")
        ax.set_xlabel(f"Δ {d['metric']} vs. own baseline (95% CI)")
    h = [Line2D([], [], color=c, marker=m, ms=5.5, mec="white", mew=0.8, lw=1.5, label=f"{r}%") for r, (c, m) in NOISE.items()]
    fig.legend(handles=h, loc="outside upper center", ncols=3, frameon=False, title="Added noise", title_fontsize=7.5)
    save(fig, out, "fig_exp4_per_source")


# ---------------------------------------------------------------------- tables
def num(v, signed=False):
    s = f"{abs(v):.3f}"
    if not signed or float(s) == 0:
        return s
    return ("$+$" if v > 0 else "$-$") + s


def delta(x):
    lo, hi = x["ci95"]
    m = num(x["delta"], True)
    if lo > 0 or hi < 0:  # decided on the unrounded interval
        m = r"\textbf{" + m.replace("$+$", r"$\mathbf{+}$").replace("$-$", r"$\mathbf{-}$") + "}"
    return f"{m} [{num(lo, True)}, {num(hi, True)}]"


def wtl(x):
    return f"{x['wins']}/{x['ties']}/{x['losses']}"


def pct(v):
    return f"{100 * v:.1f}\\%"


NOTE = (r"$\Delta$: mean paired change with 95\% bootstrap CI, bold if the CI excludes 0 "
        r"(no correction for multiple comparisons). ")


def write_table(out, name, caption, label, spec, header, groups):
    lines = ["% Generated by research/exp34/make_figures.py; do not edit. Needs \\usepackage{booktabs}.",
             r"\begin{table*}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(header) + r" \\"]
    for title, rows in groups:
        lines += [r"\midrule", rf"\multicolumn{{{len(header)}}}{{l}}{{\textit{{{title}}}}} \\"]
        lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    (out / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out / f"{name}.tex")


HEAD = [r"$n$", "Score", r"$\Delta$ [95\% CI]", "W/T/L", "Top-10 overlap", r"$>$74 tokens"]
NA = "--"


def ns(data):
    return ", ".join(f"{t} $n={d['n_queries']}$" for t, d in data.items())


def middle_note(data):
    if "video" not in data:
        return ""
    k = data["video"]["exp3_position_comparison"]["n_multi_sentence"]
    return f" The middle position is omitted for video: only {k} queries have more than one sentence."


def table_exp3(data, out):
    groups = []
    for t, d in data.items():
        cmp3 = d["exp3_position_comparison"]
        for s in FUSIONS[t]:
            head = f"{t.capitalize()}, {d['metric']}, {nice(s).lower().replace('ms-clap', 'MS-CLAP')}"
            if t == "audio":
                m, n = cmp3[s]["multi_sentence"], cmp3["n_multi_sentence"]
                rows = [["Clean baseline", str(n), num(m["baseline"]), NA, NA, NA, NA]]
                for c in POSITIONS[t]:
                    rows.append([c.capitalize(), str(n), num(m[c]["score"]), delta(m[c]), wtl(m[c]),
                                 num(m[c]["top10_overlap"]), pct(m[c][SHARE])])
                groups.append((head + ", multi-sentence queries", rows))
            rows = [["Clean baseline", str(d["n_queries"]), num(d["baseline"][s]["score"]), NA, NA, NA, pct(d["exp4"]["0"][SHARE])]]
            for c in ["prefix", "suffix"]:
                e = d["exp3"][c]
                x = e["sources"][s]
                rows.append([c.capitalize(), str(e["n"]), num(x["score"]), delta(x), wtl(x), num(x["top10_overlap"]), pct(e[SHARE])])
            groups.append((head + ", all queries", rows))
    note = NA + ": not applicable" + (" or, for the baseline token share, not computed on the subset" if "audio" in data else "") + "."
    write_table(out, "table_exp3", f"Exp.~3, position of a six-word distractor sentence ({ns(data)}). " + NOTE + note
                + middle_note(data), "tab:exp3", "lrrlccr", ["Position"] + HEAD, groups)


def table_exp4(data, out):
    groups = []
    for t, d in data.items():
        for s in FUSIONS[t]:
            rows = []
            for r in RATES:
                e = d["exp4"][r]
                x, z = e["sources"][s], r == "0"
                rows.append([r"0\% (baseline)" if z else rf"{r}\%", str(e["n"]), num(x["score"]), NA if z else delta(x),
                             NA if z else wtl(x), num(x["top10_overlap"]), pct(e[SHARE])])
            groups.append((f"{t.capitalize()}, {d['metric']}, {nice(s).lower().replace('ms-clap', 'MS-CLAP')}", rows))
    write_table(out, "table_exp4", f"Exp.~4, amount of appended noise in \\% of the clean query's words ({ns(data)}). "
                + NOTE + r"$>$74 tokens: share of queries above 74 GPT-2 tokens, the usable text length of MS-CLAP (audio).",
                "tab:exp4", "lrrlccr", ["Noise"] + HEAD, groups)


def table_pairwise(data, out):
    groups = []
    for t, d in data.items():
        cmp3 = d["exp3_position_comparison"]
        for s in FUSIONS[t]:
            x = cmp3[s]["prefix_minus_suffix_all"]
            rows = [["Prefix $-$ suffix", "all", str(d["n_queries"]), delta(x), wtl(x)]]
            if t == "audio":
                for a, b in [("prefix", "suffix"), ("prefix", "middle"), ("middle", "suffix")]:
                    x = cmp3[s]["multi_sentence"][f"{a}_minus_{b}"]
                    rows.append([f"{a.capitalize()} $-$ {b}", "multi-sentence", str(cmp3["n_multi_sentence"]), delta(x), wtl(x)])
            groups.append((f"{t.capitalize()}, {d['metric']}, {nice(s).lower().replace('ms-clap', 'MS-CLAP')}", rows))
    write_table(out, "table_exp3_pairwise", f"Exp.~3, paired comparison of distractor positions ({ns(data)}). " + NOTE
                + "Positive values favour the first position." + middle_note(data), "tab:exp3-pairwise", "llrlc",
                ["Comparison", "Queries", r"$n$", r"$\Delta$ [95\% CI]", "W/T/L"], groups)


def main():
    res = Path(__file__).resolve().parent.parent / "results"
    ap = argparse.ArgumentParser(description="Figures and LaTeX tables for Exp. 3 and Exp. 4.")
    ap.add_argument("--results", type=Path, default=res, help="folder with exp34_{audio,video}.json")
    ap.add_argument("--out", type=Path, default=res / "figures")
    a = ap.parse_args()
    data = load(a.results)
    print("tasks:", ", ".join(data))
    a.out.mkdir(parents=True, exist_ok=True)
    for f in [fig_position, fig_intensity, fig_overlap, fig_per_source, table_exp3, table_exp4, table_pairwise]:
        f(data, a.out)


if __name__ == "__main__":
    main()
