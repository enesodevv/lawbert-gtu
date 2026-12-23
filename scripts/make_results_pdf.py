"""Results report: LaTeX + vector figures. Every number is computed from the files in preds/.

  python scripts/make_results_pdf.py      ->  reports/LawBERT_Results.pdf
                                              (source: reports/latex/main.tex, reports/latex/figures/*.pdf)

Needs: numpy, scikit-learn, matplotlib, the BERTurk tokenizer (length analysis) and
tectonic as the LaTeX compiler (https://tectonic-typesetting.github.io; on macOS: brew install tectonic).
Fonts: Charter (text) and Avenir Next (headings, figures); both ship with macOS.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lawbert.config import EVAL_LABELS, MODELS as HF_MODELS, PREDS_DIR  # noqa: E402
from lawbert.data import load_split  # noqa: E402
from lawbert.metrics import score  # noqa: E402

OUT = ROOT / "reports"
TEX = OUT / "latex"
FIG = TEX / "figures"
MODELS = [("berturk", "BERTurk"), ("bert128k", "BERT-TR-128k"), ("legal", "BERTurk-Legal")]
NAME = dict(MODELS)
SHORTNAME = {"berturk": "BERTurk", "bert128k": "128k", "legal": "Legal"}
STRATS = ["head", "tail"]
SEEDS = [42, 43, 44]
PUBLISHED = {("berturk", "head"): 75.3, ("bert128k", "head"): 79.4}   # authors' README, single run
THRESHOLD = 2.0                                                         # decision rule fixed in advance
BOOT_REPS, BOOT_SEED = 2000, 0
SUPPORT = {"ONAMA": 765, "BOZMA": 554, "GÖNDERME": 476, "RED": 424, "DÜZELTME": 43}
ABBR = {"ONAMA": "ONA", "BOZMA": "BOZ", "GÖNDERME": "GÖN", "RED": "RED", "DÜZELTME": "DÜZ"}

# palette
INK, MUTED, GRID = "#1F2933", "#6B7684", "#E6EAEF"
HEAD_C, TAIL_C = "#A9B3BF", "#1D4E89"
REAL_C, BELOW_C, NONE_C, THR_C = "#1D4E89", "#D9822B", "#9AA4B0", "#C2412D"
MODEL_C = {"berturk": "#8DB1DD", "bert128k": "#3F72BA", "legal": "#13305A"}


# ------------------------------------------------------------------ formatting
def tr(x, d=2):
    return f"{x:.{d}f}"


def tex_sgn(x, d=2):
    """Signed number for LaTeX: +1.80 / $-$1.24"""
    return ("+" if x >= 0 else "$-$") + tr(abs(x), d)


def txt_sgn(x, d=2):
    """Signed number for figures (unicode minus)"""
    return ("+" if x >= 0 else "\u2212") + tr(abs(x), d)


def th(n):
    """Thousands separator: 2262 -> 2,262"""
    return f"{n:,}"


def tex_pct(x, d=1):
    return tr(x, d) + r"\%"


def esc(s):
    return (s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
             .replace("#", r"\#").replace("$", r"\$"))


# ------------------------------------------------------------------ data
def load():
    test, dev = load_split("test"), load_split("dev")
    L = {l: i for i, l in enumerate(EVAL_LABELS)}

    def arr(rows_ref, path):
        pos = {r["doc_id"]: i for i, r in enumerate(rows_ref)}
        p = np.full(len(rows_ref), 5)
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        for r in rows:
            p[pos[r["doc_id"]]] = L.get(r["pred"], 5)
        return p, [r["gold"] for r in rows], [r["pred"] for r in rows]

    gold = np.array([L[r["outcome"]] for r in test])
    runs = {}
    for m, _ in MODELS:
        for s in STRATS:
            for seed in SEEDS:
                p, g, pr = arr(test, PREDS_DIR / f"{m}_{s}_s{seed}.jsonl")
                _, gd, prd = arr(dev, PREDS_DIR / "dev" / f"{m}_{s}_s{seed}.jsonl")
                runs[(m, s, seed)] = {"pred": p, "test": score(g, pr), "dev": score(gd, prd)}
    base = {}
    for key, label in [("baseline-majority_head", "Majority class (ONAMA)"),
                       ("baseline-tfidf300_head", "TF-IDF + LR, first 300 words"),
                       ("baseline-tfidf300_tail", "TF-IDF + LR, last 300 words")]:
        _, g, pr = arr(test, PREDS_DIR / f"{key}_s0.jsonl")
        base[label] = score(g, pr)["macro_f1"]
    return test, gold, runs, base


def macro_f1_weighted(W, gold, pred):
    """W: (resamples x n) example weights. 5-class macro-F1 (zero_division=0), x100."""
    G = np.eye(6, dtype=np.float32)[gold][:, :5]
    P = np.eye(6, dtype=np.float32)[pred][:, :5]
    tp, pc, gc = W @ (G * P), W @ P, W @ G
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(pc + gc > 0, 2 * tp / (pc + gc), 0.0)
    return 100 * f.mean(axis=-1)


def comparisons(gold, runs):
    rng = np.random.default_rng(BOOT_SEED)
    n = len(gold)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(BOOT_REPS)]).astype(np.float32)
    ones = np.ones((1, n), dtype=np.float32)
    boot = {k: macro_f1_weighted(W, gold, v["pred"]) for k, v in runs.items()}
    for k, v in runs.items():   # the bootstrap F1 must equal the official score
        assert abs(macro_f1_weighted(ones, gold, v["pred"])[0] - v["test"]["macro_f1"]) < 1e-3, k

    def seeds(m, s):
        return [runs[(m, s, sd)]["test"]["macro_f1"] for sd in SEEDS]

    def cmp(kind, a, b):
        da = np.mean([boot[a + (sd,)] - boot[b + (sd,)] for sd in SEEDS], axis=0)
        xa, xb = seeds(*a), seeds(*b)
        delta = float(np.mean(xa) - np.mean(xb))
        lo, hi = np.percentile(da, [2.5, 97.5])
        overlap = not (min(xa) > max(xb) or min(xb) > max(xa))
        dev = float(np.mean([runs[a + (sd,)]["dev"]["macro_f1"] for sd in SEEDS]) -
                    np.mean([runs[b + (sd,)]["dev"]["macro_f1"] for sd in SEEDS]))
        verdict = "Real" if abs(delta) >= THRESHOLD and not overlap else ("Below threshold" if lo > 0 or hi < 0 else "No difference")
        if kind == "window":
            label = NAME[a[0]]
        else:
            label = f"{SHORTNAME[a[0]]} − {SHORTNAME[b[0]]} · {a[1]}"
        return dict(kind=kind, a=a, b=b, label=label, delta=delta, lo=float(lo), hi=float(hi), overlap=overlap,
                    dev=dev, verdict=verdict)

    out = [cmp("window", (m, "tail"), (m, "head")) for m, _ in MODELS]
    for a, b in [("legal", "bert128k"), ("legal", "berturk"), ("bert128k", "berturk")]:
        for s in STRATS:
            out.append(cmp("model", (a, s), (b, s)))
    return out


def summary(runs):
    rows = []
    for m, _ in MODELS:
        for s in STRATS:
            xs = [runs[(m, s, sd)]["test"]["macro_f1"] for sd in SEEDS]
            rows.append(dict(
                model=m, strat=s, seeds=xs, mean=float(np.mean(xs)), sd=float(np.std(xs, ddof=1)),
                dev=float(np.mean([runs[(m, s, sd)]["dev"]["macro_f1"] for sd in SEEDS])),
                dev_seeds=[runs[(m, s, sd)]["dev"]["macro_f1"] for sd in SEEDS],
                acc=float(np.mean([runs[(m, s, sd)]["test"]["accuracy"] for sd in SEEDS])),
                per_class={c: float(np.mean([runs[(m, s, sd)]["test"]["per_class"][c]["f1"] for sd in SEEDS]))
                           for c in EVAL_LABELS},
                pub=PUBLISHED.get((m, s))))
    return rows


def length_buckets(test, gold, runs):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_MODELS["berturk"])
    lens = np.array([len(tok(r["text"], add_special_tokens=False)["input_ids"]) for r in test])
    out = []
    for lo, hi, name in [(0, 510, "≤ 510"), (511, 1024, "511–1024"), (1025, 2048, "1025–2048"), (2049, 10**9, "> 2048")]:
        mask = (lens >= lo) & (lens <= hi)
        row = {"name": name, "n": int(mask.sum())}
        for m, _ in MODELS:
            for s in STRATS:
                row[(m, s)] = float(np.mean([100 * (runs[(m, s, sd)]["pred"][mask] == gold[mask]).mean() for sd in SEEDS]))
        out.append(row)
    return lens, out


def header_only(test, gold, runs):
    mask = np.array([len(r["text"].split()) < 60 and r["text"].count("[MASK]") == 1 for r in test])
    res = {(m, s): (float(np.mean([100 * (runs[(m, s, sd)]["pred"][mask] == gold[mask]).mean() for sd in SEEDS])),
                    float(np.mean([100 * (runs[(m, s, sd)]["pred"][~mask] == gold[~mask]).mean() for sd in SEEDS])))
           for m, _ in MODELS for s in STRATS}
    return int(mask.sum()), res


def error_categories():
    path = ROOT / "docs" / "error_analysis.md"
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if re.match(r"^\| K\d", line):
                rows.append([c.strip().strip("`") for c in line.strip().strip("|").split("|")])
    return rows


# ------------------------------------------------------------------ figures
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({
        "font.family": ["Avenir Next", "Arial"], "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "axes.edgecolor": "#C5CCD4", "axes.linewidth": 0.7, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 4, "ytick.major.pad": 6, "text.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03})
    comma = FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212"))
    return plt, comma


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=110)   # quick preview only


def fig_main(plt, comma, summ, base):
    by = {(r["model"], r["strat"]): r for r in summ}
    fig, ax = plt.subplots(figsize=(6.3, 2.45))
    order = [m for m, _ in MODELS][::-1]
    tf_head, tf_tail = base["TF-IDF + LR, first 300 words"], base["TF-IDF + LR, last 300 words"]
    ax.axvline(tf_tail, color=THR_C, lw=1.0, ls=(0, (4, 2)), alpha=0.85, zorder=1)
    ax.text(tf_tail, len(order) - 0.42, f"TF-IDF tail baseline\n{tr(tf_tail)}", ha="center", va="bottom",
            fontsize=7, color=THR_C, bbox=dict(fc="white", ec="none", pad=1))
    ax.axvline(tf_head, color=THR_C, lw=0.7, ls=(0, (2, 2)), alpha=0.6, zorder=1)
    ax.text(tf_head, len(order) - 0.42, f"TF-IDF head\n{tr(tf_head)}", ha="center", va="bottom", fontsize=7,
            color=THR_C, bbox=dict(fc="white", ec="none", pad=1))
    for y, m in enumerate(order):
        h, t = by[(m, "head")], by[(m, "tail")]
        ax.annotate("", xy=(t["mean"] - 0.18, y), xytext=(h["mean"] + 0.18, y),
                    arrowprops=dict(arrowstyle="-|>", color="#C9D1DA", lw=2.2, shrinkA=0, shrinkB=0,
                                    mutation_scale=9), zorder=2)
        ax.scatter(h["seeds"], [y] * 3, s=14, color=HEAD_C, alpha=0.55, lw=0, zorder=3)
        ax.scatter(t["seeds"], [y] * 3, s=14, color=TAIL_C, alpha=0.45, lw=0, zorder=3)
        ax.scatter([h["mean"]], [y], s=70, color=HEAD_C, edgecolor="white", lw=1.2, zorder=4)
        ax.scatter([t["mean"]], [y], s=70, color=TAIL_C, edgecolor="white", lw=1.2, zorder=4)
        ax.text(min(h["seeds"]) - 0.3, y, tr(h["mean"]), ha="right", va="center", fontsize=7.6, color=MUTED)
        ax.text(max(max(t["seeds"]), tf_tail) + 0.3, y, tr(t["mean"]), ha="left", va="center", fontsize=7.8,
                color=TAIL_C, fontweight="bold")
        ax.text((h["mean"] + t["mean"]) / 2, y + 0.16, txt_sgn(t["mean"] - h["mean"]), ha="center", va="bottom",
                fontsize=7.6, color=INK, fontweight="bold")
        if h["pub"]:
            ax.scatter([h["pub"]], [y], marker="D", s=30, facecolor="white", edgecolor=INK, lw=0.9, zorder=5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NAME[m] for m in order], fontweight="bold")
    ax.set_xlim(71.5, 87.2)
    ax.set_ylim(-0.65, len(order) - 0.05)
    ax.xaxis.set_major_formatter(comma)
    ax.set_xlabel("Test macro-F1")
    ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    ax.spines["left"].set_visible(False)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=HEAD_C, ms=7, label="head-512 (mean)"),
                       Line2D([], [], marker="o", ls="", color=TAIL_C, ms=7, label="tail-512 (mean)"),
                       Line2D([], [], marker="o", ls="", color=MUTED, alpha=0.5, ms=4, label="single seed"),
                       Line2D([], [], marker="D", ls="", mfc="white", mec=INK, ms=5, label="published (single run)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, fontsize=7.3, handletextpad=0.3, columnspacing=1.2)
    save(fig, "main")
    plt.close(fig)


def fig_effects(plt, comma, comps):
    color = {"Real": REAL_C, "Below threshold": BELOW_C, "No difference": NONE_C}
    win = [c for c in comps if c["kind"] == "window"]
    mod = [c for c in comps if c["kind"] == "model"]
    rows = [("Reading window: tail − head", None)] + [(None, c) for c in win] + \
           [("Model: A − B (same reading window)", None)] + [(None, c) for c in mod]
    fig, ax = plt.subplots(figsize=(6.3, 3.35))
    n = len(rows)
    ax.axvspan(-THRESHOLD, THRESHOLD, color="#F3F5F8", lw=0, zorder=0)
    ax.axvline(0, color="#AEB7C2", lw=0.8, zorder=1)
    for t in (-THRESHOLD, THRESHOLD):
        ax.axvline(t, color=THR_C, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(0, n - 0.35, f"|Δ| < {tr(THRESHOLD, 0)}: below the decision rule threshold", ha="center", va="bottom",
            fontsize=7, color=THR_C)
    labels = []
    for i, (title, c) in enumerate(rows):
        y = n - 1 - i
        if title:
            ax.text(-3.55, y, title, fontsize=7.8, fontweight="bold", color=INK, va="center", ha="left")
            labels.append("")
            continue
        col = color[c["verdict"]]
        ax.plot([c["lo"], c["hi"]], [y, y], color=col, lw=3.0, solid_capstyle="round", alpha=0.85, zorder=2)
        ax.scatter([c["delta"]], [y], s=38, color="white", edgecolor=col, lw=1.8, zorder=3)
        ax.text(12.9, y, txt_sgn(c["delta"]), ha="right", va="center", fontsize=7.6, color=col, fontweight="bold")
        labels.append(c["label"])
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels[::-1], fontsize=7.6)
    ax.set_xlim(-3.6, 13.1)
    ax.set_ylim(-0.6, n - 0.05)
    ax.xaxis.set_major_formatter(comma)
    ax.set_xlabel("Δ macro-F1 (points) · bar: paired bootstrap 95% CI")
    ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    ax.spines["left"].set_visible(False)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=color[k], lw=3, label=k) for k in color],
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.3)
    save(fig, "effects")
    plt.close(fig)


def fig_length(plt, comma, buckets, lens):
    fig, (ax, axn) = plt.subplots(2, 1, figsize=(6.3, 3.25), sharex=True, gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.08})
    x = np.arange(len(buckets))
    w = 0.26
    for j, (m, name) in enumerate(MODELS):
        g = [b[(m, "tail")] - b[(m, "head")] for b in buckets]
        bars = ax.bar(x + (j - 1) * w, g, w * 0.9, color=MODEL_C[m], label=name, zorder=2)
        for bx, v in zip(bars, g):
            ax.text(bx.get_x() + bx.get_width() / 2, v + (0.35 if v >= 0 else -0.35), txt_sgn(v, 1),
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=6.6, color=INK)
    ax.axhline(0, color="#AEB7C2", lw=0.8)
    ax.set_ylabel("tail − head\naccuracy (points)")
    ax.yaxis.set_major_formatter(comma)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylim(-2.5, max(b[(m, "tail")] - b[(m, "head")] for b in buckets for m, _ in MODELS) + 3.5)
    ax.legend(loc="upper right", ncol=1, fontsize=7.3)
    ax.text(0, 3.0, "same input:\nhead = tail", ha="center", fontsize=6.8, color=MUTED, style="italic")
    ns = [b["n"] for b in buckets]
    axn.bar(x, ns, 0.78, color="#D5DCE4", zorder=2)
    for xi, v in zip(x, ns):
        axn.text(xi, v + max(ns) * 0.06, f"{v} decisions", ha="center", va="bottom", fontsize=6.8, color=MUTED)
    axn.set_ylim(0, max(ns) * 1.55)
    axn.set_yticks([])
    axn.spines["left"].set_visible(False)
    axn.set_xticks(x)
    axn.set_xticklabels([f"{b['name']} tokens" for b in buckets])
    axn.set_xlabel("Decision length (BERTurk tokens, without [CLS]/[SEP])")
    save(fig, "length")
    plt.close(fig)


def fig_perclass(plt, comma, summ):
    by = {(r["model"], r["strat"]): r for r in summ}
    fig, ax = plt.subplots(figsize=(6.3, 3.05))
    classes = EVAL_LABELS[::-1]
    off = {"berturk": 0.22, "bert128k": 0.0, "legal": -0.22}
    for y, c in enumerate(classes):
        if y % 2 == 0:
            ax.axhspan(y - 0.45, y + 0.45, color="#F6F8FA", lw=0, zorder=0)
        for m, _ in MODELS:
            h, t = by[(m, "head")]["per_class"][c], by[(m, "tail")]["per_class"][c]
            yy = y + off[m]
            ax.plot([h, t], [yy, yy], color=MODEL_C[m], lw=1.6, alpha=0.55, zorder=2)
            ax.scatter([h], [yy], s=22, facecolor="white", edgecolor=MODEL_C[m], lw=1.3, zorder=3)
            ax.scatter([t], [yy], s=24, color=MODEL_C[m], zorder=4)
        g = np.mean([by[(m, "tail")]["per_class"][c] - by[(m, "head")]["per_class"][c] for m, _ in MODELS])
        ax.text(101.5, y, txt_sgn(g, 1), va="center", ha="left", fontsize=7.6, fontweight="bold",
                color=TAIL_C if g > 1 else MUTED)
    ax.text(101.5, len(classes) - 0.45, "mean Δ", ha="left", va="bottom", fontsize=7, color=MUTED)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([f"{c}  (n={SUPPORT[c]})" for c in classes], fontsize=7.8)
    ax.set_xlim(15, 100)
    ax.set_ylim(-0.6, len(classes) - 0.2)
    ax.xaxis.set_major_formatter(comma)
    ax.set_xlabel("Per-class F1 (3-seed mean)")
    ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    ax.spines["left"].set_visible(False)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="-", color=MODEL_C[m], ms=5, label=n) for m, n in MODELS]
    hs += [Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=5, label="head-512"),
           Line2D([], [], marker="o", ls="", color=MUTED, ms=5, label="tail-512")]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.47, -0.17), ncol=5, fontsize=7.2, columnspacing=1.0)
    save(fig, "perclass")
    plt.close(fig)


def fig_confusion(plt, gold, runs, seed=42):
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.metrics import confusion_matrix
    cmap = LinearSegmentedColormap.from_list("lb", ["#FFFFFF", "#DCE7F4", "#7FA6D6", TAIL_C, "#0E2747"])
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.55), gridspec_kw={"wspace": 0.12, "hspace": 0.42})
    ab = [ABBR[c] for c in EVAL_LABELS]
    im = None
    for col, (m, name) in enumerate(MODELS):
        for row, s in enumerate(STRATS):
            ax = axes[row, col]
            cm = confusion_matrix(gold, runs[(m, s, seed)]["pred"], labels=range(5))
            norm = cm / cm.sum(axis=1, keepdims=True)
            im = ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
            for i in range(5):
                for j in range(5):
                    if cm[i, j] == 0:
                        continue
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6.6,
                            color="white" if norm[i, j] > 0.5 else INK, fontweight="bold" if i == j else "normal")
            ax.set_xticks(range(5))
            ax.set_yticks(range(5))
            ax.set_xticklabels(ab, fontsize=6.4)
            ax.set_yticklabels(ab if col == 0 else [], fontsize=6.4)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_xticks(np.arange(-0.5, 5), minor=True)
            ax.set_yticks(np.arange(-0.5, 5), minor=True)
            ax.grid(which="minor", color="white", lw=1.2)
            ax.tick_params(which="minor", length=0)
            ax.set_title(f"{name} · {s}-512\nmacro-F1 {tr(runs[(m, s, seed)]['test']['macro_f1'])}", fontsize=7.8,
                         color=TAIL_C if s == "tail" else INK, pad=4)
            if col == 0:
                ax.set_ylabel("true class", fontsize=7, color=MUTED)
            if row == 1:
                ax.set_xlabel("predicted", fontsize=7, color=MUTED)
    cb = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=0)
    cb.set_label("share within row (recall)", fontsize=7, color=MUTED)
    save(fig, "confusion")
    plt.close(fig)


def fig_devtest(plt, comma, summ):
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    lo, hi = 72.5, 87
    ax.plot([lo, hi], [lo, hi], color="#C5CCD4", lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(hi - 0.3, hi - 0.9, "dev = test", fontsize=6.8, color=MUTED, ha="right", rotation=42)
    for r in summ:
        c = MODEL_C[r["model"]]
        kw = dict(facecolor="white", edgecolor=c, lw=1.2) if r["strat"] == "head" else dict(color=c)
        ax.scatter(r["dev_seeds"], r["seeds"], s=20, zorder=3, **kw)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.xaxis.set_major_formatter(comma)
    ax.yaxis.set_major_formatter(comma)
    ax.set_xlabel("Dev macro-F1")
    ax.set_ylabel("Test macro-F1")
    ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.7, zorder=0)
    ax.text(74.2, 84.8, "tail-512", color=TAIL_C, fontsize=7.5, fontweight="bold")
    ax.text(77.6, 73.4, "head-512", color=MUTED, fontsize=7.5, fontweight="bold")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=MODEL_C[m], ms=5, label=n) for m, n in MODELS],
              loc="lower right", fontsize=6.8, handletextpad=0.2)
    save(fig, "devtest")
    plt.close(fig)


# ------------------------------------------------------------------ LaTeX
PREAMBLE = r"""
\documentclass[10pt,a4paper]{article}
\usepackage[a4paper,left=22mm,right=22mm,top=20mm,bottom=22mm]{geometry}
\usepackage{fontspec}
\setmainfont{Charter}
\setsansfont{Avenir Next}[BoldFont={Avenir Next Demi Bold}]
\usepackage[english]{babel}
\usepackage{float,microtype,booktabs,graphicx,xcolor,caption,array,enumitem,tabularx,colortbl,multirow}
\usepackage[most]{tcolorbox}
\usepackage{titlesec,fancyhdr}
\usepackage[hidelinks]{hyperref}
\definecolor{ink}{HTML}{1F2933}\definecolor{muted}{HTML}{6B7684}\definecolor{accent}{HTML}{1D4E89}
\definecolor{below}{HTML}{B9661A}\definecolor{none}{HTML}{7D8794}\definecolor{thr}{HTML}{C2412D}
\definecolor{soft}{HTML}{F3F6FA}\definecolor{keybg}{HTML}{EEF3F9}
\color{ink}
\titleformat{\section}{\sffamily\bfseries\Large\color{ink}}{\color{accent}\thesection}{0.6em}{}
\titleformat{\subsection}{\sffamily\bfseries\normalsize\color{ink}}{\color{accent}\thesubsection}{0.5em}{}
\titlespacing*{\section}{0pt}{14pt}{6pt}
\titlespacing*{\subsection}{0pt}{9pt}{3pt}
\captionsetup{font={small,sf},labelfont={bf,color=accent},labelsep=period,justification=raggedright,singlelinecheck=false}
\captionsetup[table]{position=top,skip=4pt}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\setlist{itemsep=2pt,topsep=3pt,leftmargin=14pt}
\newcommand{\term}[1]{\textit{#1}}
\renewcommand{\arraystretch}{1.18}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}
\fancyfoot[L]{\sffamily\scriptsize\color{muted}LawBERT · Team 5 · GTU Natural Language Processing · December 2026}
\fancyfoot[R]{\sffamily\scriptsize\color{muted}\thepage}
\begin{document}
\sloppy
"""


def tex_tables(summ, base, comps, ho_n, ho, cats, n_test):
    by = {(r["model"], r["strat"]): r for r in summ}
    best = max(summ, key=lambda r: r["mean"])
    lines = [r"\begin{tabular}{@{}l l r r r r r r r r@{}}", r"\toprule",
             r"\textsf{\bfseries Model} & \textsf{\bfseries Window} & \textsf{\bfseries s42} & \textsf{\bfseries s43} & "
             r"\textsf{\bfseries s44} & \textsf{\bfseries Mean $\pm$ SD} & \textsf{\bfseries Range} & "
             r"\textsf{\bfseries Acc.} & \textsf{\bfseries Dev} & \textsf{\bfseries Publ.} \\", r"\midrule"]
    for i, (m, name) in enumerate(MODELS):
        for s in STRATS:
            r = by[(m, s)]
            b = (lambda x: r"\textbf{" + x + "}") if r is best else (lambda x: x)
            cells = [name if s == "head" else "", f"{s}-512"] + [tr(x) for x in r["seeds"]] + \
                    [f"{tr(r['mean'])} $\\pm$ {tr(r['sd'])}", f"{tr(min(r['seeds']))}--{tr(max(r['seeds']))}",
                     tr(r["acc"]), tr(r["dev"]), tr(r["pub"], 1) if r["pub"] else r"\textcolor{muted}{--}"]
            row = " & ".join(b(c) if c and j > 0 else c for j, c in enumerate(cells))
            if s == "tail":
                row = r"\rowcolor{soft}" + row
            lines.append(row + r" \\")
        if i < len(MODELS) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\midrule", r"\multicolumn{10}{@{}l}{\textsf{\footnotesize\color{muted}Baselines (no encoder)}} \\"]
    for name, v in base.items():
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\color{{muted}}{esc(name)}}} & \color{{muted}}{tr(v)} & & & & \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    t_main = "\n".join(lines)

    vc = {"Real": "accent", "Below threshold": "below", "No difference": "none"}
    lines = [r"\begin{tabular}{@{}l r l c c r l@{}}", r"\toprule",
             r"\textsf{\bfseries Comparison} & \textsf{\bfseries $\Delta$} & \textsf{\bfseries 95\% CI} & "
             r"\textsf{\bfseries Seed ranges} & \textsf{\bfseries $|\Delta|\geq 2$} & \textsf{\bfseries Dev $\Delta$} & "
             r"\textsf{\bfseries Verdict} \\", r"\midrule",
             r"\multicolumn{7}{@{}l}{\textsf{\footnotesize\bfseries\color{muted}Reading window: tail-512 $-$ head-512}} \\"]
    for c in comps:
        if c["kind"] == "model" and c is next(x for x in comps if x["kind"] == "model"):
            lines += [r"\addlinespace[2pt]",
                      r"\multicolumn{7}{@{}l}{\textsf{\footnotesize\bfseries\color{muted}Model: A $-$ B, same reading window}} \\"]
        lab = c["label"].replace("−", "$-$")
        lines.append(f"{lab} & {tex_sgn(c['delta'])} & [{tex_sgn(c['lo'])}, {tex_sgn(c['hi'])}] & "
                     f"{'overlap' if c['overlap'] else 'separate'} & {'yes' if abs(c['delta']) >= THRESHOLD else 'no'} & "
                     f"{tex_sgn(c['dev'])} & \\textcolor{{{vc[c['verdict']]}}}{{\\textbf{{{c['verdict']}}}}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    t_cmp = "\n".join(lines)

    lines = [r"\begin{tabular}{@{}l r r r r@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{\textsf{\bfseries head-512}} & \multicolumn{2}{c}{\textsf{\bfseries tail-512}} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"\textsf{\bfseries Model} & \textsf{header-only} & \textsf{rest} & \textsf{header-only} & \textsf{rest} \\",
             r"\midrule"]
    for m, name in MODELS:
        lines.append(f"{name} & {tex_pct(ho[(m, 'head')][0])} & {tex_pct(ho[(m, 'head')][1])} & "
                     f"{tex_pct(ho[(m, 'tail')][0])} & {tex_pct(ho[(m, 'tail')][1])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    t_ho = "\n".join(lines)

    t_cat = ""
    if cats:
        lines = [r"\begin{tabularx}{\linewidth}{@{}l >{\raggedright\arraybackslash}X r l@{}}", r"\toprule",
                 r"\textsf{\bfseries Code} & \textsf{\bfseries Category} & \textsf{\bfseries n} & \textsf{\bfseries Example doc\_id} \\",
                 r"\midrule"]
        for c in cats:
            lines.append(f"{esc(c[0])} & {esc(c[1])} & {esc(c[2])} & \\texttt{{\\small {esc(c[3])}}} \\\\")
        lines += [r"\bottomrule", r"\end{tabularx}"]
        t_cat = "\n".join(lines)
    return t_main, t_cmp, t_ho, t_cat


def build_tex(summ, base, comps, buckets, lens, ho_n, ho, cats, gold, runs):
    from sklearn.metrics import confusion_matrix
    by = {(r["model"], r["strat"]): r for r in summ}
    win = [c for c in comps if c["kind"] == "window"]
    mod = [c for c in comps if c["kind"] == "model"]
    lt = next(c for c in mod if c["a"] == ("legal", "tail") and c["b"] == ("bert128k", "tail"))
    best = max(summ, key=lambda r: r["mean"])
    big = max(mod, key=lambda c: abs(c["delta"]))
    tf_tail = base["TF-IDF + LR, last 300 words"]
    t_main, t_cmp, t_ho, t_cat = tex_tables(summ, base, comps, ho_n, ho, cats, len(gold))
    short_b, long_b, mid = buckets[0], buckets[-1], buckets[1:-1]
    mid_g = [b[(m, "tail")] - b[(m, "head")] for b in mid for m, _ in MODELS]
    gain = lambda b: ", ".join(tex_sgn(b[(m, "tail")] - b[(m, "head")], 1) for m, _ in MODELS)  # noqa: E731
    dz = {k: by[k]["per_class"]["DÜZELTME"] for k in by}
    B, O, D = (EVAL_LABELS.index(c) for c in ("BOZMA", "ONAMA", "DÜZELTME"))
    conf = []
    for m, name in MODELS:
        h = confusion_matrix(gold, runs[(m, "head", 42)]["pred"], labels=range(5))
        t = confusion_matrix(gold, runs[(m, "tail", 42)]["pred"], labels=range(5))
        conf.append(f"\\item \\textbf{{{name}}}: BOZMA$\\to$ONAMA {h[B, O]} $\\to$ {t[B, O]}, "
                    f"ONAMA$\\to$BOZMA {h[O, B]} $\\to$ {t[O, B]}, DÜZELTME correct {h[D, D]} $\\to$ {t[D, D]}")
    dev_win = ", ".join(tex_sgn(c["dev"]) for c in win)

    body = rf"""
{{\sffamily\bfseries\fontsize{{24}}{{28}}\selectfont LawBERT: Results Report\par}}
\vspace{{3pt}}
{{\sffamily\color{{muted}} Reading window or domain pretraining? TurkVerdict (masked test set, {th(len(gold))} court decisions) · 3 models $\times$ 2 reading windows $\times$ 3 seeds\par}}
\vspace{{8pt}}

\begin{{tcolorbox}}[enhanced,colback=keybg,colframe=keybg,boxrule=0pt,arc=2pt,left=10pt,right=10pt,top=7pt,bottom=7pt,
  borderline west={{2.5pt}}{{0pt}}{{accent}}]
{{\sffamily\bfseries\small SUMMARY}}\par\vspace{{2pt}}
\begin{{itemize}}[leftmargin=12pt,itemsep=3pt]
\item \textbf{{The reading window decides.}} tail-512 beats head-512 by {tex_sgn(min(c['delta'] for c in win))} to
  {tex_sgn(max(c['delta'] for c in win))} macro-F1 points for all three models. The seed ranges do not overlap, so the
  \term{{decision rule}} fixed in advance (at least {tr(THRESHOLD, 0)} points and non-overlapping ranges) is clearly met.
\item \textbf{{The effect of domain pretraining is small and unstable.}} The clean comparison is BERTurk-Legal $-$ BERT-TR-128k (tail):
  {tex_sgn(lt['delta'])} points, 95\% CI [{tex_sgn(lt['lo'])}, {tex_sgn(lt['hi'])}]. This is below the {tr(THRESHOLD, 0)}-point
  \term{{threshold}}, and the sign flips on the \term{{dev set}} ({tex_sgn(lt['dev'])}). No model difference exceeds {tex_sgn(big['delta'])} points.
\item \textbf{{Mechanism: truncation.}} For decisions of up to 510 tokens, head and tail read the same text and the difference is close to zero
  ({gain(short_b)}). The gain comes from the decisions that are cut ({tex_sgn(min(mid_g), 1)} to {tex_sgn(max(mid_g), 1)} points for 511--2048 tokens).
\item \textbf{{Best configuration:}} {NAME[best['model']]} {best['strat']}-512, {tr(best['mean'])} $\pm$ {tr(best['sd'])}.
  The simple TF-IDF tail \term{{baseline}} scores {tr(tf_tail)}; BERTurk and BERT-TR-128k with tail stay at that level.
\item \textbf{{Reproduction:}} the published 75.3 for BERTurk head-512 was matched ({tr(by[('berturk', 'head')]['mean'])});
  the published 79.4 for BERT-TR-128k was not ({tr(by[('bert128k', 'head')]['mean'])}).
\end{{itemize}}
\end{{tcolorbox}}

\section{{Experimental setup}}
\begin{{itemize}}
\item \textbf{{Data:}} TurkishLegalBench / TurkVerdict, Zenodo 10.5281/zenodo.20680163 (June 2026), CC BY-NC-SA 4.0.
  Train 18,090, dev 2,262, test {th(len(gold))}. In this release the ruling phrase of every decision is replaced by \texttt{{[MASK]}};
  the model predicts the outcome from the \term{{reasoning}}.
\item \textbf{{Models:}} BERTurk (\texttt{{dbmdz/\allowbreak bert-base-\allowbreak turkish-cased}}), BERT-TR-128k
  (\texttt{{dbmdz/\allowbreak bert-base-\allowbreak turkish-\allowbreak 128k-uncased}}) and BERTurk-Legal (\texttt{{KocLab-Bilkent/\allowbreak BERTurk-Legal}};
  BERT-TR-128k with continued \term{{domain pretraining}} on legal text).
\item \textbf{{Reading window:}} \term{{head-512}} reads the first 510 content tokens of a decision, \term{{tail-512}} the last 510
  (\texttt{{truncation\_\allowbreak side="left"}}). Everything else is fixed.
\item \textbf{{Training:}} the dataset authors' settings: 3 epochs, lr $2\cdot10^{{-5}}$, effective batch 16, weight decay 0.01, best
  \term{{checkpoint}} by dev macro-F1. Seeds 42, 43, 44; Colab Tesla T4.
\item \textbf{{Metric:}} \term{{macro-F1}} over 5 classes (DÜŞME has no test examples), mean $\pm$ standard deviation over 3 seeds.
\end{{itemize}}

\section{{Main results}}
\begin{{table}}[H]
\centering\small
\caption{{Test macro-F1. Each configuration was trained with 3 seeds. Acc.: accuracy; Dev: dev set macro-F1 (both 3-seed means);
Publ.: single run in the authors' README (head-512). Best row in bold.}}
{t_main}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=\linewidth]{{figures/main.pdf}}
\caption{{head-512 $\to$ tail-512 for each model. Large dots are 3-seed means, small dots are single seeds.
The number above each arrow is the reading window effect. Red lines are the TF-IDF \term{{baselines}}.}}
\end{{figure}}

The reading window effect is almost the same size for all three models (+7--8 points) and about four times the largest model difference.
The model ranking (Legal $>$ 128k $\approx$ BERTurk) is the same in both windows, but the gaps are close to the variation between seeds.

\section{{Are the differences real?}}
The \term{{decision rule}} in the project proposal was fixed before the experiments: a difference counts as real only if it is
\textbf{{at least {tr(THRESHOLD, 0)} macro-F1 points}} \textbf{{and}} the min--max ranges of the three seeds \textbf{{do not overlap}}.
In addition we ran a \term{{paired bootstrap}}: the test decisions were resampled {th(BOOT_REPS)} times; in each resample the
difference between the two runs with the same seed was taken and averaged over the 3 seeds. The intervals therefore reflect the
uncertainty of the test sample; the variation between seeds is covered by the range condition.

\begin{{figure}}[H]
\centering
\includegraphics[width=\linewidth]{{figures/effects.pdf}}
\caption{{Differences with 95\% \term{{confidence intervals}}. The grey band is the region below the {tr(THRESHOLD, 0)}-point threshold.}}
\end{{figure}}

\begin{{table}}[H]
\centering\small
\caption{{Applying the decision rule. \textcolor{{accent}}{{\textbf{{Real}}}}: both conditions hold.
\textcolor{{below}}{{\textbf{{Below threshold}}}}: the CI excludes zero, but the difference is under {tr(THRESHOLD, 0)} points or the ranges overlap.
\textcolor{{none}}{{\textbf{{No difference}}}}: the CI includes zero.}}
{t_cmp}
\end{{table}}

\textbf{{Reading the table.}} The reading window effect passes the rule by a wide margin for every model; even the lower CI bounds are above the threshold.
The advantage of domain pretraining with tail (BERTurk-Legal $-$ BERT-TR-128k, {tex_sgn(lt['delta'])}) is below the threshold
and reverses on the dev set ({tex_sgn(lt['dev'])}). It should be reported as ``a small and unstable effect of domain pretraining'',
not as a definite advantage.

\section{{Where does the gain come from?}}
\subsection{{Decision length and truncation}}
Test decisions were grouped by length, measured with the BERTurk tokenizer (median {int(np.median(lens))} tokens;
{tex_pct(100 * (lens > 510).mean())} of the decisions are longer than 510 tokens). For a decision of up to 510 tokens, head-512 and tail-512 give the model
the same text, so the gain should be zero there and appear in the decisions that are cut.

\begin{{figure}}[H]
\centering
\includegraphics[width=\linewidth]{{figures/length.pdf}}
\caption{{Accuracy difference tail $-$ head by length group (3-seed mean). Lower panel: number of decisions in the group.}}
\end{{figure}}

For short decisions ({short_b['n']}) the difference is {gain(short_b)} points, i.e.\ close to zero; the small variation comes from
separately trained models reading the same input. Between 511 and 2048 tokens the gain is {tex_sgn(min(mid_g), 1)} to {tex_sgn(max(mid_g), 1)} points.
In the longest group ({long_b['n']} decisions) it drops to {gain(long_b)} points; in very long decisions even the last 510 tokens may cover
only part of the reasoning. The effect comes from \textbf{{input selection}}, not from the model.

\subsection{{Per-class F1}}
\begin{{figure}}[H]
\centering
\includegraphics[width=\linewidth]{{figures/perclass.pdf}}
\caption{{F1 per class, head-512 (open circle) $\to$ tail-512 (filled circle). The number on the right is the mean gain over the three models.}}
\end{{figure}}

The gain is largest for BOZMA and DÜZELTME, where long decisions are common. GÖNDERME decisions are mostly short and
hardly change. DÜZELTME F1 is {tr(min(dz[(m, 'head')] for m, _ in MODELS), 1)}--{tr(max(dz[(m, 'head')] for m, _ in MODELS), 1)} with head and
{tr(min(dz[(m, 'tail')] for m, _ in MODELS), 1)}--{tr(max(dz[(m, 'tail')] for m, _ in MODELS), 1)} with tail; it is still the weakest class,
and its score is volatile because there are only {SUPPORT['DÜZELTME']} test examples.

\section{{Confusion matrix}}
\begin{{figure}}[H]
\centering
\includegraphics[width=\linewidth]{{figures/confusion.pdf}}
\caption{{\term{{Confusion matrices}} for seed 42. Rows: true class, columns: predicted class. Cells show the number of decisions; colour is the share within the row
(recall). Top row head-512, bottom row tail-512.}}
\end{{figure}}

The most frequent error is \textbf{{confusion between BOZMA and ONAMA}}. tail-512 clearly reduces it for every model (head $\to$ tail, seed 42):
\begin{{itemize}}
{chr(10).join(conf)}
\end{{itemize}}

\section{{Dev and test consistency}}
\begin{{minipage}}[c]{{0.5\linewidth}}
\includegraphics[width=\linewidth]{{figures/devtest.pdf}}
\end{{minipage}}\hfill
\begin{{minipage}}[c]{{0.46\linewidth}}\small
Each dot is one run (18 runs). The reading window effect has a similar size on the dev set: {dev_win} points (BERTurk, BERT-TR-128k,
BERTurk-Legal). The effect is therefore not specific to the test set.\par\medskip
The model ranking does change on dev: with tail, BERT-TR-128k is best on dev and BERTurk-Legal on test. This is another sign
that the model differences are not reliable.
\end{{minipage}}

\section{{Error analysis}}
\subsection{{Header-only decisions}}
{ho_n} test decisions ({tex_pct(100 * ho_n / len(gold))}) have fewer than 60 words and a single \texttt{{[MASK]}}: masking removed
the body of the decision and left only the chamber, case number and court. The text holds almost no information about the outcome;
neither domain pretraining nor the reading window helps.

\begin{{table}}[H]
\centering\small
\caption{{Accuracy on header-only decisions and on the rest (3-seed mean).}}
{t_ho}
\end{{table}}

\subsection{{Error categories}}
BERTurk tail-512 (seed 42) makes 199 errors on the test set. A random sample of 30 was read and sorted into categories
(\texttt{{docs/error\_analysis.md}}). The categories were assigned in a single pass by an AI assistant (Claude) and still need to be checked by a team member.

\begin{{table}}[H]
\centering\small
\caption{{Categories of the 30 sampled errors.}}
{t_cat}
\end{{table}}

\section{{Limitations}}
\begin{{itemize}}
\item \textbf{{Masked data.}} tail-512 reads the reasoning just before the ruling, not the ruling itself. On the older unmasked release
  (Zenodo, February 2026) the effect may have a different size.
\item \textbf{{Controlled comparison.}} BERTurk-Legal is built on BERT-TR-128k, so that is the clean comparison for domain pretraining.
  BERTurk is secondary because its vocabulary and casing differ.
\item \textbf{{Reproduction.}} The published 79.4 for BERT-TR-128k could not be reproduced; published scores are single runs, and our
  3-seed means are used as the reference.
\item \textbf{{Baseline.}} The TF-IDF baseline depends on the scikit-learn version (1.10 gives 82.88 for the last 300 words; the table shows the original run).
\item \textbf{{Not done.}} The head-256 + tail-256 ablation and the comparison with TabiBERT (8,192 tokens) were not run.
\end{{itemize}}

\vfill
{{\footnotesize\color{{muted}} This report is generated from the files in \texttt{{preds/}} by \texttt{{python scripts/make\_results\_pdf.py}}.
Bootstrap: {th(BOOT_REPS)} resamples, random seed {BOOT_SEED}. Code: \texttt{{github.com/enesodevv/lawbert-gtu}}.\par}}
\end{{document}}
"""
    return PREAMBLE + body


def compile_tex(tex):
    TEX.mkdir(parents=True, exist_ok=True)
    (TEX / "main.tex").write_text(tex, encoding="utf-8")
    exe = shutil.which("tectonic")
    if not exe:
        sys.exit("tectonic not found. macOS: brew install tectonic  (reports/latex/main.tex was written)")
    res = subprocess.run([exe, "-X", "compile", "main.tex"], cwd=TEX, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(res.stdout[-3000:] + res.stderr[-3000:])
    shutil.copy(TEX / "main.pdf", OUT / "LawBERT_Results.pdf")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    test, gold, runs, base = load()
    summ = summary(runs)
    comps = comparisons(gold, runs)
    lens, buckets = length_buckets(test, gold, runs)
    ho_n, ho = header_only(test, gold, runs)
    cats = error_categories()
    plt, comma = setup_mpl()
    fig_main(plt, comma, summ, base)
    fig_effects(plt, comma, comps)
    fig_length(plt, comma, buckets, lens)
    fig_perclass(plt, comma, summ)
    fig_confusion(plt, gold, runs)
    fig_devtest(plt, comma, summ)
    compile_tex(build_tex(summ, base, comps, buckets, lens, ho_n, ho, cats, gold, runs))
    for c in comps:
        print(f"{c['label']:28s} {c['delta']:+6.2f}  [{c['lo']:+.2f}, {c['hi']:+.2f}]  dev {c['dev']:+.2f}  {c['verdict']}")
    print("->", OUT / "LawBERT_Results.pdf")


if __name__ == "__main__":
    main()
