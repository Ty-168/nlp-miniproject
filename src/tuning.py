"""
PERSON 3 (part 2): find the best λ's and k for LM2 on the VALIDATION set.

Try every (lambdas, k) pair, compute validation perplexity, keep the lowest.
Never use the test set here.
"""
import json
from pathlib import Path

from src import config
from src.counts import NGramCounts
from src.evaluate import perplexity      # written by person 4 (tests replace it with a fake)
from src.lm2_interp import make_lm2


def grid_search(val: list[list[str]], counts: NGramCounts,
                lambda_sets=config.LAMBDA_SETS, k_values=config.K_VALUES):
    """Evaluate every (lambdas, k) pair on `val` and return (results, best).

    results: list of dicts {"lambdas": tuple, "k": float, "pp": float}, one per pair tried
    best:    the dict with the lowest "pp"
    """
    lambda_sets = [tuple(l) for l in lambda_sets]
    k_values = [float(k) for k in k_values]
    if not lambda_sets or not k_values:
        raise ValueError("lambda_sets and k_values must be non-empty")

    results = []
    total = len(lambda_sets) * len(k_values)
    i = 0
    for lambdas in lambda_sets:
        for k in k_values:
            i += 1
            pp = perplexity(val, make_lm2(counts, lambdas, k))
            results.append({"lambdas": lambdas, "k": k, "pp": pp})
            print(f"[{i}/{total}] lambdas={lambdas}, k={k} -> val PP = {pp:.3f}")

    best = min(results, key=lambda r: r["pp"])
    return results, best


def results_table(results) -> str:
    """Format grid search results as a Markdown table: rows = λ sets, columns = k."""
    if not results:
        return ""

    lambda_list = list(dict.fromkeys(tuple(r["lambdas"]) for r in results))
    k_list = sorted({r["k"] for r in results})
    lookup = {(tuple(r["lambdas"]), r["k"]): r["pp"] for r in results}

    header = "| lambdas (λ1, λ2, λ3, λ4) | " + " | ".join(f"k={k}" for k in k_list) + " |"
    separator = "|---|" + "|".join("---:" for _ in k_list) + "|"
    rows = [header, separator]
    for lam in lambda_list:
        cells = [f"{lookup[(lam, k)]:.3f}" if (lam, k) in lookup else "—" for k in k_list]
        rows.append(f"| {lam} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def plot_results(results, path: Path = config.RESULTS_DIR / "tuning.png"):
    """Plot validation perplexity vs k (log scale) with one curve per λ set."""
    if not results:
        raise ValueError("results must be non-empty")

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 5))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    grouped: dict[tuple, list[tuple[float, float]]] = {}
    for r in results:
        lam = tuple(r["lambdas"])
        grouped.setdefault(lam, []).append((r["k"], r["pp"]))

    for lam, points in grouped.items():
        points.sort(key=lambda pt: pt[0])
        ks = [pt[0] for pt in points]
        pps = [pt[1] for pt in points]
        ax.plot(ks, pps, marker="o", label=f"λ={lam}")

    best = min(results, key=lambda r: r["pp"])
    ax.scatter([best["k"]], [best["pp"]], s=100, zorder=5,
               label=f"best (k={best['k']}, PP={best['pp']:.3f})")

    ax.set_xscale("log")
    ax.set_xlabel("k (log scale)")
    ax.set_ylabel("Validation Perplexity")
    ax.set_title("LM2 Validation Perplexity vs Add-k Smoothing")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# ---------------------------------------------------------------- ready-made (no TODO)
def save_best(best: dict, path: Path = config.MODELS_DIR / "best_params.json"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"lambdas": list(best["lambdas"]), "k": best["k"],
                                "val_pp": best["pp"]}, indent=2))


def load_best(path: Path = config.MODELS_DIR / "best_params.json"):
    d = json.loads(path.read_text())
    return tuple(d["lambdas"]), d["k"]
