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
    """Returns (results, best).

    results: list of dicts {"lambdas": tuple, "k": float, "pp": float}, one per pair tried
    best:    the dict with the lowest "pp"
    TODO: for each lambdas, for each k: pp = perplexity(val, make_lm2(counts, lambdas, k))
    Tip: print progress; on a big corpus each pair can take a while.
    """
    raise NotImplementedError("Person 3: grid_search")


def results_table(results) -> str:
    """A Markdown table for the report: one row per λ set, one column per k.

    TODO: rows = distinct lambdas, columns = distinct k, cells = pp with 3 decimals.
    """
    raise NotImplementedError("Person 3: results_table")


def plot_results(results, path: Path = config.RESULTS_DIR / "tuning.png"):
    """Optional (Extra): line chart, x = k (log scale), y = validation PP, one line per λ set.

    TODO: use matplotlib, save to `path`.
    """
    raise NotImplementedError("Person 3: plot_results (optional)")


# ---------------------------------------------------------------- ready-made (no TODO)
def save_best(best: dict, path: Path = config.MODELS_DIR / "best_params.json"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"lambdas": list(best["lambdas"]), "k": best["k"],
                                "val_pp": best["pp"]}, indent=2))


def load_best(path: Path = config.MODELS_DIR / "best_params.json"):
    d = json.loads(path.read_text())
    return tuple(d["lambdas"]), d["k"]
