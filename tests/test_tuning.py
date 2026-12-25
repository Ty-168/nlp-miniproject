"""Person 3: pytest tests/test_tuning.py -v

These tests replace perplexity() with a fake or local reference one, so they work before person 4 is done.
"""
import math

import pytest

from src import config
import src.tuning as tuning


def _reference_perplexity(data, prob_fn):
    """Independent perplexity helper matching the contract so tests don't depend on src/evaluate.py."""
    log_sum, m = 0.0, 0
    for sent in data:
        toks = [config.BOS] * (config.N - 1) + list(sent) + [config.EOS]
        for i in range(config.N - 1, len(toks)):
            p = prob_fn(toks[i], toks[i - config.N + 1:i])
            if p == 0:
                return math.inf
            log_sum += math.log(p)
            m += 1
    return math.exp(-log_sum / m)


def test_grid_search_tries_every_pair_and_picks_lowest(monkeypatch, toy_val, toy_counts):
    calls = []

    def fake_perplexity(data, prob_fn):
        calls.append(prob_fn)
        return 10.0 - len(calls)            # later pairs score lower

    monkeypatch.setattr(tuning, "perplexity", fake_perplexity)
    lambda_sets = [(0.25, 0.25, 0.25, 0.25), (0.1, 0.2, 0.3, 0.4)]
    k_values = [0.1, 1.0, 2.0]
    results, best = tuning.grid_search(toy_val, toy_counts, lambda_sets, k_values)

    assert len(results) == 6 == len(calls)
    assert {(tuple(r["lambdas"]), r["k"]) for r in results} == \
        {(l, k) for l in lambda_sets for k in k_values}
    assert best == min(results, key=lambda r: r["pp"])
    assert best["pp"] == pytest.approx(4.0)


def test_results_table_has_every_value():
    results = [{"lambdas": (0.25, 0.25, 0.25, 0.25), "k": 0.1, "pp": 3.5},
               {"lambdas": (0.25, 0.25, 0.25, 0.25), "k": 1.0, "pp": 5.9},
               {"lambdas": (0.1, 0.2, 0.3, 0.4), "k": 0.1, "pp": 3.4},
               {"lambdas": (0.1, 0.2, 0.3, 0.4), "k": 1.0, "pp": 5.8}]
    table = tuning.results_table(results)
    assert table.count("\n") >= 3           # header + separator + 2 rows
    for v in ["3.500", "5.900", "3.400", "5.800"]:
        assert v in table


def test_grid_search_end_to_end_toy(monkeypatch, toy_val, toy_counts):
    monkeypatch.setattr(tuning, "perplexity", _reference_perplexity)
    results, best = tuning.grid_search(
        toy_val,
        toy_counts,
        lambda_sets=[
            (0.25, 0.25, 0.25, 0.25),
            (0.1, 0.2, 0.3, 0.4),
            (0.05, 0.15, 0.3, 0.5),
            (0.4, 0.3, 0.2, 0.1),
        ],
        k_values=[0.01, 0.1, 0.5, 1.0],
    )
    assert len(results) == 16
    assert tuple(best["lambdas"]) == (0.1, 0.2, 0.3, 0.4)
    assert best["k"] == 0.01
    assert best["pp"] == pytest.approx(3.457, abs=1e-3)


def test_save_and_load_best(tmp_path):
    path = tmp_path / "best_params.json"
    best = {"lambdas": (0.1, 0.2, 0.3, 0.4), "k": 0.01, "pp": 3.457}
    tuning.save_best(best, path=path)
    lambdas, k = tuning.load_best(path=path)
    assert lambdas == (0.1, 0.2, 0.3, 0.4)
    assert k == pytest.approx(0.01)


def test_plot_results_creates_png(tmp_path):
    results = [
        {"lambdas": (0.25, 0.25, 0.25, 0.25), "k": 0.1, "pp": 3.5},
        {"lambdas": (0.25, 0.25, 0.25, 0.25), "k": 1.0, "pp": 5.9},
        {"lambdas": (0.1, 0.2, 0.3, 0.4), "k": 0.1, "pp": 3.4},
        {"lambdas": (0.1, 0.2, 0.3, 0.4), "k": 1.0, "pp": 5.8},
    ]
    out_path = tmp_path / "tuning.png"
    returned = tuning.plot_results(results, path=out_path)
    assert returned == out_path
    assert out_path.exists()
    data = out_path.read_bytes()
    assert len(data) > 0
    assert data.startswith(b"\x89PNG")


def test_results_table_empty():
    assert tuning.results_table([]) == ""
