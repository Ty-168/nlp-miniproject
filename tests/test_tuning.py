"""Person 3: pytest tests/test_tuning.py -v

These tests replace perplexity() with a fake one, so they work before person 4 is done.
"""
import pytest

import src.tuning as tuning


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
