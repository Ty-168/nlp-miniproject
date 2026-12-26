"""
Run the whole project, start to end:

  data prep (P1) -> counts (P2) -> tune LM2 on validation (P3)
  -> Part I: test perplexity (P4) -> Part II: generated text (P5)

Usage:
  python run_all.py              # everything
  python run_all.py --skip-data  # reuse data/processed/ (faster)
  python run_all.py --skip-tune  # reuse models/best_params.json
"""
import argparse

from src import config
from src.counts import NGramCounts, build_counts
from src.data_prep import describe, load_processed, prepare, save_processed
from src.evaluate import distribution_sum, evaluate_models, zero_prob_rate
from src.generate import generate_text
from src.lm1_backoff import make_lm1
from src.lm2_interp import make_lm2
from src.tuning import grid_search, load_best, plot_results, results_table, save_best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--skip-tune", action="store_true")
    args = ap.parse_args()
    config.RESULTS_DIR.mkdir(exist_ok=True)

    print("== 1. Data (person 1)")
    if args.skip_data:
        train, val, test, vocab = load_processed()
    else:
        train, val, test, vocab = prepare()
        save_processed(train, val, test, vocab)
    print(describe(train, val, test, vocab))

    print("\n== 2. Counts (person 2)")
    counts = build_counts(train, vocab)
    counts.save()
    print(f"{len(counts.ngram):,} different n-grams counted")

    print("\n== 3. Tune LM2 on validation (person 3)")
    if args.skip_tune:
        lambdas, k = load_best()
    else:
        results, best = grid_search(val, counts)
        save_best(best)
        table = results_table(results)
        (config.RESULTS_DIR / "tuning_table.md").write_text(table, encoding="utf-8")
        plot_results(results)              # results/tuning.png
        print(table)
        lambdas, k = best["lambdas"], best["k"]
    print(f"best: lambdas={lambdas}, k={k}")

    lm1 = make_lm1(counts)
    lm2 = make_lm2(counts, lambdas, k)
    models = {"LM1 (backoff)": lm1, "LM2 (interp + add-k)": lm2}

    print("\n== 4. Part I: test perplexity (person 4)")
    pps = evaluate_models(test, models)
    lines = ["| Model | Test perplexity | Zero-prob rate | Σ P(w | <s> <s> <s>) |", "|---|---|---|---|"]
    start = [config.BOS] * (config.N - 1)
    for name, fn in models.items():
        lines.append(f"| {name} | {pps[name]:.2f} | {zero_prob_rate(test, fn):.2%} | "
                     f"{distribution_sum(fn, start, vocab):.3f} |")
    print("\n".join(lines))
    (config.RESULTS_DIR / "test_results.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n== 5. Part II: generated text (person 5)")
    out = []
    for prompt in ["", "the", "in the"]:
        for name, fn in models.items():
            for seed in (1, 2):
                text = generate_text(fn, vocab, prompt, seed=seed)
                out.append(f"[{name}] prompt={prompt!r} sample seed={seed}: {text}")
            text = generate_text(fn, vocab, prompt, method="greedy")
            out.append(f"[{name}] prompt={prompt!r} greedy: {text}")
    print("\n".join(out))
    (config.RESULTS_DIR / "generated.txt").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
