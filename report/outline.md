# Report outline

| # | Section | Writer | Content |
|---|---|---|---|
| 1 | Introduction | Person 1 | What a language model is, why 4-grams, the zero-count problem, the two fixes we compare |
| 2 | Corpus and preprocessing | Person 1 | Source, size, 70/10/20 split, tokenizer choice, vocabulary size, `<UNK>` rate (`describe()` output) |
| 3 | N-gram counts and LM1 (backoff) | Person 2 | Formula, an example where it backs off, why it does not sum to 1 |
| 4 | LM2 (interpolation + add-k) | Person 3 | Formula with every symbol, why it sums to 1 |
| 5 | Tuning λ and k | Person 3 | Grid, validation PP table/chart, best values, what the trend means |
| 6 | Part I: evaluation | Person 4 | Test PP of both models, zero-prob rate, distribution sums, explanation of the result |
| 7 | Part II: text generation | Person 5 | How the generator works, sample vs greedy, example outputs from both models, comparison |
| 8 | Conclusion | Everyone | Which model is better and why, limits, what we would try next |
| – | Extra: web demo | Person 5 | Screenshot of `app.py` |

Results to paste come from `results/` (`tuning_table.md`, `tuning.png`, `test_results.md`, `generated.txt`).
