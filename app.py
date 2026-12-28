"""
PERSON 5 (Extra, not required by the project): web demo with Gradio.

Run `python run_all.py` first (it saves models/counts.pkl and models/best_params.json), then:
  python app.py      -> open the link it prints

The page loads the saved counts ONCE, then only calls the model functions. Never recount here.

Tabs:
  Generate     - both models write text from the same prompt; every word is coloured by the
                 longest n-gram (4, 3, 2, 1) that was seen in training for it
  Next word    - the top-k next words of each model for a context
  Score        - per-word probabilities and the perplexity of a sentence you type
  Results      - test perplexity, tuning table and chart from results/
  How it works - the formulas of LM1 and LM2
"""
import math

import gradio as gr

from src import config
from src.counts import NGramCounts
from src.data_prep import apply_unk, tokenize
from src.evaluate import perplexity
from src.generate import generate, top_k_next
from src.lm1_backoff import backoff_order, make_lm1
from src.lm2_interp import make_lm2
from src.tuning import load_best

# ---------------------------------------------------------------- load once
try:
    COUNTS = NGramCounts.load()
    LAMBDAS, K = load_best()
except FileNotFoundError as e:
    raise SystemExit(f"Missing {e.filename}. Run `python run_all.py --skip-data` first.") from e

VOCAB = COUNTS.vocab
LM1 = make_lm1(COUNTS)
LM2 = make_lm2(COUNTS, LAMBDAS, K)
CTX = config.N - 1

ORDER_LABEL = {4: "4-gram", 3: "3-gram", 2: "2-gram", 1: "1-gram", 0: "unseen"}
COLORS = {
    "prompt": "#94a3b8",
    "unknown word": "#64748b",
    "4-gram": "#16a34a",
    "3-gram": "#84cc16",
    "2-gram": "#f59e0b",
    "1-gram": "#ef4444",
    "unseen": "#7f1d1d",
    "end": "#6366f1",
}


def _test_results() -> dict:
    """{model name: test perplexity} read from results/test_results.md (empty if missing)."""
    path = config.RESULTS_DIR / "test_results.md"
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines()[2:]:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 2:
            out[cells[0]] = cells[1]
    return out


TEST_PP = _test_results()


# ---------------------------------------------------------------- helpers
def _prompt_tokens(text: str):
    """What the user typed (lowercased words) and what the model sees (<UNK> for unknown words)."""
    words = tokenize(text) if text and text.strip() else []
    return words, apply_unk([words], VOCAB)[0]


def _fmt_p(p: float) -> str:
    return f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}"


def _show(word: str) -> str:
    return "⏎ end" if word == config.EOS else word


def _cards(items) -> str:
    cells = "".join(f'<div class="stat"><div class="v">{v}</div><div class="l">{l}</div></div>'
                    for v, l in items)
    return f'<div class="stats">{cells}</div>'


# ---------------------------------------------------------------- tab 1: generate
def _generate_one(prob_fn, words, seen, method, seed, max_len):
    out = generate(prob_fn, VOCAB, seen, max_len=max_len, method=method, seed=seed)
    new = out[len(seen):]

    chips = [(w + " ", "unknown word" if s == config.UNK else "prompt") for w, s in zip(words, seen)]
    context = [config.BOS] * CTX + seen
    orders = []
    for w in new:
        n = backoff_order(w, context[-CTX:], COUNTS)
        orders.append(n)
        chips.append((w + " ", ORDER_LABEL[n]))
        context.append(w)
    ended = len(new) < max_len
    if ended:
        chips.append(("</s>", "end"))

    sentence = " ".join(words + new) or "(nothing)"
    quote = f"> **{sentence}**" + (" ⏎" if ended else " …") + "\n\n"
    if new:
        share4 = sum(n == 4 for n in orders) / len(new)
        avg = sum(orders) / len(new)
        info = (f"**{len(new)}** new words · **{share4:.0%}** came from a seen 4-gram · "
                f"average n-gram order **{avg:.2f}** · "
                + ("stopped at `</s>`" if ended else f"hit the {max_len}-word limit"))
    else:
        info = "The model ended the sentence right away (`</s>`)."
    info = quote + info
    return chips, info


def run_generate(prompt, method, seed, max_len):
    words, seen = _prompt_tokens(prompt)
    seed, max_len = int(seed), int(max_len)
    c1, i1 = _generate_one(LM1, words, seen, method, seed, max_len)
    c2, i2 = _generate_one(LM2, words, seen, method, seed, max_len)
    return c1, i1, c2, i2


# ---------------------------------------------------------------- tab 2: next word
def run_next(prompt, k):
    _, seen = _prompt_tokens(prompt)
    context = ([config.BOS] * CTX + seen)[-CTX:]
    k = int(k)
    lm1 = {_show(w): p for w, p in top_k_next(LM1, context, VOCAB, k)}
    lm2 = {_show(w): p for w, p in top_k_next(LM2, context, VOCAB, k)}
    seen_as = " ".join(f"`{t}`" for t in context)
    return f"The models see the last {CTX} tokens: {seen_as}", lm1, lm2


# ---------------------------------------------------------------- tab 3: score
def run_score(sentence):
    words, seen = _prompt_tokens(sentence)
    if not words:
        return _cards([("—", "LM1 perplexity"), ("—", "LM2 perplexity")]), []

    toks = [config.BOS] * CTX + seen + [config.EOS]
    shown = words + [config.EOS]
    rows = []
    for i in range(CTX, len(toks)):
        w, ctx = toks[i], toks[i - CTX:i]
        p1, p2 = LM1(w, ctx), LM2(w, ctx)
        rows.append([i - CTX + 1, _show(shown[i - CTX]), w, _fmt_p(p1),
                     ORDER_LABEL[backoff_order(w, ctx, COUNTS)], _fmt_p(p2),
                     f"{math.log2(p1 / p2):+.2f}" if p1 > 0 else "−∞"])

    pp1, pp2 = perplexity([seen], LM1), perplexity([seen], LM2)
    winner = "LM1" if pp1 < pp2 else "LM2"
    cards = _cards([(f"{pp1:,.2f}", "LM1 perplexity (backoff)"),
                    (f"{pp2:,.2f}", "LM2 perplexity (interp + add-k)"),
                    (winner, "lower perplexity on this sentence"),
                    (f"{sum(s == config.UNK for s in seen)}", "words mapped to &lt;UNK&gt;")])
    return cards, rows


# ---------------------------------------------------------------- page
HEADER = f"""
<div class="hero">
  <h1>4-gram Language Models</h1>
  <p>Backoff (LM1) vs interpolation with add-k (LM2), trained on WikiText-2</p>
</div>
""" + _cards([
    (f"{COUNTS.V:,}", "vocabulary size V"),
    (f"{len(COUNTS.ngram):,}", "different n-grams counted"),
    (TEST_PP.get("LM1 (backoff)", "—"), "LM1 test perplexity"),
    (TEST_PP.get("LM2 (interp + add-k)", "—"), "LM2 test perplexity"),
    (f"k = {K:g}", "λ = " + ", ".join(f"{l:g}" for l in LAMBDAS)),
])

LEGEND = """
**Colour = the longest n-gram seen in training for that word** (for LM1 this is the order it backed
off to): <span class="dot" style="background:#16a34a"></span>4-gram
<span class="dot" style="background:#84cc16"></span>3-gram
<span class="dot" style="background:#f59e0b"></span>2-gram
<span class="dot" style="background:#ef4444"></span>1-gram
<span class="dot" style="background:#94a3b8"></span>your prompt
"""

HOW = r"""
### The task
Both models predict a word from the **3 words before it**. Sentences are padded as
`<s> <s> <s> w1 … wn </s>`, and words outside the 10,000 most frequent training words become `<UNK>`.

### LM1: backoff (unsmoothed)
Use the longest n-gram that was seen in training, otherwise drop the oldest word:

$$
P_{LM1}(w \mid w_1 w_2 w_3) =
\begin{cases}
\frac{C(w_1 w_2 w_3 w)}{C(w_1 w_2 w_3)} & \text{if } C(w_1 w_2 w_3 w) > 0 \\
\frac{C(w_2 w_3 w)}{C(w_2 w_3)} & \text{else if } C(w_2 w_3 w) > 0 \\
\frac{C(w_3 w)}{C(w_3)} & \text{else if } C(w_3 w) > 0 \\
\frac{C(w)}{M} & \text{otherwise}
\end{cases}
$$

There is no discounting, so these numbers do **not** sum to 1 over the vocabulary
(Σ P(w | `<s> <s> <s>`) ≈ 1.22). That is also why its perplexity looks better than it really is.

### LM2: interpolation, each term smoothed with add-k

$$
P_{LM2}(w \mid w_1 w_2 w_3) = \lambda_1 P_1(w) + \lambda_2 P_2(w \mid w_3)
+ \lambda_3 P_3(w \mid w_2 w_3) + \lambda_4 P_4(w \mid w_1 w_2 w_3)
$$

$$
P_n(w \mid h) = \frac{C(h\,w) + k}{C(h) + kV}, \qquad \sum_i \lambda_i = 1
$$

Every term sums to 1 and the λ's sum to 1, so LM2 is a real probability distribution.
The λ's and k were chosen on the **validation** set; the test set is used only for the final score.

### Perplexity

$$
PP = \exp\Big(-\frac{1}{M}\sum_{i=1}^{M} \log P(w_i \mid \text{3 previous tokens})\Big)
$$

M counts every predicted token, including `</s>`. **Lower is better.**

### Generating text
At each step: compute P(w | last 3 tokens) for every word, drop `<UNK>`, normalize to sum to 1,
then pick the next word, either at random weighted by probability (**sample**) or the most
likely one (**greedy**). Stop at `</s>` or at the word limit.
"""

CSS = """
.hero h1 {margin: 0 0 2px; font-size: 1.9rem;}
.hero p {margin: 0 0 10px; opacity: .75;}
.stats {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 6px 0;}
.stat {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 10px 14px;
       background: var(--block-background-fill);}
.stat .v {font-size: 1.35rem; font-weight: 700;}
.stat .l {font-size: .8rem; opacity: .7;}
.dot {display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin: 0 3px 0 10px;}
.model-head {font-weight: 600; font-size: 1.05rem;}
footer {display: none !important;}
"""

EXAMPLES = ["the city of", "in the", "he was born in", "the album was released", "during the war ,", ""]

with gr.Blocks(title="4-gram LMs: backoff vs interpolation") as demo:
    gr.HTML(HEADER)

    with gr.Tabs():
        # -------- generate
        with gr.Tab("✍️ Generate"):
            with gr.Row():
                with gr.Column(scale=3):
                    g_prompt = gr.Textbox(label="Prompt", placeholder="e.g. the city of  (empty = start a new sentence)",
                                          lines=1, autofocus=True)
                with gr.Column(scale=2):
                    g_method = gr.Radio(["sample", "greedy"], value="sample", label="Method",
                                        info="sample = random by probability · greedy = always the top word")
            with gr.Row():
                g_seed = gr.Number(value=config.SEED, label="Seed", precision=0, minimum=0)
                g_len = gr.Slider(5, 60, value=config.MAX_GEN_LEN, step=1, label="Max new words")
                g_btn = gr.Button("Generate", variant="primary", scale=1)
            gr.Examples(EXAMPLES, inputs=g_prompt, label="Try a prompt")
            gr.Markdown(LEGEND)
            with gr.Row(equal_height=True):
                with gr.Column():
                    gr.Markdown("LM1: backoff", elem_classes="model-head")
                    g_out1 = gr.HighlightedText(color_map=COLORS, show_legend=False, show_label=False,
                                                combine_adjacent=False, show_inline_category=False)
                    g_info1 = gr.Markdown()
                with gr.Column():
                    gr.Markdown("LM2: interpolation + add-k", elem_classes="model-head")
                    g_out2 = gr.HighlightedText(color_map=COLORS, show_legend=False, show_label=False,
                                                combine_adjacent=False, show_inline_category=False)
                    g_info2 = gr.Markdown()
            g_inputs = [g_prompt, g_method, g_seed, g_len]
            g_outputs = [g_out1, g_info1, g_out2, g_info2]
            g_btn.click(run_generate, g_inputs, g_outputs)
            g_prompt.submit(run_generate, g_inputs, g_outputs)

        # -------- next word
        with gr.Tab("🔮 Next word"):
            gr.Markdown("Type the start of a sentence and see which words each model expects next.")
            with gr.Row():
                n_prompt = gr.Textbox(label="Context", value="the city of", scale=4)
                n_k = gr.Slider(3, 20, value=10, step=1, label="How many words", scale=2)
            n_seen = gr.Markdown()
            with gr.Row():
                n_lm1 = gr.Label(label="LM1: backoff (normalized)")
                n_lm2 = gr.Label(label="LM2: interpolation + add-k")
            n_prompt.change(run_next, [n_prompt, n_k], [n_seen, n_lm1, n_lm2])
            n_k.release(run_next, [n_prompt, n_k], [n_seen, n_lm1, n_lm2])

        # -------- score
        with gr.Tab("📏 Score a sentence"):
            gr.Markdown("How surprised is each model by your sentence? Lower perplexity = the model "
                        "finds it more likely. The last column shows how many times (log₂) more likely "
                        "LM1 makes a word than LM2.")
            with gr.Row():
                s_text = gr.Textbox(label="Sentence", value="the city is the capital of the country .", scale=5)
                s_btn = gr.Button("Score", variant="primary", scale=1)
            s_cards = gr.HTML()
            s_table = gr.Dataframe(headers=["#", "word", "model sees", "P LM1", "LM1 used",
                                            "P LM2", "log₂(LM1/LM2)"],
                                   interactive=False, wrap=True)
            s_btn.click(run_score, s_text, [s_cards, s_table])
            s_text.submit(run_score, s_text, [s_cards, s_table])

        # -------- results
        with gr.Tab("📊 Results"):
            results_md = config.RESULTS_DIR / "test_results.md"
            tuning_md = config.RESULTS_DIR / "tuning_table.md"
            tuning_png = config.RESULTS_DIR / "tuning.png"
            gr.Markdown("### Part I: test set")
            gr.Markdown(results_md.read_text(encoding="utf-8") if results_md.exists()
                        else "_Run `python run_all.py` to create results/test_results.md._")
            gr.Markdown("### Tuning LM2 on the validation set")
            gr.Markdown(f"Best: **λ = {LAMBDAS}**, **k = {K:g}**")
            with gr.Row():
                if tuning_png.exists():
                    gr.Image(str(tuning_png), show_label=False, buttons=["download", "fullscreen"])
                if tuning_md.exists():
                    gr.Markdown(tuning_md.read_text(encoding="utf-8"))

        # -------- how it works
        with gr.Tab("📖 How it works"):
            gr.Markdown(HOW, latex_delimiters=[{"left": "$$", "right": "$$", "display": True}])

    demo.load(run_generate, g_inputs, g_outputs)
    demo.load(run_next, [n_prompt, n_k], [n_seen, n_lm1, n_lm2])
    demo.load(run_score, s_text, [s_cards, s_table])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="pink"), css=CSS,
                inbrowser=True)
