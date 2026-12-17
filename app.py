"""
PERSON 5 (Extra, not required by the project): a small web demo with Gradio.

Run `python run_all.py` first (it saves models/counts.pkl and models/best_params.json), then:
  python app.py      -> open the link it prints

The page loads the saved counts ONCE, then only calls the model functions. Never recount here.
"""
import gradio as gr

from src.counts import NGramCounts
from src.evaluate import text_perplexity
from src.generate import generate_text, top_k_next
from src.lm1_backoff import make_lm1
from src.lm2_interp import make_lm2
from src.tuning import load_best

counts = NGramCounts.load()
lambdas, k = load_best()
MODELS = {"LM1 (backoff)": make_lm1(counts), "LM2 (interp + add-k)": make_lm2(counts, lambdas, k)}


def run(prompt: str, method: str, seed: float):
    outputs = []
    for name, fn in MODELS.items():
        text = generate_text(fn, counts.vocab, prompt, method=method, seed=int(seed))
        outputs.append(text)
    pp = "   |   ".join(f"{name}: {text_perplexity(prompt, fn, counts.vocab):.2f}"
                        for name, fn in MODELS.items()) if prompt.strip() else "(type a prompt)"
    # TODO (optional): show top_k_next for the prompt's last 3 tokens, for each model
    return outputs[0], outputs[1], pp


demo = gr.Interface(
    fn=run,
    inputs=[gr.Textbox(label="Prompt", placeholder="e.g. the city of"),
            gr.Radio(["sample", "greedy"], value="sample", label="Method"),
            gr.Number(value=42, label="Seed")],
    outputs=[gr.Textbox(label="LM1: backoff"),
             gr.Textbox(label="LM2: interpolation + add-k"),
             gr.Textbox(label="Perplexity of the prompt")],
    title="4-gram language models: backoff vs interpolation",
)

if __name__ == "__main__":
    demo.launch()
