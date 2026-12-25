from pathlib import Path
from datasets import load_dataset

out = Path(__file__).resolve().parent.parent / "data" / "raw" / "wikitext2.txt"
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
lines = [l.strip() for part in ("train", "validation", "test") for l in ds[part]["text"]]
lines = [l for l in lines if l and not l.startswith("=")]   # drop empty lines and headings
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines), encoding="utf-8")
print(f"saved {out}: {len(' '.join(lines).split()):,} words")