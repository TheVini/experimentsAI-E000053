from pathlib import Path
import urllib.request
import torch

DATA = Path(__file__).resolve().parents[1] / "data"
URL = "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"      # Pride and Prejudice (Jane Austen), Project Gutenberg, public domain in the United States


def load(device, shift=0.0):
    """Pride and Prejudice (Project Gutenberg eBook 1342, header and licence footer removed), character level. 90% train / 5% validation / 5% test, contiguous split of the corpus rotated by `shift` (fraction of its length):
    shift 0 is the split of version 1 (tuning); the final runs of r2 use shift = seed / 10, so every final seed has its own test passage."""
    DATA.mkdir(exist_ok=True)
    f = DATA / "input.txt"
    if not f.exists():
        urllib.request.urlretrieve(URL, f)
    text = f.read_text(encoding="utf-8-sig")
    a = text.index("*** START OF"); a = text.index("\n", a) + 1
    text = text[a:text.index("*** END OF")]          # the book itself, without the Project Gutenberg header and licence
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = len(ids)
    ids = torch.roll(ids, -int(shift * n))
    a, b = int(0.9 * n), int(0.95 * n)
    return {"train": ids[:a].to(device), "val": ids[a:b].to(device), "test": ids[b:].to(device), "vocab": len(chars), "n_chars": n}
