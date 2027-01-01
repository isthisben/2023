"""Check the packed browser tokenizer against the upstream Rust implementation."""
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from tokenizers import Tokenizer

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
from weights import ROOT,CACHE,config,vocab_plan,trimmed_tokenizer,tokenizer

size=sys.argv[1]
path=ROOT/"models"/size/"tokenizer.json"
rows=vocab_plan(config(size)["vocab"])
reference=Tokenizer.from_str(json.dumps(trimmed_tokenizer(path,rows),ensure_ascii=False))
rng = random.Random(731)
texts = [
    "What’s 2 + 2? Don't let me down. THEY'VE hAd it.",
    "👨‍👧‍👦   海上生明月，天涯共此时。e\u0301 é\n  \n",
    "🪿🎉\r\nexample.py:\tdef a(π):\n    return 'Sí, señor!' ",
    "صباح الخير ४२ ∀ x ≤ 0.000123 배고파요! 🇳🇱",
    "a" * 48000, " " * 48000, "\t" * 1200, "👍🏽" * 4096,
    "antidisestablishmentarianism" * 204,
    "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=46000)),
    "".join(chr(rng.randrange(0x4e00, 0x9fff)) for _ in range(16000)),
]
for _ in range(160):
    texts.append("".join(rng.choices("abcDEFwxxyzzzéに茶가매1230 😁\n\t .!!@\r", k=rng.randrange(3,240))))
expected = [entry.ids for entry in reference.encode_batch(texts, add_special_tokens=False)]
CACHE.mkdir(exist_ok=True)
(CACHE / "token-cases.json").write_text(json.dumps(list(zip(texts, expected)), ensure_ascii=False))
(CACHE / "token-bytes.bin").write_bytes(tokenizer(path,rows))
subprocess.run(["node","test/tokenizer.mjs"],cwd=root,check=True)
