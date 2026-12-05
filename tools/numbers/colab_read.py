"""Read jersey numbers in bulk with one Qwen3-VL model, batched, on a Colab GPU (run with `colab exec -f`).

Environment (set with `colab exec --env KEY=VALUE`):
  BUNDLE   tarball in /content/jersey holding crops/ and crops.json (default all.tar.gz)
  MODEL    Hugging Face repo (default Qwen/Qwen3-VL-4B-Instruct)
  OUT      output name in /content/jersey (default reads_bulk.json)
  BATCH    crops per generate call (default 16)

Same question, enlargement and answer probability as colab_read.py, so results are comparable. Batches are
left-padded; an answer's probability is the product of its token probabilities up to and including the first
end token. Progress is saved every CHECKPOINT crops and a rerun skips crops already read.
"""
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path("/content/jersey")
BUNDLE = os.environ.get("BUNDLE", "all.tar.gz")
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-VL-4B-Instruct")
OUT = ROOT / os.environ.get("OUT", "reads_bulk.json")
BATCH = int(os.environ.get("BATCH", "16"))
CHECKPOINT = 2000
DATA = ROOT / BUNDLE.removesuffix(".tar.gz")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.1", "accelerate"], check=True)
if not (ROOT / BUNDLE).exists():   # uploaded in parts (the upload API refuses ~100 MB files): join them
    parts = sorted(ROOT.glob(BUNDLE + ".part*"))
    with open(ROOT / BUNDLE, "wb") as joined:
        for part in parts:
            joined.write(part.read_bytes())
    print(f"joined {len(parts)} parts into {BUNDLE}", flush=True)
if not (DATA / "crops.json").exists():
    DATA.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ROOT / BUNDLE) as bundle:
        bundle.extractall(DATA)

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

QUESTION = ("This is cropped from wide TV footage of an Australian rules football match and shows a player, usually "
            "from behind. What number is printed on the player's guernsey? Reply with only the number (1 to 99), "
            "or 'none' if no number is legible.")
MIN_HEIGHT = 224


def load(crop_id: str) -> Image.Image:
    image = Image.open(DATA / "crops" / f"{crop_id}.png").convert("RGB")
    if image.height < MIN_HEIGHT:
        scale = MIN_HEIGHT / image.height
        image = image.resize((round(image.width * scale), MIN_HEIGHT), Image.BICUBIC)
    return image


processor = AutoProcessor.from_pretrained(MODEL)
processor.tokenizer.padding_side = "left"
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
end_ids = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id])
print("cuda", torch.cuda.get_device_name(0), MODEL, flush=True)

items = json.loads((DATA / "crops.json").read_text())
reads = json.loads(OUT.read_text()) if OUT.exists() else {}
todo = [item["id"] for item in items if item["id"] not in reads]
print(f"{len(items)} crops, {len(reads)} already read, {len(todo)} to go", flush=True)
started, since_save = time.time(), 0
with torch.inference_mode():
    for first in range(0, len(todo), BATCH):
        batch = todo[first:first + BATCH]
        conversations = [[{"role": "user", "content": [{"type": "image", "image": load(crop_id)},
                                                       {"type": "text", "text": QUESTION}]}] for crop_id in batch]
        inputs = processor.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True, padding=True,
                                               return_dict=True, return_tensors="pt").to("cuda")
        output = model.generate(**inputs, max_new_tokens=5, do_sample=False,
                                output_scores=True, return_dict_in_generate=True)
        prompt_length = inputs["input_ids"].shape[1]
        generated = output.sequences[:, prompt_length:]
        log_probs = model.compute_transition_scores(output.sequences, output.scores, normalize_logits=True).float()
        texts = processor.batch_decode(generated, skip_special_tokens=True)
        for row, crop_id in enumerate(batch):
            tokens = generated[row].tolist()
            stop = next((i for i, token in enumerate(tokens) if token in end_ids), len(tokens) - 1)
            probability = float(torch.exp(log_probs[row, :stop + 1].sum()))
            digits = re.findall(r"\d+", texts[row])
            reads[crop_id] = {"text": texts[row].strip(), "number": digits[0] if digits else "", "p": round(probability, 4)}
        since_save += len(batch)
        if since_save >= CHECKPOINT or first + BATCH >= len(todo):
            OUT.write_text(json.dumps(reads))
            since_save = 0
            rate = (first + len(batch)) / (time.time() - started)
            print(f"{len(reads)}/{len(items)} read, {rate:.1f} crops/s, "
                  f"about {(len(todo) - first - len(batch)) / rate / 60:.0f} min to go", flush=True)
print("ALL DONE", flush=True)
