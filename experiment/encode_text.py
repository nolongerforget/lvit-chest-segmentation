"""Frozen BERT token features; full structured descriptions, no mask-derived text."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def main() -> None:
    torch.set_num_threads(3)
    source = json.loads(Path("reference_sources/bert_source.json").read_text())
    texts = json.loads(Path("prepared/texts.json").read_text(encoding="utf-8"))
    weights = Path("pretrained/bert")
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    encoder = AutoModel.from_pretrained(weights, local_files_only=True,
                                        use_safetensors=True).cuda().eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    sizes = [len(tokenizer(t)["input_ids"]) for t in texts]
    assert max(sizes) <= 64, "Increase a documented text length before encoding; never truncate silently."
    output, masks = [], []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            inputs = tokenizer(texts[start:start+32], padding="max_length", max_length=64,
                               truncation=False, return_tensors="pt").to("cuda")
            hidden = encoder(**inputs).last_hidden_state
            valid = inputs.attention_mask.bool()
            hidden = hidden * valid.unsqueeze(-1)
            output.append(hidden.cpu().numpy())
            masks.append(valid.cpu().numpy())
    root = Path("text"); root.mkdir(exist_ok=True)
    np.save(root / "bert.npy", np.concatenate(output))
    np.save(root / "valid.npy", np.concatenate(masks))
    payload = dict(**source, texts=len(texts), max_tokens=max(sizes), sequence_length=64, feature_dim=768,
                   truncations=0, text_sha256=hashlib.sha256(Path("prepared/texts.json").read_bytes()).hexdigest())
    (root / "encoding.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
