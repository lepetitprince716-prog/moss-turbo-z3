#!/usr/bin/env python3
"""Offline Qwen3.5-9B exact-unpadded embedding cache builder (runs once before DiT training)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from moss_turbo.data import build_curated_sfw_prompts, load_prompt_manifest, save_prompt_manifest


@torch.no_grad()
def _encode_one(tokenizer, text_encoder, prompt: str, max_seq_len: int, device: torch.device) -> torch.Tensor:
    """Bit-exact match to OpenMOSS MOSSImagePipeline.encode_prompt (unpadded single forward, enable_thinking=True)."""
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=max_seq_len).to(device)
    out = text_encoder(**inputs, use_cache=False, return_dict=True)
    return out.last_hidden_state[0].to(device="cpu", dtype=torch.bfloat16).contiguous()


@torch.no_grad()
def build_cache(
    model_id: str,
    manifest_path: Path,
    out_dir: Path,
    shard_size: int = 1000,
    max_seq_len: int = 2048,
) -> None:
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = load_prompt_manifest(manifest_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = AutoModel.from_pretrained(model_id, subfolder="text_encoder", dtype=torch.bfloat16).to(device).eval()

    empty_valid = _encode_one(tokenizer, text_encoder, "", max_seq_len, device)
    torch.save(empty_valid, out_dir / "empty_embed.pt")

    shards_meta = []
    shard_records = []
    shard_idx = 0
    shard_start = 0

    for i, it in enumerate(items):
        valid_embed = _encode_one(tokenizer, text_encoder, it.text, max_seq_len, device)
        shard_records.append({
            "prompt_id": it.prompt_id,
            "category": it.category,
            "allow_style_lora": it.allow_style_lora,
            "width": it.width,
            "height": it.height,
            "embed": valid_embed,
        })
        if len(shard_records) >= shard_size:
            fname = f"shard_{shard_idx:04d}.pt"
            torch.save(shard_records, out_dir / fname)
            shards_meta.append({"file": fname, "start": shard_start, "end": shard_start + len(shard_records)})
            shard_start += len(shard_records)
            shard_idx += 1
            shard_records = []
        if (i + 1) % 500 == 0 or (i + 1) == len(items):
            print(f"[cache] encoded {i + 1}/{len(items)}", flush=True)

    if shard_records:
        fname = f"shard_{shard_idx:04d}.pt"
        torch.save(shard_records, out_dir / fname)
        shards_meta.append({"file": fname, "start": shard_start, "end": shard_start + len(shard_records)})
        shard_start += len(shard_records)

    index = {"model_id": model_id, "total": shard_start, "shards": shards_meta}
    (out_dir / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"[cache] done: {shard_start} embeddings in {len(shards_meta)} shards -> {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate-prompts", type=int, default=0, help="Generate N SFW prompts before caching")
    ap.add_argument("--extra-prompts-jsonl", default="", help="Optional JSONL/TXT of real SFW general prompts to mix in")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--model-id", default="OpenMOSS-Team/MOSS-Image-Base")
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    args = ap.parse_args()

    manifest = Path(args.manifest)
    if args.generate_prompts > 0:
        ext: list[str] = []
        if args.extra_prompts_jsonl:
            ep = Path(args.extra_prompts_jsonl)
            for line in ep.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    obj = json.loads(line)
                    txt = obj.get("text") or obj.get("prompt") or obj.get("caption") or ""
                    if txt:
                        ext.append(str(txt))
                else:
                    ext.append(line)
        items = build_curated_sfw_prompts(count=args.generate_prompts, external_general_prompts=ext)
        save_prompt_manifest(items, manifest)
        print(f"[prompts] wrote {len(items)} SFW prompts (ext={len(ext)}) -> {manifest}", flush=True)
    if args.cache_dir:
        build_cache(args.model_id, manifest, Path(args.cache_dir), shard_size=args.shard_size, max_seq_len=args.max_seq_len)


if __name__ == "__main__":
    main()
