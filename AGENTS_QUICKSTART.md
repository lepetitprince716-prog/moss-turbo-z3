# MOSS-Image-Base Turbo v1: AI Agent & Headless API Quickstart

Machine-readable integration contract for coding agents, MCP servers, and headless Python workflows targeting `OpenMOSS-Team/MOSS-Image-Base` Turbo v1 via ComfyUI.

## 1. Hard Runtime Invariants

- **Model repo**: `huggingface.co/kefallrain/moss-turbo-z3` (Apache-2.0)
- **Primary UNET (8–16 GB GPUs)**: `moss_base_turbo_v1_int8_convrot.safetensors` (`5.04 GiB`, SHA-256 `534dd15d2cc356c331c56116dea389ab4951be55f0fc30e67267de2e39b0c975`)
- **Full-precision UNET (24 GB+ GPUs)**: `moss_base_turbo_v1_bf16_stochastic.safetensors` (`9.47 GiB`, SHA-256 `33906836efbcd0cf7b5e98eb1ccb5ea9f4e18bd48778154721e499f4f16da48c`)
- **Attachable ComfyUI Fused-QKV LoRA**: `moss_base_turbo_v1_comfy_fused_qkv.safetensors` (`1.48 GiB`, SHA-256 `984905b9849d6bf96cc222a1b43b6df1e6318f8f7b5be002a148179c2695e2f9`)
- **Text Encoder**: `qwen3.5_9b_w4a8_slim.safetensors` via `MOSSSlimCLIPLoader` (`2.35 s` uncached, `12.09 GiB` VRAM on RTX 5080) OR `qwen3.5_9b_bf16.safetensors` via vanilla `CLIPLoader(type="moss_image")` (`2.89 s` uncached).
- **VAE**: `flux2-vae_small.safetensors`
- **Locked sampling parameters**:
  - `steps`: `10` (default production) or `8` (fast draft). Never exceed `12`.
  - `cfg`: `1.0` strictly (negative prompt unused; omit `SkipLayerGuidanceDiTSimple`).
  - `sampler_name`: `"euler"`, `scheduler`: `"simple"`, `ModelSamplingAuraFlow(shift=5.0, sampling="flow")`.
- **Forbidden combinations**:
  - Do NOT enable `SkipLayerGuidance` (SLG-22) or `cfg > 1.0`.
  - Do NOT stack `MOSSRestartedAB2Sampler` (causes `+3.1..+3.9` OKLab lightness overshoot on distilled straight flows) or `tcfg_*` CFG-skipping nodes.
  - Do NOT run `torch.compile` on `int8_convrot` (`comfy_kitchen` FakeTensor `__dlpack__` incompatibility; `torch.compile` is BF16-only).
  - Do NOT load `MOSS-Image-SFT` LoRAs: only stack LoRAs trained on `MOSS-Image-Base`.
- **LoRA stacking**:
  - ComfyUI `>= 0.46`: chain vanilla `LoraLoaderModelOnly` directly after `UNETLoader` (`0.00 s` cached per-step overhead for 1–2 LoRAs).
  - ComfyUI `< 0.46`: use `MOSSQuantLoRADelivery(mode="packed_bf16")` from `comfyui-moss-accel`.

## 2. One-Command Download & Verification

```bash
hf download kefallrain/moss-turbo-z3 moss_base_turbo_v1_int8_convrot.safetensors \
  --local-dir ComfyUI/models/diffusion_models/
echo "534dd15d2cc356c331c56116dea389ab4951be55f0fc30e67267de2e39b0c975  ComfyUI/models/diffusion_models/moss_base_turbo_v1_int8_convrot.safetensors" | shasum -a 256 -c -
```

## 3. Zero-Dependency Python ComfyUI API Caller

```python
import json, time, urllib.parse, urllib.request
from pathlib import Path

def generate_moss_turbo(
    prompt: str,
    *,
    comfy_url: str = "http://127.0.0.1:8188",
    width: int = 1024,
    height: int = 1024,
    steps: int = 10,
    seed: int = 42,
    loras: list[tuple[str, float]] = (),
    use_w4a8_slim_te: bool = False,
    out_path: str = "out.png",
) -> float:
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "moss_base_turbo_v1_int8_convrot.safetensors", "weight_dtype": "default"}},
        "5": ({"class_type": "MOSSSlimCLIPLoader", "inputs": {
                "clip_name": "qwen3.5_9b_w4a8_slim.safetensors", "type": "moss_image", "device": "default"}}
              if use_w4a8_slim_te else
              {"class_type": "CLIPLoader", "inputs": {
                "clip_name": "qwen3.5_9b_bf16.safetensors", "type": "moss_image", "device": "default"}}),
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae_small.safetensors"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["5", 0]}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["5", 0]}},
        "9": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "12": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
    }
    model_ref = ["1", 0]
    for idx, (lora_name, strength) in enumerate(loras):
        nid = f"lora_{idx}"
        g[nid] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model_ref, "lora_name": lora_name, "strength_model": float(strength)}}
        model_ref = [nid, 0]
    g["3"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"shift": 5.0, "sampling": "flow", "model": model_ref}}
    g["11"] = {"class_type": "CFGGuider", "inputs": {"cfg": 1.0, "model": ["3", 0], "positive": ["7", 0], "negative": ["8", 0]}}
    g["13"] = {"class_type": "BasicScheduler", "inputs": {"model": ["3", 0], "scheduler": "simple", "steps": int(steps), "denoise": 1.0}}
    g["14"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    g["15"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["12", 0], "guider": ["11", 0], "sampler": ["14", 0], "sigmas": ["13", 0], "latent_image": ["9", 0]}}
    g["16"] = {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["6", 0]}}
    g["17"] = {"class_type": "SaveImage", "inputs": {"images": ["16", 0], "filename_prefix": "moss_turbo"}}

    t0 = time.monotonic()
    req = urllib.request.Request(f"{comfy_url}/prompt", data=json.dumps({"prompt": g}).encode(),
                                 headers={"Content-Type": "application/json"})
    pid = json.loads(urllib.request.urlopen(req, timeout=30).read())["prompt_id"]
    while True:
        hist = json.loads(urllib.request.urlopen(f"{comfy_url}/history/{pid}", timeout=30).read())
        if pid in hist and hist[pid].get("status", {}).get("completed"):
            im = hist[pid]["outputs"]["17"]["images"][0]
            qs = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""), "type": im.get("type", "output")})
            Path(out_path).write_bytes(urllib.request.urlopen(f"{comfy_url}/view?{qs}", timeout=60).read())
            return time.monotonic() - t0
        time.sleep(0.25)
```

## 4. Prompt Formatting Guidelines
- Write **75–105 words** of structured 3-paragraph English prose (`Subject + Action + Physical Hand Anchors` / `Camera Angle + Lighting Source` / `Medium + Palette`).
- State the visual medium explicitly (`Anime-style digital illustration of ...`) unless photorealism is desired.
- Avoid literal finger-count phrases; anchor visible hands to physical objects or surfaces.
