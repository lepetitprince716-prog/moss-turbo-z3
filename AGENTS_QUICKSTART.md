# MOSS-Image-Base Turbo v1.1: quickstart for agents and scripts

How to download MOSS-Image-Base Turbo v1.1 and call it through the ComfyUI API. No custom nodes are needed. Use ComfyUI 0.42 or later, or 0.46 or later when you load a LoRA.

## 1. Files

| File | From | Folder |
|---|---|---|
| `moss_base_turbo_v1.1_int8_convrot.safetensors` (5.06 GiB), 10 steps | [kefallrain/moss-turbo-z3](https://huggingface.co/kefallrain/moss-turbo-z3) | `ComfyUI/models/diffusion_models/` |
| `moss_base_turbo_v1.1_fast_comfy_fused_qkv.safetensors`, LoRA for 8 or 6 steps | [kefallrain/moss-turbo-z3](https://huggingface.co/kefallrain/moss-turbo-z3) | `ComfyUI/models/loras/` |
| `moss_image_base_int8_convrot.safetensors`, base model for the LoRA | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_base_int8_convrot.safetensors) | `ComfyUI/models/diffusion_models/` |
| `qwen3.5_9b_bf16.safetensors`, text encoder | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) | `ComfyUI/models/text_encoders/` |
| `flux2-vae_small.safetensors`, VAE | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors) | `ComfyUI/models/vae/` |

For 10 steps you need the first file, the text encoder and the VAE. For 8 or 6 steps you need the LoRA, the base model, the text encoder and the VAE. Tested on 16 GB GPUs.

```bash
hf download kefallrain/moss-turbo-z3 moss_base_turbo_v1.1_int8_convrot.safetensors \
  --local-dir ComfyUI/models/diffusion_models/
```

## 2. Settings

- Steps and sigmas go together. Use the lists in the code below, through `ManualSigmas`.
- `BasicGuider` with the positive prompt only, which is CFG 1.0. There is no negative prompt.
- Sampler `euler`, `ModelSamplingAuraFlow(shift=5.0, sampling="flow")`.
- Leave out `SkipLayerGuidanceDiTSimple`, `MOSSRestartedAB2Sampler` and the `tcfg` presets. They are for the 50-step model.
- Do not use `torch.compile` with the INT8 file. It fails.
- Add style or character LoRAs with `LoraLoaderModelOnly`, one node per file. They must be trained on MOSS-Image-Base, not on MOSS-Image-SFT.

## 3. Python caller

It uses the standard library only. `steps=10` runs v1.1, `8` and `6` run v1.1-Fast. It writes the image to `out_path` and returns the seconds it took.

```python
import json, time, urllib.parse, urllib.request
from pathlib import Path

SIGMAS = {
    10: "1.0, 0.969227, 0.931772, 0.885356, 0.827131, 0.75318, 0.657021, 0.531609, 0.369718, 0.172414, 0.0",
    8: "1.0, 0.96038, 0.909586, 0.843099, 0.75318, 0.628728, 0.456853, 0.222039, 0.0",
    6: "1.0, 0.945122, 0.867503, 0.75318, 0.577957, 0.305891, 0.0",
}

def build_graph(prompt, *, width=1024, height=1024, steps=10, seed=42, loras=()):
    if steps == 10:
        unet = "moss_base_turbo_v1.1_int8_convrot.safetensors"
    else:
        unet = "moss_image_base_int8_convrot.safetensors"
        loras = [("moss_base_turbo_v1.1_fast_comfy_fused_qkv.safetensors", 1.0), *loras]
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "qwen3.5_9b_bf16.safetensors", "type": "moss_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae_small.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "7": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "8": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "10": {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS[steps]}},
        "11": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
    }
    model = ["1", 0]
    for i, (name, strength) in enumerate(loras):
        g[f"lora_{i}"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": name, "strength_model": float(strength)}}
        model = [f"lora_{i}", 0]
    g["4"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"shift": 5.0, "sampling": "flow", "model": model}}
    g["9"] = {"class_type": "BasicGuider", "inputs": {"model": ["4", 0], "conditioning": ["5", 0]}}
    g["12"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["8", 0], "guider": ["9", 0], "sampler": ["11", 0], "sigmas": ["10", 0], "latent_image": ["7", 0]}}
    g["13"] = {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["3", 0]}}
    g["14"] = {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": "moss_turbo"}}
    return g

def generate_moss_turbo(prompt, *, comfy_url="http://127.0.0.1:8188", out_path="out.png", **settings):
    t0 = time.monotonic()
    body = json.dumps({"prompt": build_graph(prompt, **settings)}).encode()
    req = urllib.request.Request(f"{comfy_url}/prompt", data=body, headers={"Content-Type": "application/json"})
    pid = json.loads(urllib.request.urlopen(req, timeout=30).read())["prompt_id"]
    while True:
        hist = json.loads(urllib.request.urlopen(f"{comfy_url}/history/{pid}", timeout=30).read())
        status = hist.get(pid, {}).get("status", {})
        if status.get("status_str") == "error":
            raise RuntimeError(json.dumps(status))
        if status.get("completed"):
            im = hist[pid]["outputs"]["14"]["images"][0]
            qs = urllib.parse.urlencode({k: im[k] for k in ("filename", "subfolder", "type")})
            Path(out_path).write_bytes(urllib.request.urlopen(f"{comfy_url}/view?{qs}", timeout=60).read())
            return time.monotonic() - t0
        time.sleep(0.25)
```

## 4. Prompts

- Write 75 to 105 words of English prose in three short paragraphs: subject, action and what the hands touch; camera angle and light; medium and colours.
- Name the medium, for example "Anime-style digital illustration of ...", unless you want a photo.
- Do not count fingers in the prompt.

## 5. Turbo v1

The first release is still in the same Hugging Face repository as `moss_base_turbo_v1_int8_convrot.safetensors`. It uses other settings; see [its workflow](workflows/moss_base_turbo_10nfe_vanilla.api.json).
