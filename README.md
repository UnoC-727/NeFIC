# ECCV2026-Next-Frame Decoding for Ultra-Low-Bitrate Image Compression with Video Diffusion Priors

<a href="./assets/logo_nefic_true.png"><img src="./assets/readme/logo_nefic_true.webp" alt="NeFIC" width="100%"></a>

## Introduction

This repository presents the official [PyTorch](https://pytorch.org/) implementation of [Next-Frame Decoding for Ultra-Low-Bitrate Image Compression with Video Diffusion Priors (ECCV 2026)](https://arxiv.org/abs/2603.15129).

NeFIC achieves ultra-low-bitrate image compression by combining a compact Anchor Codec with a one-step video diffusion generative decoder.

<a href="./assets/pipeline_main.png"><img src="./assets/readme/pipeline_main.webp" alt="NeFIC anchor codec and one-step video diffusion decoder" width="100%"></a>


## Performance

<a href="./assets/RD_all.png"><img src="./assets/readme/RD_all.webp" alt="NeFIC rate–distortion results" width="100%"></a>

> **Note:** This open-source release further improves upon the original paper results in DISTS, FID, and KID metrics.


## Environment

```bash
conda create -n nefic python=3.10
conda activate nefic
pip install -r requirements.txt
```

> **Note:** `flash-attn` and `xformers` are required for efficient attention in CogVideoX. Install `flash-attn` with `pip install flash-attn --no-build-isolation` if the default install fails.


## Pretrained Models

### Base Model

Download [CogVideoX-1.5-5B](https://huggingface.co/THUDM/CogVideoX1.5-5B) from HuggingFace:

```bash
hf download THUDM/CogVideoX1.5-5B --local-dir /path/to/CogVideoX1.5-5B-standard
```

> **Note:** The `text_encoder/` subfolder is not needed at inference if using the pre-computed `assets/prompt_embeds.pt` (included), saving ~10GB.

### NeFIC Checkpoints

Download from [HuggingFace](https://huggingface.co/yuUnuo/NeFIC):

```bash
hf download yuUnuo/NeFIC --local-dir /path/to/nefic_checkpoints
```

Each checkpoint directory contains:

```
nefic_lambda1/
├── anchor_codec.bin                    # Anchor Codec weights
└── pytorch_lora_weights.safetensors    # LoRA adapter for CogVideoX
```

We provide 6 checkpoints at different rate points:

| Lambda | Description |
|--------|-------------|
| 0.25   | Highest bitrate |
| 0.5    | |
| 1.0    | |
| 1.7    | |
| 3.0    | |
| 5.0    | Lowest bitrate |


## Usage

### Quick Start

```bash
cd inference
bash run_test.sh /path/to/checkpoint kodak
```

### Testing

```bash
# Usage: bash run_test.sh <checkpoint_dir> [dataset] [model_path] [--entropy] [--with_color_fix | --no_color_fix]

# STE simulation (default, fast, estimated BPP)
bash run_test.sh /path/to/checkpoint kodak /path/to/CogVideoX1.5-5B-standard

# Real arithmetic coding (precise BPP, slightly slower)
bash run_test.sh /path/to/checkpoint kodak "" --entropy
```

Supported dataset names: `kodak`, `clic`, `div2k`, or a custom image directory path.

### Python API

```python
import torch
from nefic import NeFICCodec

# Load codec
codec = NeFICCodec.from_pretrained(
    model_path="/path/to/CogVideoX1.5-5B-standard",
    checkpoint_dir="/path/to/checkpoint",
)

# Inference
image = ...  # [1, 3, H, W] tensor in [0, 1]
with torch.no_grad():
    result = codec(image.cuda())

x_hat = result["x_hat"]         # Reconstructed image [1, 3, H, W]
anchor = result["anchor_frame"]  # Anchor reconstruction
bpp = result["bpp"]              # Bits per pixel
```

### Full Options (test.py)

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_path` | — | Path to CogVideoX base model |
| `--checkpoint_dir` | — | Path to NeFIC checkpoint |
| `--input_dir` | — | Directory of test images (PNG/JPG) |
| `--output_dir` | `./nefic_results` | Output directory |
| `--dtype` | `bfloat16` | `float16` or `bfloat16` |
| `--pad_multiple` | `64` | Pad images to this multiple |
| `--with_color_fix` | `False` | AdaIN color correction (see below) |
| `--no_color_fix` | — | Disable color correction |
| `--use_entropy_coding` | `False` | Real arithmetic coding |
| `--save_intermediate` | `False` | Save anchor frame reconstructions |

### Evaluation Metrics

The test script reports: **PSNR**, **MS-SSIM**, **LPIPS**, **DISTS**, **BPP**.

For CLIC and DIV2K (>50 images), **FID** and **KID** are additionally computed via `eval_fid_kid.py`.

### Color Correction (Optional)

AdaIN color correction is **off by default** in the Python API, test script, and shell wrapper. To opt in for a diagnostic comparison, pass `--with_color_fix` or set `with_color_fix=True` in Python. The optional correction follows [StableCodec](https://arxiv.org/abs/2506.21977) and uses the original image's RGB statistics. These statistics are excluded from the bitstream and reported BPP, even with `--entropy`. Leave correction off for standalone decoding comparisons.

**Reproducibility note.** The previous release (`31d2d82`) enabled color correction by default despite the documented setting. This update changes the inference defaults and records the setting in `results.txt`. The existing benchmark tables have not been regenerated.


## Hardware Requirements

- **GPU:** NVIDIA GPU with ≥ 24GB VRAM (tested on A100 80GB)
- **Disk:** ~30GB for CogVideoX base model + ~3GB per NeFIC checkpoint

## Contact

Feel free to reach me at [cyril-chenyn@sjtu.edu.cn](mailto:cyril-chenyn@sjtu.edu.cn) if you have any questions.


## Citation

```bibtex
@article{chen2026next,
  title={Next-frame decoding for ultra-low-bitrate image compression with video diffusion priors},
  author={Chen, Yunuo and Zhou, Chuqin and Li, Jiangchuan and Ling, Xiaoyue and He, Bing and Dai, Jincheng and Song, Li and Lu, Guo},
  journal={arXiv preprint arXiv:2603.15129},
  year={2026}
}
```


## Acknowledgement

This implementation builds upon several excellent projects:

- [CogVideo](https://github.com/zai-org/CogVideo)
- [CompressAI](https://github.com/InterDigitalInc/CompressAI)
- [MLIC](https://github.com/JiangWeibeta/MLIC)
- [RealGeneral](https://github.com/Lyne1/RealGeneral)


## License

This project is released for research purposes only.
