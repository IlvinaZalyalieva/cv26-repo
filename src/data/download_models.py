"""Загрузка локальных генеративных моделей (без коммерческих API).

  sd15  — SD 1.5 inpainting (sd-legacy/stable-diffusion-inpainting), fp16
  sd2   — Stable Diffusion 2 inpainting (stable-diffusion-2-inpainting: наследник
          stable-diffusion-2-base, 512-inpainting-ema.ckpt; зеркало весов,
          перенесённых автором в архив sd-legacy), fp16
  lama  — big-lama (TorchScript, feed-forward inpainting без текстовой подсказки)

Запуск:  .venv/bin/python src/data/download_models.py
Результат: weights/<model>/ + weights/manifest.json (имена, размеры, sha256)
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, write_json  # noqa: E402

WEIGHTS = REPO / "weights"

REPOS = {
    "sd15": ("sd-legacy/stable-diffusion-inpainting", [
        "model_index.json", "*.json", "*/config.json", "scheduler/*",
        "tokenizer/*", "feature_extractor/*",
        "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/diffusion_pytorch_model.fp16.safetensors",
        "text_encoder/model.fp16.safetensors",
    ]),
    "sd2": ("alwold/stable-diffusion-2-inpainting", [
        "model_index.json", "*.json", "*/config.json", "scheduler/*",
        "tokenizer/*", "feature_extractor/*",
        "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/diffusion_pytorch_model.fp16.safetensors",
        "text_encoder/model.fp16.safetensors",
    ]),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    from huggingface_hub import snapshot_download
    import urllib.request
    import zipfile

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}

    for tag, (repo, patterns) in REPOS.items():
        dst = WEIGHTS / tag
        print(f"[{tag}] {repo} -> {dst}")
        snapshot_download(repo_id=repo, local_dir=dst, allow_patterns=patterns)
        manifest[tag] = {
            "repo": repo,
            "path": str(dst.relative_to(REPO)),
            "dtype": "float16",
            "files": {
                str(p.relative_to(dst)): {"size": p.stat().st_size, "sha256": sha256(p)}
                for p in sorted(dst.rglob("*"))
                if p.is_file() and p.suffix in {".safetensors", ".json"}
                and ".cache" not in p.parts and "safety_checker" not in p.parts
            },
        }

    # big-lama: TorchScript-веса больше не загружаются (torch>=2.16 удалил
    # torch.jit.load), поэтому используется ONNX-экспорт с фиксированным входом
    # 512x512; изображения дополняются до этого размера и обрезаются обратно.
    lama_dir = WEIGHTS / "lama"
    lama_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download
    onnx = Path(hf_hub_download("Carve/LaMa-ONNX", "lama_fp32.onnx",
                                local_dir=lama_dir))
    manifest["lama"] = {
        "repo": "Carve/LaMa-ONNX (экспорт официальных весов big-lama, advimman/lama)",
        "path": str(lama_dir.relative_to(REPO)),
        "dtype": "float32", "input": "1x3x512x512 (фиксированный)",
        "files": {onnx.name: {"size": onnx.stat().st_size, "sha256": sha256(onnx)}},
    }

    write_json(WEIGHTS / "manifest.json", manifest)
    print("готово:", WEIGHTS / "manifest.json")


if __name__ == "__main__":
    main()
