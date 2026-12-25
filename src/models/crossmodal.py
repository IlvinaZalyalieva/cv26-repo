
import os

os.environ.setdefault(
    "HF_HOME",
    r"D:\ML_cache\huggingface"
)

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from PIL import Image

from transformers import CLIPModel, CLIPProcessor


ROOT = Path(__file__).resolve().parents[2]

MODEL_ID = "openai/clip-vit-large-patch14"

GRID_SIZE = 4


class CrossModalExtractor:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        print("Loading CLIP multimodal encoder...")

        self.processor = CLIPProcessor.from_pretrained(
            MODEL_ID
        )

        self.model = CLIPModel.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            use_safetensors=True
        ).to(self.device)

        self.model.eval()

        for param in self.model.parameters():
            param.requires_grad = False

        print("Cross-modal encoder loaded!")

    def make_regions(self, image):

        width, height = image.size

        regions = []

        for row in range(GRID_SIZE):

            for col in range(GRID_SIZE):

                x1 = col * width // GRID_SIZE
                y1 = row * height // GRID_SIZE

                x2 = (col + 1) * width // GRID_SIZE
                y2 = (row + 1) * height // GRID_SIZE

                region = image.crop(
                    (x1, y1, x2, y2)
                )

                regions.append(region)

        return regions

    @torch.inference_mode()
    def extract(self, image, caption):

        image = image.convert("RGB")

        regions = self.make_regions(image)

        # Полное изображение и его области

        image_inputs = self.processor(
            images=[image] + regions,
            return_tensors="pt"
        )

        pixels = image_inputs["pixel_values"].to(
            device=self.device,
            dtype=self.model.dtype
        )

        image_features = self.model.get_image_features(
            pixel_values=pixels
        ).float()

        image_features = F.normalize(
            image_features,
            dim=-1
        )

        global_feature = image_features[0]

        region_features = image_features[1:]

        # Текстовое описание Qwen

        text_inputs = self.processor(
            text=[caption],
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt"
        ).to(self.device)

        text_feature = self.model.get_text_features(
            **text_inputs
        ).float()

        text_feature = F.normalize(
            text_feature,
            dim=-1
        )[0]

        # Признак 1:
        # сходство области с полным изображением

        visual_similarity = (
            region_features @ global_feature
        )

        # Признак 2:
        # сходство области с текстом

        text_similarity = (
            region_features @ text_feature
        )

        # Признак 3:
        # отклонение от среднего вектора областей

        mean_feature = region_features.mean(
            dim=0
        )

        deviation = torch.linalg.vector_norm(
            region_features - mean_feature,
            dim=-1
        )

        features = torch.stack(
            [
                visual_similarity,
                text_similarity,
                deviation
            ],
            dim=-1
        )

        return features.reshape(
            GRID_SIZE,
            GRID_SIZE,
            3
        ).cpu()


# ==========================================
# ПРОВЕРКА РАБОТОСПОСОБНОСТИ
# ==========================================

if __name__ == "__main__":

    captions_path = (
        ROOT
        / "results"
        / "crossmodal"
        / "captions.jsonl"
    )

    with open(
        captions_path,
        encoding="utf-8"
    ) as file:

        record = json.loads(file.readline())

    image_path = (
        ROOT
        / "data"
        / "dataset"
        / record["file"]
    )

    print("Image:", image_path)

    print("Caption:", record["caption"])

    extractor = CrossModalExtractor()

    with Image.open(image_path) as image:

        features = extractor.extract(
            image,
            record["caption"]
        )

    print("Features shape:", features.shape)

    print("Visual similarity:")
    print(features[:, :, 0])

    print("Text similarity:")
    print(features[:, :, 1])

    print("Deviation:")
    print(features[:, :, 2])

    assert features.shape == (4, 4, 3)

    assert torch.isfinite(features).all()

    if torch.cuda.is_available():

        print(
            "Peak GPU memory:",
            round(
                torch.cuda.max_memory_allocated()
                / 1024**3,
                2
            ),
            "GB"
        )

    print("CROSSMODAL MODEL OK")
