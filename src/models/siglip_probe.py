import os

os.environ.setdefault(
    "HF_HOME", r"D:\ML_cache\huggingface"
)

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import SiglipVisionModel, SiglipVisionConfig
from huggingface_hub import hf_hub_download
from safetensors import safe_open


class SigLIPEditDetector(nn.Module):

    def __init__(self):
        super().__init__()

        # Загружаем предобученный энкодер SigLIP
        model_id = "google/siglip-so400m-patch14-224"

        print("Loading SigLIP configuration...")

        config = SiglipVisionConfig.from_pretrained(
            model_id,
            local_files_only=True
        )

        print("Creating vision encoder...")

        self.encoder = SiglipVisionModel(config).half()

        print("Finding local weights...")

        weights_path = hf_hub_download(
            repo_id=model_id,
            filename="model.safetensors",
            local_files_only=True
        )

        print("Loading tensors one by one...")

        target_state = self.encoder.state_dict()

        loaded = 0

        with safe_open(
                weights_path,
                framework="np"
        ) as file:

            with torch.no_grad():

                for key in target_state:

                    if key not in file.keys():
                        raise KeyError(
                            f"Missing weight: {key}"
                        )

                    array = file.get_tensor(key)

                    tensor = torch.from_numpy(
                        array.copy()
                    )

                    target_state[key].copy_(tensor)

                    del array
                    del tensor

                    loaded += 1

                    if loaded % 50 == 0:
                        print(
                            f"Loaded {loaded}/{len(target_state)} tensors"
                        )

        print(f"Loaded tensors: {loaded}")

        del target_state

        print("SigLIP weights loaded successfully!")

        # Замораживаем параметры энкодера
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.encoder.eval()

        # Размерность признаков SigLIP
        hidden_size = self.encoder.config.hidden_size

        # Нормализация изображений для SigLIP
        self.register_buffer(
            "mean",
            torch.tensor(
                [0.5, 0.5, 0.5]
            ).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.5, 0.5, 0.5]
            ).view(1, 3, 1, 1)
        )

        # Собственный обучаемый декодер
        self.decoder = nn.Sequential(

            nn.Conv2d(hidden_size, 256, kernel_size=1),
            nn.GroupNorm(16, 256),
            nn.GELU(),

            nn.Conv2d(
                256, 128,
                kernel_size=3,
                padding=1
            ),
            nn.GroupNorm(8, 128),
            nn.GELU(),

            nn.Conv2d(
                128, 64,
                kernel_size=3,
                padding=1
            ),
            nn.GroupNorm(8, 64),
            nn.GELU(),

            nn.Conv2d(64, 1, kernel_size=1)
        )

    def train(self, mode=True):

        super().train(mode)

        self.encoder.eval()

        return self

    def extract_features(self, images):

        # Нормализация входных изображений
        images = (images - self.mean) / self.std

        images = images.to(
            dtype=self.encoder.dtype
        )

        # Извлечение пространственных признаков
        with torch.no_grad():

            outputs = self.encoder(
                pixel_values=images
            )

            features = outputs.last_hidden_state

        batch_size = features.shape[0]
        hidden_size = features.shape[2]

        grid_size = int(features.shape[1] ** 0.5)

        assert grid_size ** 2 == features.shape[1]

        features = features.transpose(1, 2)

        features = features.reshape(
            batch_size,
            hidden_size,
            grid_size,
            grid_size
        )

        return features.float()

    def decode(self, features):

        logits = self.decoder(features)

        logits = F.interpolate(
            logits,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        return logits

    def forward(self, images):

        features = self.extract_features(images)

        logits = self.decode(features)

        return logits


if __name__ == "__main__":

    device = torch.device("cuda")

    print("Device:", device)
    print("Loading SigLIP...")

    model = SigLIPEditDetector().to(device)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_params)
    print("Trainable parameters:", trainable_params)

    images = torch.rand(
        2, 3, 224, 224,
        device=device
    )

    model.eval()

    with torch.no_grad():

        logits = model(images)
        probabilities = torch.sigmoid(logits)

    print("Input shape:", images.shape)
    print("Output shape:", probabilities.shape)

    assert probabilities.shape == (2, 1, 224, 224)

    print(
        "GPU memory allocated:",
        round(torch.cuda.memory_allocated() / 1024**3, 2),
        "GB"
    )

    print("MODEL OK")