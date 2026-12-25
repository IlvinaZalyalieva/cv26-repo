
import os

# Храним веса моделей на диске D
os.environ.setdefault(
    "HF_HOME", r"D:\ML_cache\huggingface"
)

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import CLIPVisionModel


class CLIPEditDetector(nn.Module):

    def __init__(self):
        super().__init__()

        # Загружаем предобученный энкодер CLIP
        self.encoder = CLIPVisionModel.from_pretrained(
            "openai/clip-vit-large-patch14",
            torch_dtype=torch.float16,
            use_safetensors=True
        )

        # Замораживаем параметры CLIP
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.encoder.eval()

        # Параметры нормализации CLIP
        self.register_buffer(
            "mean",
            torch.tensor(
                [0.48145466, 0.4578275, 0.40821073]
            ).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.26862954, 0.26130258, 0.27577711]
            ).view(1, 3, 1, 1)
        )

        # Собственный обучаемый декодер
        self.decoder = nn.Sequential(

            nn.Conv2d(1024, 256, kernel_size=1),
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

        # Энкодер всегда остаётся в режиме оценки
        self.encoder.eval()

        return self

    def extract_features(self, images):

        # Нормализация входных изображений
        images = (images - self.mean) / self.std

        # Приведение к типу данных энкодера
        images = images.to(
            dtype=self.encoder.dtype
        )

        # Извлечение признаков без расчёта градиентов
        with torch.no_grad():

            outputs = self.encoder(
                pixel_values=images
            )

            # Убираем глобальный CLS-токен
            features = outputs.last_hidden_state[:, 1:, :]

        # Восстанавливаем пространственную структуру
        batch_size = features.shape[0]

        features = features.transpose(1, 2)

        features = features.reshape(
            batch_size, 1024, 16, 16
        )

        return features.float()

    def decode(self, features):

        # Получаем карту логитов
        logits = self.decoder(features)

        # Увеличиваем до размера исходного входа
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
    print("Loading CLIP...")

    model = CLIPEditDetector().to(device)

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

    # Тестовый батч из двух изображений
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
