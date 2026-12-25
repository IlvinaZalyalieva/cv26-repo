
import os

os.environ.setdefault(
    "HF_HOME",
    r"D:\ML_cache\huggingface"
)

os.environ.setdefault(
    "HF_HUB_DOWNLOAD_TIMEOUT",
    "300"
)

from pathlib import Path

import torch

from PIL import Image

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig
)


MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

ROOT = Path(__file__).resolve().parents[2]


class QwenCaptioner:

    def __init__(self):

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")

        print("Preparing NF4 quantization...")

        # Четырёхбитное квантование весов
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )

        print("Loading Qwen processor...")

        self.processor = AutoProcessor.from_pretrained(
            MODEL_ID,
            min_pixels=128 * 28 * 28,
            max_pixels=256 * 28 * 28
        )

        print("Loading Qwen model...")

        self.model = (
            Qwen2_5_VLForConditionalGeneration
            .from_pretrained(
                MODEL_ID,
                quantization_config=quantization_config,
                torch_dtype=torch.float16,
                device_map={"": 0},
                attn_implementation="eager",
                use_safetensors=True
            )
        )

        self.model.eval()

        print("Qwen model loaded!")

        print(
            "GPU memory allocated:",
            round(
                torch.cuda.memory_allocated() / 1024**3,
                2
            ),
            "GB"
        )

    @torch.inference_mode()
    def generate_caption(self, image):

        image = image.convert("RGB")

        # Нейтральное описание без указания
        # на возможное наличие генеративной правки
        prompt = (
            "Describe the visible scene in one short English paragraph. "
            "Mention the main objects, their appearance, spatial "
            "relationships and background. "
            "Use no more than 35 words. "
            "Do not use lists or headings."
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt"
        )

        inputs = inputs.to("cuda")

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=77,
            do_sample=False,
            temperature=None
        )

        # Удаляем входной промпт из ответа
        generated_ids_trimmed = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(
                inputs.input_ids,
                generated_ids
            )
        ]

        caption = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        return caption.strip()


# ==========================================
# ПРОВЕРКА РАБОТОСПОСОБНОСТИ
# ==========================================

if __name__ == "__main__":

    print("Device:", torch.cuda.get_device_name(0))

    image_dir = (
        ROOT / "data" / "dataset" / "images" / "real"
    )

    image_path = next(
        iter(sorted(image_dir.glob("*.jpg")))
    )

    print("Test image:", image_path)

    model = QwenCaptioner()

    image = Image.open(image_path)

    print("Generating caption...")

    caption = model.generate_caption(image)

    print("\nCAPTION:")
    print(caption)

    print(
        "\nPeak GPU memory:",
        round(
            torch.cuda.max_memory_allocated() / 1024**3,
            2
        ),
        "GB"
    )

    print("\nQWEN MODEL OK")
