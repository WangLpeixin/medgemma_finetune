import argparse
import os
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.utils.quantization_config import BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

DEFAULT_DATA_ROOT = r"/data/your_dataset_root"
DEFAULT_BASE_MODEL_PATH = r"/data/medgemma_4b_it"
DEFAULT_OUTPUT_MODEL_PATH = r"/data/medgemma_4b_it_sft_lora"
DEFAULT_IMAGE_NAME = "image.png"
DEFAULT_PROMPT_TEMPLATE = "Please choose the best answer.\n{options}"
DEFAULT_CATEGORIES = "category_a,category_b,category_c"
DEFAULT_TRAIN_RATIO = 0.9
DEFAULT_SEED = 42
DEFAULT_NUM_TRAIN_EPOCHS = 3
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_GPU_ID = "0"


def set_cuda_device(gpu_id: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id


def get_device_map() -> Any:
    if torch.cuda.get_device_capability()[0] < 8:
        raise ValueError("GPU does not support bfloat16. Need Ampere or newer.")
    gpu_count = torch.cuda.device_count()
    if gpu_count > 1:
        return "auto"
    return {"": 0}


def build_options(categories: list[str]) -> dict[str, str]:
    options = {}
    for i, name in enumerate(categories):
        options[name] = f"{chr(65 + i)}: {name}"
    return options


def load_samples(data_root: str, categories: list[str], image_name: str) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    root = Path(data_root)
    for category in categories:
        category_dir = root / category
        if not category_dir.exists():
            raise FileNotFoundError(f"Category folder not found: {category_dir}")
        for sample_dir in category_dir.iterdir():
            if not sample_dir.is_dir():
                continue
            image_path = sample_dir / image_name
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            samples.append(
                {
                    "category_name": category,
                    "image_paths": [str(image_path)],
                }
            )
    if not samples:
        raise ValueError("No samples found.")
    return samples


def build_messages(example: dict[str, Any], prompt: str, answer: str) -> dict[str, Any]:
    content = [{"type": "image"}]
    content.append({"type": "text", "text": prompt})
    example["messages"] = [
        {"role": "user", "content": content},
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ]
    return example


def build_dataset(
    samples: list[dict[str, Any]],
    categories: list[str],
    prompt_template: str,
) -> Dataset:
    options = build_options(categories)
    option_str = "\n".join(options.values())
    prompt = prompt_template.format(options=option_str)

    dataset = Dataset.from_list(samples)

    def add_fields(example: dict[str, Any]) -> dict[str, Any]:
        category = example["category_name"]
        label = categories.index(category)
        answer = options[category]
        example["label"] = label
        example["answer"] = answer
        return build_messages(example, prompt, answer)

    return dataset.map(add_fields)


def split_dataset(dataset: Dataset, train_ratio: float, seed: int) -> tuple[Dataset, Dataset]:
    split = dataset.train_test_split(test_size=1 - train_ratio, seed=seed)
    return split["train"], split["test"]


def build_processor(model_path: str) -> AutoProcessor:
    processor = AutoProcessor.from_pretrained(model_path)
    processor.tokenizer.padding_side = "right"
    return processor


def build_model(model_path: str, device_map: Any) -> AutoModelForImageTextToText:
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_storage=torch.bfloat16,
    )
    model_kwargs = dict(
        attn_implementation="eager",
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        quantization_config=quantization_config,
    )
    return AutoModelForImageTextToText.from_pretrained(model_path, **model_kwargs)


def build_peft_config() -> LoraConfig:
    return LoraConfig(
        lora_alpha=16,
        lora_dropout=0.1,
        r=8,
        bias="none",
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
        modules_to_save=["lm_head", "embed_tokens"],
    )


def build_sft_config(output_dir: str, num_train_epochs: int, learning_rate: float) -> SFTConfig:
    return SFTConfig(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        optim="adamw_torch_fused",
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=10,
        save_only_model=False,
        eval_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_safetensors=True,
        ignore_data_skip=False,
        learning_rate=learning_rate,
        bf16=True,
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        push_to_hub=False,
        report_to=None,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_pin_memory=False,
        eval_accumulation_steps=1,
        dataloader_drop_last=False,
    )


def collate_fn(processor: AutoProcessor, examples: list[dict[str, Any]]) -> dict[str, Any]:
    texts = []
    images = []
    for example in examples:
        images.append([Image.open(f).convert("RGB") for f in example["image_paths"]])
        texts.append(
            processor.apply_chat_template(
                example["messages"], add_generation_prompt=False, tokenize=False
            ).strip()
        )

    batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
    labels = batch["input_ids"].clone()

    image_token_id = [
        processor.tokenizer.convert_tokens_to_ids(
            processor.tokenizer.special_tokens_map["boi_token"]
        )
    ]
    labels[labels == processor.tokenizer.pad_token_id] = -100
    labels[labels == image_token_id] = -100
    labels[labels == 262144] = -100
    batch["labels"] = labels
    return batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MedGemma fine-tuning (simplified)")
    parser.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--base-model-path", type=str, default=DEFAULT_BASE_MODEL_PATH)
    parser.add_argument("--output-model-path", type=str, default=DEFAULT_OUTPUT_MODEL_PATH)
    parser.add_argument("--image-name", type=str, default=DEFAULT_IMAGE_NAME)
    parser.add_argument("--prompt-template", type=str, default=DEFAULT_PROMPT_TEMPLATE)
    parser.add_argument(
        "--categories",
        type=str,
        default=DEFAULT_CATEGORIES,
        help="Comma-separated category names",
    )
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-train-epochs", type=int, default=DEFAULT_NUM_TRAIN_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--gpu-id", type=str, default=DEFAULT_GPU_ID)
    return parser.parse_args()


def train(args: argparse.Namespace) -> None:
    set_cuda_device(args.gpu_id)
    device_map = get_device_map()
    processor = build_processor(args.base_model_path)
    model = build_model(args.base_model_path, device_map)

    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    if not categories:
        raise ValueError("Categories cannot be empty.")
    samples = load_samples(args.data_root, categories, args.image_name)
    dataset = build_dataset(samples, categories, args.prompt_template)
    train_dataset, val_dataset = split_dataset(dataset, args.train_ratio, args.seed)

    trainer = SFTTrainer(
        model=model,
        args=build_sft_config(
            args.output_model_path, args.num_train_epochs, args.learning_rate
        ),
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        peft_config=build_peft_config(),
        processing_class=processor,
        data_collator=lambda ex: collate_fn(processor, ex),
    )

    try:
        trainer.train()
    finally:
        trainer.save_model(args.output_model_path)
        del model
        del trainer
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
