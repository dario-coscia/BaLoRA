"""
Benchmark Full FT vs LoRA vs DoRA vs BaLoRA
ViT-Large on CIFAR10

Measures:
- Trainable Parameters
- Forward FLOPs
- Forward GPU Memory
- Backward GPU Memory
"""

import torch
import torch.nn as nn
import numpy as np

from torchvision import transforms
from torch.utils.data import DataLoader
from datasets import load_dataset
from PIL import Image

from transformers import (
    AutoModelForImageClassification,
    AutoImageProcessor
)

from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer

from fvcore.nn import FlopCountAnalysis

from balora.peft import add_balora_to_peft_model
from balora.loss import BaLoRAKLLoss
from inference_net import InferenceNetwork


# -----------------------------
# CONFIG
# -----------------------------

MODEL_NAME = "google/vit-large-patch16-224-in21k"
ENCODER_MODEL = "facebook/deit-base-distilled-patch16-224"

DATASET = "cifar10"

BATCH_SIZE = 32
NUM_RUNS = 10
WARMUP = 3

LORA_R = 8
LORA_ALPHA = 16
TARGET_MODULES = ["query", "value"]

DEVICE = "cuda"


# -----------------------------
# DATA
# -----------------------------

def get_dataloader(image_processor):

    size = image_processor.size["height"]

    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=image_processor.image_mean,
            std=image_processor.image_std
        )
    ])

    dataset = load_dataset(DATASET, split="test")

    def collate(batch):

        images = []
        labels = []

        for item in batch:

            img = item["img"]

            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)

            img = img.convert("RGB")
            img = transform(img)

            images.append(img)
            labels.append(item["label"])

        return {
            "pixel_values": torch.stack(images),
            "labels": torch.tensor(labels)
        }

    subset = dataset.select(range(BATCH_SIZE))
    return DataLoader(subset, batch_size=BATCH_SIZE, collate_fn=collate)


# -----------------------------
# MODEL SETUP
# -----------------------------

def setup_model(method):

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    base = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=10,
        ignore_mismatched_sizes=True
    )

    encoder = None

    if method != "full":

        config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            target_modules=TARGET_MODULES,
            bias="none",
            use_dora=(method == "dora"),
            modules_to_save=["classifier"]
        )

        model = get_peft_model(base, config)

        if method == "balora":

            kl_loss = BaLoRAKLLoss(prior_probability=0.1)

            model = add_balora_to_peft_model(model, kl_loss)

            n_layers = sum(
                isinstance(m, LoraLayer)
                for _, m in model.named_modules()
            )

            encoder = InferenceNetwork(
                model_name_or_path=ENCODER_MODEL,
                n_layers=n_layers,
                hidden_dim=256
            )

    else:

        model = base

        for p in model.parameters():
            p.requires_grad = True

    return model, encoder, processor


# -----------------------------
# FLOP WRAPPER
# -----------------------------

class FlopWrapper(nn.Module):

    def __init__(self, model, encoder):
        super().__init__()
        self.model = model
        self.encoder = encoder

    def forward(self, pixel_values, labels):

        if self.encoder is not None:
            print('yes')
            coeffs = self.encoder(pixel_values=pixel_values)

            self.model.scatter_coefficients(coeffs)

            out = self.model(
                pixel_values=pixel_values,
                labels=labels
            )

            kl = self.model.balora_kl_loss(coeffs)

            return out.loss + kl

        else:

            out = self.model(
                pixel_values=pixel_values,
                labels=labels
            )

            return out.loss


# -----------------------------
# PARAM COUNT
# -----------------------------

def count_params(model):

    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    total = sum(p.numel() for p in model.parameters())

    return trainable, total


# -----------------------------
# BENCHMARK
# -----------------------------

def benchmark(method):

    print(f"\nRunning {method.upper()}")

    model, encoder, processor = setup_model(method)

    model = model.to(DEVICE)
    if encoder:
        encoder = encoder.to(DEVICE)

    model.train()

    dataloader = get_dataloader(processor)

    batch = next(iter(dataloader))

    batch = {k: v.to(DEVICE) for k, v in batch.items()}

    flop_model = FlopWrapper(model, encoder)

    trainable, total = count_params(model)

    # FLOPs
    flops = FlopCountAnalysis(
        flop_model,
        (batch["pixel_values"], batch["labels"])
    ).total()

    # warmup
    for _ in range(WARMUP):

        out = flop_model(
            batch["pixel_values"],
            batch["labels"]
        )

        out.backward()

        model.zero_grad(set_to_none=True)

    fwd_mem = []
    bwd_mem = []

    for _ in range(NUM_RUNS):

        torch.cuda.reset_peak_memory_stats()

        out = flop_model(
            batch["pixel_values"],
            batch["labels"]
        )

        torch.cuda.synchronize()

        fwd_mem.append(torch.cuda.max_memory_allocated())

        torch.cuda.reset_peak_memory_stats()

        out.backward()

        torch.cuda.synchronize()

        bwd_mem.append(torch.cuda.max_memory_allocated())

        model.zero_grad(set_to_none=True)

    return {
        "trainable": trainable,
        "total": total,
        "flops": flops,
        "fwd_mem": np.mean(fwd_mem),
        "bwd_mem": np.mean(bwd_mem)
    }


# -----------------------------
# MAIN
# -----------------------------

def main():

    results = {}

    for method in ["full", "lora", "dora", "balora"]:
        results[method] = benchmark(method)

    print("\nRESULTS\n")

    print(
        f"{'Method':<10}"
        f"{'Trainable':<15}"
        f"{'FLOPs(G)':<12}"
        f"{'FwdMem(MB)':<12}"
        f"{'BwdMem(MB)':<12}"
    )

    for k, v in results.items():

        print(
            f"{k:<10}"
            f"{v['trainable']:<15,}"
            f"{v['flops']/1e9:<12.2f}"
            f"{v['fwd_mem']/1e6:<12.2f}"
            f"{v['bwd_mem']/1e6:<12.2f}"
        )


if __name__ == "__main__":
    main()