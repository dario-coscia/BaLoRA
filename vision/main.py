"""
Fine-tuning Vision Transformers with LoRA and BaLoRA
Supports: ViT-L/16, ViT-H/14 on multiple image classification datasets
Methods: LoRA, BaLoRA (Bayesian LoRA with inference network)
"""

import argparse
import os
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from PIL import Image

from torchmetrics.classification import (
    MulticlassCalibrationError,
    Accuracy
)
from torchmetrics import MetricCollection
import torch.nn.functional as F

from transformers import (
    AutoModelForImageClassification,
    AutoImageProcessor,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
)
from peft.tuners.lora import LoraLayer

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from tqdm.auto import tqdm
import numpy as np
from functools import partial

from balora.peft import add_balora_to_peft_model
from balora.loss import BaLoRAKLLoss

from inference_net import InferenceNetwork


logger = get_logger(__name__)


# Dataset configurations
DATASET_CONFIGS = {
    "imagenet-1k": {
        "hf_name": "imagenet-1k",
        "num_classes": 1000,
        "image_key": "image",
        "label_key": "label",
        "split_train": "train",
        "split_val": "validation",
    },
    "cifar10": {
        "hf_name": "cifar10",
        "num_classes": 10,
        "image_key": "img",
        "label_key": "label",
        "split_train": "train",
        "split_val": "test",
    },
    "cifar100": {
        "hf_name": "cifar100",
        "num_classes": 100,
        "image_key": "img",
        "label_key": "fine_label",
        "split_train": "train",
        "split_val": "test",
    },
    "oxford-pets": {
        "hf_name": "timm/oxford-iiit-pet",
        "num_classes": 37,
        "image_key": "image",
        "label_key": "label",
        "split_train": "train",
        "split_val": "test",
    },
    "oxford-flowers": {
        "hf_name": "nelorth/oxford-flowers",
        "num_classes": 102,
        "image_key": "image",
        "label_key": "label",
        "split_train": "train",
        "split_val": "test",
    },
}

# Model configurations
MODEL_CONFIGS = {
    "vit-large-patch16-224": "google/vit-large-patch16-224-in21k",
}

# Encoder configurations for BaLoRA inference network
ENCODER_CONFIGS = {
    "vit-large": "google/vit-large-patch16-224-in21k",
    "vit-medium": "facebook/deit-base-distilled-patch16-224",
    "vit-small": "facebook/deit-small-distilled-patch16-224",
    "vit-tiny": "facebook/deit-tiny-distilled-patch16-224",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune ViT with LoRA/BaLoRA on image classification")
    
    # Model arguments
    parser.add_argument(
        "--model_name",
        type=str,
        default="vit-large-patch16-224",
        choices=list(MODEL_CONFIGS.keys()),
        help="Which ViT model to use",
    )
    
    # Dataset arguments
    parser.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        choices=list(DATASET_CONFIGS.keys()),
        help="Which dataset to use for fine-tuning",
    )
    
    # Method: LoRA or BaLoRA
    parser.add_argument(
        "--peft_method",
        type=str,
        default="lora",
        choices=["lora", "dora", "balora"],
        help="PEFT method: 'lora', 'dora's or 'balora'",
    )
    
    # LoRA hyperparameters
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        nargs="+",
        default=["query", "value"],
        help="Target modules for LoRA",
    )
    
    # BaLoRA specific arguments
    parser.add_argument(
        "--encoder_model",
        type=str,
        default="vit-base",
        choices=list(ENCODER_CONFIGS.keys()),
        help="Encoder model for BaLoRA inference network",
    )
    parser.add_argument(
        "--prior_probability",
        type=float,
        default=0.1,
        help="Prior probability for BaLoRA KL loss (corresponds to dropout coefficient)",
    )
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size per device")
    parser.add_argument("--num_steps", type=int, default=10000, help="Number of training steps")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--kl_weight", type=float, default=1., help="KL weight")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Warmup ratio")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm")
    
    # Evaluation and checkpointing
    parser.add_argument("--log_steps", type=int, default=80, help="Evaluate every N steps")
    
    # Output arguments
    parser.add_argument("--output_dir", type=str, default="./outputs", help="Output directory")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    
    # Advanced options
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument(
        "--with_tracking",
        action="store_true",
        help="Enable W&B logging",
    )
    
    # Checkpoint loading for evaluation
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="",
        help="Path to checkpoint for evaluation",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Only run evaluation (requires --ckpt_path)",
    )
    
    args = parser.parse_args()
    
    # Validation
    if args.peft_method == "balora":
        args.lora_dropout = 0.0  # BaLoRA doesn't use dropout
    
    if args.eval_only and not args.ckpt_path:
        raise ValueError("--eval_only requires --ckpt_path")
    
    return args


def get_transforms(image_processor, is_train=True):
    """Get image transformations"""
    size = image_processor.size["height"] if isinstance(image_processor.size, dict) else image_processor.size
    
    if is_train:
        transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=image_processor.image_mean, std=image_processor.image_std),
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=image_processor.image_mean, std=image_processor.image_std),
        ])
    
    return transform


def collate_fn(batch, image_key, label_key, transform):
    """Custom collate function"""
    images = []
    labels = []
    
    for item in batch:
        image = item[image_key]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        image = transform(image)
        images.append(image)
        labels.append(item[label_key])
    
    return {
        "pixel_values": torch.stack(images),
        "labels": torch.tensor(labels),
    }

def evaluate(model, dataloader, accelerator, num_classes):
    """Evaluate model using torchmetrics with calibration metrics"""
    
    model.eval()
    
    # Setup metrics
    metric_dict = {
        'accuracy': Accuracy(task='multiclass', num_classes=num_classes),
        'calibration_error': MulticlassCalibrationError(num_classes=num_classes, n_bins=15, norm='l1'),  # ECE
    }
    
    metrics = MetricCollection(metric_dict)
    metrics = metrics.to(accelerator.device)
    
    # For NLL calculation
    total_loss = 0.0
    num_batches = 0
    num_samples = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", disable=not accelerator.is_local_main_process):
            labels = batch["labels"]
            outputs = model(**batch)
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss
            logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
            probs = F.softmax(logits, dim=-1)
            
            # Gather for metrics
            preds, labels_gathered, probs_gathered = accelerator.gather_for_metrics(
                (logits, labels, probs)
            )
            
            # Update metrics with probabilities for calibration
            metrics.update(probs_gathered, labels_gathered)
            
            # Accumulate losses
            total_loss += loss.item()
            num_samples += labels_gathered.size(0)
            num_batches += 1
    
    # Compute final metrics
    computed_metrics = metrics.compute()
    
    result = {
        "nll": total_loss / num_samples,
        "accuracy": computed_metrics['accuracy'].item(),
        "ece": computed_metrics['calibration_error'].item(),  # Expected Calibration Error
    }
    
    # Reset metrics for next evaluation
    metrics.reset()
    
    return result


class WrappedModel(nn.Module):
    """Wrapper to handle LoRA model with optional BaLoRA inference network"""
    def __init__(self, model, encoder_model=None):
        super().__init__()
        self.model = model
        self.encoder_model = encoder_model
    
    def forward(self, **kwargs):
        output_dict = {}
        
        if self.encoder_model is not None:
            # BaLoRA: predict coefficients and scatter to LoRA layers
            coefficients = self.encoder_model(**kwargs)
            self.model.scatter_coefficients(coefficients)
            
            # Forward pass
            outputs = self.model(**kwargs)
            
            # Compute KL loss
            kl_loss = self.model.balora_kl_loss(coefficients)
            
            output_dict["loss"] = outputs.loss
            output_dict["logits"] = outputs.logits
            output_dict["kl_loss"] = kl_loss
        else:
            # Standard LoRA
            outputs = self.model(**kwargs)
            output_dict["loss"] = outputs.loss
            output_dict["logits"] = outputs.logits
            output_dict["kl_loss"] = torch.tensor(0.0, device=outputs.loss.device)
        
        return output_dict


def main():
    args = parse_args()
    
    # Initialize accelerator
    if args.with_tracking:
        accelerator = Accelerator(
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            mixed_precision="bf16",
            log_with="wandb",
            project_dir=args.output_dir,
        )
    else:
        accelerator = Accelerator(
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            mixed_precision="bf16",
        )
    
    # Set seed
    set_seed(args.seed)
    
    # Create output directory
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()
    
    # Get dataset config
    dataset_config = DATASET_CONFIGS[args.dataset]
    num_classes = dataset_config["num_classes"]
    
    # Load model and processor
    model_name = MODEL_CONFIGS[args.model_name]
    
    accelerator.print(f"Loading base model: {model_name}")
    image_processor = AutoImageProcessor.from_pretrained(model_name)
    
    base_model = AutoModelForImageClassification.from_pretrained(
        model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    
    # set up lora
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules,
        bias="none",
        inference_mode=False,
        modules_to_save=["classifier"],
        use_dora=True if args.peft_method == "dora" else False
    )
    
    model = get_peft_model(base_model, peft_config)
    
    # Setup BaLoRA if needed
    encoder_model = None
    if args.peft_method == "balora":
        # Add BaLoRA to PEFT model
        kl_loss_fn = BaLoRAKLLoss(prior_probability=args.prior_probability)
        model = add_balora_to_peft_model(model, kl_loss_fn)
        
        # Create inference network
        n_lora_layers = sum(1 for _, module in model.named_modules() if isinstance(module, LoraLayer))
        encoder_model_name = ENCODER_CONFIGS[args.encoder_model]
        
        encoder_model = InferenceNetwork(
            model_name_or_path=encoder_model_name,
            n_layers=n_lora_layers,
            hidden_dim=256,
            load_in_8bit=True,
        )

    
    # Wrap model
    model = WrappedModel(model, encoder_model)
    
    # Print trainable parameters
    trainable_params = 0
    all_params = 0
    for _, param in model.model.named_parameters():
        num_params = param.numel()
        all_params += num_params
    for _, param in model.named_parameters():
        if param.requires_grad:
            num_params = param.numel()
            trainable_params += num_params
    percent = 100 * trainable_params / all_params

    print("========================================")
    print(f"Total parameters:      {all_params:,}")
    print(f"Trainable parameters:  {trainable_params:,}")
    print(f"Trainable percentage:  {percent:.4f}%")
    print("========================================")

    if args.eval_only:
        # Load checkpoint and evaluate
        accelerator.print(f"\nLoading checkpoint from {args.ckpt_path}")
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        model = PeftModel.from_pretrained(
            base_model,
            args.ckpt_path,
            device_map={"": device},
        )
        if args.peft_method == "balora":
            model = add_balora_to_peft_model(model)
            posterior_path = os.path.join(args.ckpt_path, "posterior_model.pt")
            encoder_model.load_state_dict(torch.load(posterior_path, map_location="cpu"), strict=False)
        else:
            encoder_model = None
        model = WrappedModel(model, encoder_model)
        
        # Load datasets for evaluation
        accelerator.print(f"Loading dataset: {args.dataset}")
        val_dataset = load_dataset(
            dataset_config["hf_name"],
            split=dataset_config["split_val"],
            trust_remote_code=True,
        )
        
        val_transform = get_transforms(image_processor, is_train=False)
        val_collate_fn = partial(
            collate_fn,
            image_key=dataset_config["image_key"],
            label_key=dataset_config["label_key"],
            transform=val_transform,
        )
        
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=val_collate_fn,
            num_workers=args.dataloader_num_workers,
        )
        
        model, val_dataloader = accelerator.prepare(model, val_dataloader)
        
        # Evaluate
        eval_metrics = evaluate(model, val_dataloader, accelerator, num_classes)
        
        accelerator.print("\n" + "=" * 50)
        accelerator.print("Evaluation Results:")
        accelerator.print(f"  Loss: {eval_metrics['nll']:.4f}")
        accelerator.print(f"  Accuracy: {eval_metrics['accuracy']:.4f}")
        accelerator.print(f"  ECE: {eval_metrics['ece']:.4f}")
        accelerator.print("=" * 50)
        accelerator.log({
                        "test/loss": eval_metrics["nll"],
                        "test/accuracy": eval_metrics["accuracy"],
                        "test/ece": eval_metrics["ece"],
        })
        
        return
    
    # Load datasets
    accelerator.print(f"\nLoading dataset: {args.dataset}")
    
    if args.dataset == "imagenet-1k":
        train_dataset = load_dataset(
            dataset_config["hf_name"],
            split=dataset_config["split_train"],
            streaming=True,
            trust_remote_code=True,
        )
        val_dataset = load_dataset(
            dataset_config["hf_name"],
            split=dataset_config["split_val"],
            streaming=True,
            trust_remote_code=True,
        )
    else:
        train_dataset = load_dataset(
            dataset_config["hf_name"],
            split=dataset_config["split_train"],
            trust_remote_code=True,
        )
        val_dataset = load_dataset(
            dataset_config["hf_name"],
            split=dataset_config["split_val"],
            trust_remote_code=True,
        )
    
    # Create transforms and dataloaders
    train_transform = get_transforms(image_processor, is_train=True)
    val_transform = get_transforms(image_processor, is_train=False)
    
    train_collate_fn = partial(
        collate_fn,
        image_key=dataset_config["image_key"],
        label_key=dataset_config["label_key"],
        transform=train_transform,
    )
    
    val_collate_fn = partial(
        collate_fn,
        image_key=dataset_config["image_key"],
        label_key=dataset_config["label_key"],
        transform=val_transform,
    )
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True if args.dataset != "imagenet-1k" else None,
        collate_fn=train_collate_fn,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=val_collate_fn,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
    )
    
    # Optimizer
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate)
    
    # Scheduler
    max_train_steps = args.num_steps
    num_warmup_steps = int(max_train_steps * args.warmup_ratio)
    
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=max_train_steps,
    )
    
    # Prepare with accelerator
    model, optimizer, train_dataloader, val_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, val_dataloader, lr_scheduler
    )
    
    # Training info
    accelerator.print("\n" + "=" * 60)
    accelerator.print("Training Configuration:")
    accelerator.print(f"  Method: {args.peft_method.upper()}")
    accelerator.print(f"  Model: {args.model_name}")
    accelerator.print(f"  Dataset: {args.dataset} ({num_classes} classes)")
    accelerator.print(f"  Num steps: {args.num_steps}")
    accelerator.print(f"  Batch size per device: {args.batch_size}")
    accelerator.print(f"  Total batch size: {args.batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
    accelerator.print(f"  Learning rate: {args.learning_rate}")
    accelerator.print(f"  Total optimization steps: {max_train_steps}")
    accelerator.print("=" * 60 + "\n")
    
    # Initialize tracking
    if args.with_tracking:
        run_name = f"{args.dataset}_{args.peft_method}_r{args.lora_r}_seed{args.seed}"
        accelerator.init_trackers(
            project_name="FinetuneViT-Classification",
            config=vars(args),
            init_kwargs={"wandb": {"entity": "dario-coscia-1", "name": run_name}}
        )
    
    # Training loop
    global_step = 0
    
    progress_bar = tqdm(range(max_train_steps), disable=not accelerator.is_local_main_process)
    
    while global_step < max_train_steps:
        model.train()
        
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                outputs = model(**batch)
                nll_loss = outputs["loss"]
                kl_loss = outputs["kl_loss"]
                
                # Total loss
                loss = nll_loss + args.kl_weight * kl_loss
                
                accelerator.backward(loss)
                
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
            
            if accelerator.sync_gradients:
                global_step += 1
                progress_bar.update(1)
                progress_bar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                })
                
                # Evaluation
                if global_step % args.log_steps == 0 and args.with_tracking:
                    accelerator.log({
                        "train/nll_loss": nll_loss.detach().cpu().float(),
                        "train/kl_loss": kl_loss.detach().cpu().float(),
                        "train/total_loss": loss.detach().cpu().float(),
                        "train/lr": lr_scheduler.get_last_lr()[0],
                        "step": global_step,
                    })
                    
    if accelerator.is_main_process:
        if args.peft_method == "balora":
            model.model.save_pretrained(args.output_dir + "/ckpt/", model.encoder_model)
        else:
            model.model.save_pretrained(args.output_dir + "/ckpt/")
        image_processor.save_pretrained(args.output_dir + "/ckpt/")

    # Final evaluation
    accelerator.print("\n" + "=" * 50)
    accelerator.print("Final Evaluation")
    
    final_metrics = evaluate(model, val_dataloader, accelerator, num_classes)
    
    accelerator.print(f"Final Validation Loss: {final_metrics['nll']:.4f}")
    accelerator.print(f"Final Validation Accuracy: {final_metrics['accuracy']:.4f}")
    accelerator.print(f"Final Validation ECE: {final_metrics['ece']:.4f}")
    accelerator.print("=" * 50)
    accelerator.log(
        {
        "eval/loss": final_metrics["nll"],
        "eval/accuracy": final_metrics["accuracy"],
        "eval/ece": final_metrics["ece"],
        }
    )

    if args.with_tracking:
        accelerator.end_training()


if __name__ == "__main__":
    main()