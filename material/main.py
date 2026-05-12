"""
Fine-tuning MOFTransformers with LoRA, DoRA and BaLoRA.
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

from scipy.stats import spearmanr

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from tqdm.auto import tqdm
import numpy as np
from functools import partial

from moftransformer.datamodules import Datamodule

from balora.peft import add_balora_to_peft_model
from balora.loss import BaLoRAKLLoss

from model import MoFTransformer, InferenceNetwork
from config import QMOFBandgapConfig, QMOFBandgapDatasetConfig


logger = get_logger(__name__)



def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune MOF Transformer with LoRA/DoRA/BaLoRA.")
    
    # Model arguments
    parser.add_argument(
        "--model_name",
        type=str,
        default="pmtranformer",
        choices=["moftransformer", "pmtransformer"],
        help="Which MOF transformer model to use",
    )
    
    # Dataset arguments
    parser.add_argument(
        "--dataset",
        type=str,
        default="bandgap",
        choices=["bandgap"],
        help="Which dataset to use for fine-tuning",
    )
    
    # Method: LoRA or BaLoRA
    parser.add_argument(
        "--peft_method",
        type=str,
        default="lora",
        choices=["full", "ensemble", "ensemble_lora", "ensemble_dora", "lora", "dora", "balora"],
        help="PEFT method: 'lora', 'dora', 'balora', 'ensemble', 'ensemble_lora', 'ensemble_dora'",
    )
    
    # LoRA hyperparameters
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        nargs="+",
        default=r".*\.(mlp\.fc\d)",
        help="Target modules for LoRA",
    )
    
    # BaLoRA specific arguments
    parser.add_argument(
        "--prior_probability",
        type=float,
        default=0.1,
        help="Prior probability for BaLoRA KL loss (corresponds to dropout coefficient)",
    )
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size per device")
    parser.add_argument("--num_epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--kl_weight", type=float, default=1., help="KL weight")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Warmup ratio")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm")
    
    # Evaluation and checkpointing
    parser.add_argument("--log_steps", type=int, default=1, help="Evaluate every N steps")
    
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
        help="Path to save checkpoints or load for evaluation",
    )
    parser.add_argument(
        "--ensemble_ckpt_paths",
        nargs="+", 
        type=str,
        default=None,
        help="Path to ensemble checkpoints.",
    )
    parser.add_argument(
        "--pretrained_ckpt_path",
        type=str,
        help="Path to pretrained checkpoints",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        help="Path to dataset for training",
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
    
    if args.eval_only:
        if not (args.ckpt_path or args.ensemble_ckpt_paths):
            raise ValueError("--eval_only requires --ckpt_path or --ensemble_ckpt_paths")

    _ensemble_methods = ("ensemble", "ensemble_lora", "ensemble_dora")
    if args.peft_method in _ensemble_methods and not args.eval_only:
        raise ValueError(f"--peft_method={args.peft_method} can be used only for evaluation.")
    
    args.pretrained_ckpt_path = (args.pretrained_ckpt_path or "") + f"/{args.model_name}.ckpt"
    return args


class WrappedModel(nn.Module):
    """Wrapper to handle LoRA model with optional BaLoRA inference network"""
    def __init__(self, model, encoder_model=None):
        super().__init__()
        self.model = model
        self.encoder_model = encoder_model
    
    def predict(self, batch):
        if self.encoder_model is not None:
            # BaLoRA: predict coefficients and scatter to LoRA layers
            coefficients = self.encoder_model(batch)
            self.model.scatter_coefficients(coefficients)
        return self.model.predict(batch)

    def forward(self, batch):
        
        if self.encoder_model is not None:
            # BaLoRA: predict coefficients and scatter to LoRA layers
            coefficients = self.encoder_model(batch)
            self.model.scatter_coefficients(coefficients)

        # Forward pass
        outputs = self.model.loss(batch)

        if self.encoder_model is not None:
            outputs["kl_loss"] = self.model.balora_kl_loss(coefficients)
        else:
            outputs["kl_loss"] = 0
        
        return outputs

class Ensemble(nn.Module):
    """Wrapper to handle ensembles"""
    def __init__(self, models):
        super().__init__()
        self.models = models
    
    def predict(self, batch):
        prediction = [m.predict(batch)["prediction"].cpu() for m in self.models]
        prediction = torch.stack(prediction, dim=0)
        return {"prediction" : prediction.mean(0), "var" : prediction.var(0)}
    
@torch.no_grad()
def evaluate(model, dataloader, accelerator, peft_method, max_mc_steps=100):
    """Evaluate model"""
    is_balora = getattr(model, "encoder_model", None) is not None
    results = {}

    _ensemble_methods = ("ensemble", "ensemble_lora", "ensemble_dora")

    # MAP evaluation
    model.eval()
    predictions = []
    targets = []
    if peft_method in _ensemble_methods:
        var = []
    for batch in dataloader:
        outputs = model.predict(batch)
        predicted = outputs["prediction"].cpu()
        predictions.append(predicted)
        target = torch.tensor(batch["target"], device='cpu', dtype=predicted.dtype).reshape(predicted.shape)
        targets.append(target.cpu())
        if peft_method in _ensemble_methods:
            var.append(outputs["var"].cpu())
    predictions = torch.cat(predictions, dim=0)
    targets = torch.cat(targets, dim=0)
    results["MAE@eval"] = (predictions - targets).abs().mean()
    results["MSE@eval"] = (predictions - targets).pow(2).mean()
    if peft_method != "balora" and peft_method not in _ensemble_methods:
        return results

    # MC evaluations
    if peft_method not in _ensemble_methods:
        model.train()
        predictions = []
        for batch in dataloader:
            outputs = [model.predict(batch)["prediction"].cpu() for _ in range(max_mc_steps)]
            predictions.append(torch.stack(outputs, dim=0))
        predictions = torch.cat(predictions, dim=1)
        mean = predictions.mean(dim=0)
        var = predictions.var(dim=0)
    else:
        mean = predictions
        var = torch.cat(var, dim=0)

    results[f"MAE@mc_steps"] = (mean - targets).abs().mean()
    results[f"MSE@mc_steps"] = (mean - targets).pow(2).mean()
    results[f"Corr@mc_steps"] = spearmanr((mean - targets).pow(2).flatten(), var.flatten()).statistic
    np.savez(
        f"corr_data_{peft_method}_111.npz",
        squared_errors=(mean - targets).pow(2).flatten().numpy(),
        variance=var.flatten().numpy(),
        mean=mean.numpy(),
        targets=targets.numpy(),
        predictions=predictions.numpy()
    )
    return results

def _load_peft_ensemble(base_model_cls, model_config, ckpt_paths, device, use_dora=False):
    """Load multiple PEFT (LoRA/DoRA) checkpoints and return an Ensemble."""
    models = []
    for ckpt_path in ckpt_paths:
        peft_model = PeftModel.from_pretrained(
            # Each member needs its own base model instance to avoid weight sharing
            MoFTransformer(config=model_config),
            ckpt_path,
            device_map={"": device},
        )
        peft_model.to(device)
        models.append(peft_model)
    return Ensemble(models)

def main():
    args = parse_args()
    
    # Initialize accelerator
    if args.with_tracking:
        accelerator = Accelerator(
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            log_with="wandb",
            project_dir=args.output_dir,
        )
    else:
        accelerator = Accelerator(
            gradient_accumulation_steps=args.gradient_accumulation_steps,
        )
    
    # Set seed
    set_seed(args.seed)
    
    # Create output directory
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()
    
    # Get dataset config
    if args.dataset == "bandgap":
        dataset_config = QMOFBandgapDatasetConfig(root_dataset=args.dataset_path)
        model_config = QMOFBandgapConfig(load_path=args.pretrained_ckpt_path, drop_rate=0.1 if args.peft_method != "balora" else 0)
    else:
        raise NotImplementedError("dataset not implemented.")

    dm = Datamodule(dataset_config)
    dm.setup("fit")
    dm.setup("test")
    train_dataloader = dm.train_dataloader()
    val_dataloader = dm.val_dataloader()
    test_dataloader  =  dm.test_dataloader()

    # Load model and processor
    accelerator.print(f"Loading MoFTransformer from {args.pretrained_ckpt_path}")
    base_model = MoFTransformer(config=model_config)

    # set up lora
    if args.peft_method not in ("full", "ensemble", "ensemble_lora", "ensemble_dora"):
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=args.lora_target_modules,
            bias="none",
            inference_mode=False,
            modules_to_save=["head"],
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
            n_balora_layers = sum(1 for _, module in model.named_modules() if isinstance(module, LoraLayer))
            encoder_model = InferenceNetwork(
                n_balora_layers=n_balora_layers,
                graph_embeddings=base_model.graph_embeddings,
                volume_embeddings=base_model.volume_embeddings
            )
    elif args.peft_method == "full": # full finetuning
        model = base_model
        encoder_model = None
        for param in model.parameters():
            param.requires_grad = True
    else:
        # ensemble / ensemble_lora / ensemble_dora — training not supported, skip model setup
        model = None
        encoder_model = None

    if model is not None:
        # Wrap model
        model = WrappedModel(model, encoder_model)
        
        # Print trainable parameters
        trainable_params = 0
        all_params = 0
        for _, param in model.model.named_parameters():
            num_params = param.numel()
            all_params += num_params
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(name)
                num_params = param.numel()
                trainable_params += num_params
        percent = 100 * trainable_params / all_params

        print("========================================")
        print(f"Total parameters:      {all_params:,}")
        print(f"Trainable parameters:  {trainable_params:,}")
        print(f"Trainable percentage:  {percent:.4f}%")
        print("========================================")

    # Initialize tracking
    if args.with_tracking:
        run_name = f"{args.dataset}_{args.peft_method}"
        accelerator.init_trackers(
            project_name="FinetuneMOFTransformer-PropertyPrediction",
            config=vars(args),
            init_kwargs={"wandb": {"entity": "dario-coscia-1", "name": run_name}}
        )
        
    if not args.eval_only:
        
        # Optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        
        # Scheduler
        max_train_steps = int(args.num_epochs * len(train_dataloader) / args.gradient_accumulation_steps)
        num_warmup_steps = int(max_train_steps * args.warmup_ratio)
        args.log_steps = int(args.log_steps * len(train_dataloader) / args.gradient_accumulation_steps)
        lr_scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=max_train_steps,
        )
        
        # Prepare with accelerator
        model, optimizer, train_dataloader, val_dataloader, test_dataloader, lr_scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, val_dataloader, test_dataloader, lr_scheduler
        )
        
        # Training info
        accelerator.print("\n" + "=" * 60)
        accelerator.print("Training Configuration:")
        accelerator.print(f"  Method: {args.peft_method.upper()}")
        accelerator.print(f"  Model: {args.model_name}")
        accelerator.print(f"  Num steps: {max_train_steps}")
        accelerator.print(f"  Batch size per device: {args.batch_size}")
        accelerator.print(f"  Total batch size: {args.batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
        accelerator.print(f"  Learning rate: {args.learning_rate}")
        accelerator.print(f"  Total optimization steps: {max_train_steps}")
        accelerator.print("=" * 60 + "\n")
        
        # Training loop
        global_step = 0
        best_val_loss = float("inf")
        
        progress_bar = tqdm(range(max_train_steps), disable=not accelerator.is_local_main_process)
        epoch = 0
        while global_step < max_train_steps:
            model.train()
            epoch+=1 
            print(f'Epoch {epoch}')
            for step, batch in enumerate(train_dataloader):
                with accelerator.accumulate(model):
                    outputs = model(batch)
                    mof_loss = outputs["loss"]
                    kl_loss = outputs["kl_loss"]
                    
                    # Total loss
                    loss = mof_loss + args.kl_weight * kl_loss
                    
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
                        "kl_loss": f"{kl_loss:.4f}",
                    })
                    
                    # Evaluation
                    if global_step % args.log_steps == 0 and args.with_tracking:
                        with torch.no_grad():
                            model.eval()
                            total_loss = 0
                            count = 0
                            for batch in val_dataloader:
                                output = model(batch)
                                total_loss += output["loss"]
                                count += len(batch["uni_idx"])
                        accelerator.log({
                            "train/loss": mof_loss.detach().cpu().float(),
                            "train/kl_loss": kl_loss.detach().cpu().float() if not isinstance(kl_loss, int) else kl_loss,
                            "train/total_loss": loss.detach().cpu().float(),
                            "train/lr": lr_scheduler.get_last_lr()[0],
                            "eval/loss" : total_loss / count,
                            "step": global_step,
                        })
                        if total_loss / count < best_val_loss:
                            if args.peft_method == "balora":
                                model.model.save_pretrained(args.output_dir + "/ckpt/", model.encoder_model)
                            elif args.peft_method == "full":
                                # Save the full model state dict (unwrap from accelerator first)
                                unwrapped = accelerator.unwrap_model(model)
                                # Create checkpoint directory if it doesn't exist
                                ckpt_dir = args.output_dir + "ckpt/"
                                os.makedirs(ckpt_dir, exist_ok=True)
                                torch.save(
                                    unwrapped.model.state_dict(),
                                    args.output_dir + "ckpt/full_model.pt",
                                )
                            else:
                                model.model.save_pretrained(args.output_dir + "/ckpt/")
                        model.train()

    # ------------------------------------------------------------------ #
    # Load checkpoint and evaluate
    # ------------------------------------------------------------------ #
    accelerator.print(f"\nLoading checkpoint from {args.ckpt_path or args.ensemble_ckpt_paths}")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if args.peft_method == "ensemble_lora":
        model = _load_peft_ensemble(MoFTransformer, model_config, args.ensemble_ckpt_paths, device, use_dora=False)
    elif args.peft_method == "ensemble_dora":
        model = _load_peft_ensemble(MoFTransformer, model_config, args.ensemble_ckpt_paths, device, use_dora=True)
    elif args.peft_method == "ensemble":
        model = MoFTransformer(config=model_config)
        full_ckpt_paths = args.ensemble_ckpt_paths
        models = []
        for full_ckpt_path in full_ckpt_paths:
            state_dict = torch.load(full_ckpt_path, map_location=device)
            model.load_state_dict(state_dict)
            model.to(device)
            models.append(model)
        model = Ensemble(models)

    elif args.peft_method not in ("full", "balora"):
        # plain lora / dora
        model = PeftModel.from_pretrained(
            base_model,
            args.ckpt_path,
            device_map={"": device},
        )
        encoder_model = None
        model = WrappedModel(model, encoder_model)
        model.to(device)

    elif args.peft_method == "balora":
        model = PeftModel.from_pretrained(
            base_model,
            args.ckpt_path,
            device_map={"": device},
        )
        model = add_balora_to_peft_model(model)
        posterior_path = os.path.join(args.ckpt_path, "posterior_model.pt")
        encoder_model.load_state_dict(torch.load(posterior_path, map_location="cpu"), strict=False)
        model = WrappedModel(model, encoder_model)
        model.to(device)

    else:  # full
        model = MoFTransformer(config=model_config)
        full_ckpt_path = os.path.join(args.ckpt_path, "full_model.pt")
        state_dict = torch.load(full_ckpt_path, map_location=device)
        model.load_state_dict(state_dict)
        model = WrappedModel(model, encoder_model=None)
        model.to(device)
    
    # Load datasets for evaluation
    model, test_dataloader = accelerator.prepare(model, test_dataloader)
    
    # Evaluate
    eval_metrics = evaluate(model, test_dataloader, accelerator, peft_method=args.peft_method)
    
    accelerator.print("\n" + "=" * 50)
    accelerator.print("Evaluation Results:")
    for key, value in eval_metrics.items():
        try:
            value = float(value)
            accelerator.print(f"  {key}: {value:.4f}")
            accelerator.log({f"test/{key}" : value})
        except:
            pass
    accelerator.print("=" * 50)
    # End training
    accelerator.end_training()

if __name__ == "__main__":
    main()