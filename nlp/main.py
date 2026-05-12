import os
import argparse
import json
import logging
import math
import os
import random
import re  # FIX: Added missing import
from pathlib import Path

import datasets
import evaluate
import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from datasets import load_dataset
from huggingface_hub import Repository, create_repo
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import copy
from collections import Counter

import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorWithPadding,
    DataCollatorForSeq2Seq,
    PretrainedConfig,
    SchedulerType,
    default_data_collator,
    get_scheduler,
    LlamaForCausalLM, 
    LlamaTokenizer,
    GenerationConfig,
    BitsAndBytesConfig
)
from transformers.utils import check_min_version, get_full_repo_name
from transformers.utils.versions import require_version

from peft import (
    get_peft_config,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
    LoraConfig,
    PeftType,
    PrefixTuningConfig,
    PromptEncoderConfig,
    PeftModel,
)
from peft.tuners.lora import LoraLayer

from balora.peft import add_balora_to_peft_model
from balora.loss import BaLoRAKLLoss

from inference_net import CausalInferenceNetwork


logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Finetune a transformers model on a text classification task")
    parser.add_argument(
        "--task_name",
        type=str,
        default='winogrande_s',
        help="The name of the glue task to train on.",
    )
    parser.add_argument(
        "--train_file", type=str, default=None, help="A csv or a json file containing the training data."
    )
    parser.add_argument(
        "--validation_file", type=str, default=None, help="A csv or a json file containing the validation data."
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=400,
        help=(
            "The maximum total input sequence length after tokenization. Sequences longer than this will be truncated,"
            " sequences shorter will be padded if `--pad_to_max_length` is passed."
        ),
    )
    parser.add_argument(
        "--pad_to_max_length",
        action="store_true",
        help="If passed, pad all samples to `max_length`. Otherwise, dynamic padding is used.",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default='meta-llama/Llama-2-7b-hf',
        help="Path to pretrained model or model identifier from huggingface.co/models."
    )
    parser.add_argument(
        "--encoder_model_name_or_path",
        type=str,
        default='"prajjwal1/bert-small"',
        help="Path to pretrained model or model identifier from huggingface.co/models for encoder net."
    )
    parser.add_argument(
        "--use_slow_tokenizer",
        action="store_true",
        help="If passed, will use a slow tokenizer (not backed by the 🤗 Tokenizers library).",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=1,
        help="Power of KL scheduling, usually 1 or 2.",
    )
    parser.add_argument(
        "--mc_steps",
        type=float,
        default=10,
        help="Number of MC steps for BaLoRA.",
    )
    parser.add_argument(
        "--prior_probability",
        type=float,
        default=0.999,
        help="Prior probability for BaLoRA.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="Total number of training epochs to perform.")
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=10000,
        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
    )
    parser.add_argument("--n_cycles", type=int, default=5)
    parser.add_argument("--max_balora_gamma", type=float, default=1.0)
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="linear",
        help="The scheduler type to use.",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument(
        "--num_warmup_steps", type=int, default=0, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument("--output_dir", type=str, default='./outputs', help="Where to store the final model.")
    parser.add_argument("--seed", type=int, default=0, help="A seed for reproducible training.")
    parser.add_argument(
        "--checkpointing_steps",
        type=str,
        default='1000',
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument(
        "--with_tracking",
        action="store_true",
        help="Whether to enable experiment trackers for logging.",
    )
    parser.add_argument(
        "--with_annealing",
        action="store_true",
        help="Whether to anneal the kl, otherwise kl weight = 1/datasetsize.",
    )
    parser.add_argument(
        "--train_vision",
        action="store_true",
        help="Whether to train the reasoning task or test.",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default='',
        help="Where to retrieve checkpoints for testing.",
    )
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--lm_head", action="store_true", default=False)
    parser.add_argument("--peft_method", type=str, default="lora")
    args = parser.parse_args()

    print(args)

    peft_method=args.peft_method
    if args.lm_head:
        peft_method = f'{peft_method}_lmhead'

    # Sanity checks
    if args.task_name is None and args.train_file is None and args.validation_file is None:
        raise ValueError("Need either a task name or a training/validation file.")
    else:
        if args.train_file is not None:
            extension = args.train_file.split(".")[-1]
            assert extension in ["csv", "json"], "`train_file` should be a csv or a json file."
        if args.validation_file is not None:
            extension = args.validation_file.split(".")[-1]
            assert extension in ["csv", "json"], "`validation_file` should be a csv or a json file."

    return args


def main():
    args = parse_args()
    cutoff_len = args.max_length
    train_on_inputs = True  # Set to True or False based on your needs
    # Initialize the accelerator. We will let the accelerator handle device placement for us in this example.
    # If we're using tracking, we also need to initialize it here and it will by default pick up all supported trackers
    # in the environment
    if args.with_tracking:
        accelerator = Accelerator(
            log_with="wandb", project_dir=args.output_dir,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            mixed_precision="bf16",
            )
    else:
        accelerator = Accelerator(
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            mixed_precision="bf16",
            )
    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    # Load pretrained model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"

    # get model
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path, load_in_8bit=True
    )

   # Prepare everything with our `accelerator`.
    class WrappedModel(torch.nn.Module):
        def __init__(self, model, encoder_model=None):
            super().__init__()
            self.model = model
            self.encoder_model = encoder_model

        def forward(self, **kwargs):
            if self.encoder_model is not None:
                coefficients = self.encoder_model(**kwargs)
                self.model.scatter_coefficients(coefficients)
            output_dict = self.model(**kwargs)
            if self.encoder_model:
                output_dict["kl_loss"] = self.model.balora_kl_loss(coefficients)
            return output_dict 

        @torch.no_grad()
        def generate(self, *args, **kwargs):
            if self.encoder_model is not None:
                coefficients = self.encoder_model(**kwargs)
                self.model.scatter_coefficients(coefficients)
            return self.model.generate(*args, **kwargs)

    # Preprocesss
    def tokenize(prompt, add_eos_token=True):
        # there's probably a way to do this with the tokenizer settings
        # but again, gotta move fast
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=cutoff_len,
            padding=False,
            return_tensors=None,
        )
        if (
                result["input_ids"][-1] != tokenizer.eos_token_id
                and len(result["input_ids"]) < cutoff_len
                and add_eos_token
        ):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)

        result["labels"] = result["input_ids"].copy()

        return result

    def generate_and_tokenize_prompt(data_point):
        full_prompt = generate_prompt_train(data_point)
        tokenized_full_prompt = tokenize(full_prompt)
        if not train_on_inputs:
            user_prompt = generate_prompt_train({**data_point, "output": ""})
            tokenized_user_prompt = tokenize(user_prompt, add_eos_token=False)
            user_prompt_len = len(tokenized_user_prompt["input_ids"])

            tokenized_full_prompt["labels"] = [
                                                  -100
                                              ] * user_prompt_len + tokenized_full_prompt["labels"][
                                                                    user_prompt_len:
                                                                    ]  # could be sped up, probably
        return tokenized_full_prompt

    # Get the datasets
    with accelerator.main_process_first():
        if args.train_vision:
            data = load_dataset("json", data_files=args.task_name)
            val_set_size = 120
            train_val = data["train"].train_test_split(
                test_size=val_set_size, shuffle=True, seed=42
            )
            train_data = (
                train_val["train"].shuffle().map(generate_and_tokenize_prompt, remove_columns=train_val["train"].column_names)
            )
            val_data = (
                train_val["test"].shuffle().map(generate_and_tokenize_prompt, remove_columns=train_val["test"].column_names)
            )
        else:
            val_data = json.load(open(args.task_name, 'r'))

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if args.with_tracking:
        experiment_config = vars(args)
        # TensorBoard cannot log Enums, need the raw value
        run_name = f"{args.task_name}_{args.peft_method}_seed{args.seed}"
        accelerator.init_trackers(
            project_name="FinetuneLLM-Reasoning",
            config=vars(args),
            init_kwargs={"wandb": {"entity": "dario-coscia-1", "name": run_name}}
        )

    # DataLoaders creation:
    if args.train_vision:
        # Setup LoRA
        if args.peft_method == "balora":
            args.lora_dropout = 0. # disable dropout
        target_modules=["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"]
        peft_config = LoraConfig(task_type="CAUSAL_LM", inference_mode=False, r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, target_modules=target_modules)
        model = get_peft_model(model, peft_config)
        
        if args.peft_method == "balora":
            # add balora to peft
            model = add_balora_to_peft_model(model, BaLoRAKLLoss(prior_probability=args.prior_probability))
            # create posterior net
            encoder_tokenizer = AutoTokenizer.from_pretrained(args.encoder_model_name_or_path, use_fast=not args.use_slow_tokenizer)
            encoder_model = CausalInferenceNetwork(
                model_name_or_path=args.encoder_model_name_or_path,
                n_layers=sum(1 for _, module in model.named_modules() if isinstance(module, LoraLayer)),
                load_in_8bit=True if args.model_name_or_path == "meta-llama/Meta-Llama-3-8B" else False
                )
        else:
            encoder_model = None

        data_collator = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True)
        train_dataloader = DataLoader(
            train_data, shuffle=True, collate_fn=data_collator, batch_size=args.per_device_train_batch_size, num_workers=4, pin_memory=True
        )
        val_dataloader = DataLoader(
            val_data, shuffle=True, collate_fn=data_collator, batch_size=args.per_device_train_batch_size, num_workers=4, pin_memory=True
        )

        # wrap model
        model = WrappedModel(model, encoder_model)

        # trainable parameters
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


        no_decay = ["bias", "LayerNorm.weight"]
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

        num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch

        lr_scheduler = get_scheduler(
            name=args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=args.num_warmup_steps,
            num_training_steps=args.max_train_steps,
        )

        model, optimizer, train_dataloader, val_dataloader, lr_scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, val_dataloader, lr_scheduler
        )     

        # Train!
        total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

        # Only show the progress bar once on each machine.
        progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
        completed_steps = 0

        # Set initial gamma
        gamma = 0.0 if args.with_annealing else 1.0
        best_val_loss = 1e10

        for epoch in range(args.num_train_epochs):
            model.train()
            for step, train_batch in enumerate(train_dataloader):
                with accelerator.accumulate(model):
                    output = model(**train_batch)
                    nll_loss = output["loss"]  # trained as causal model
                    kl_loss = output["kl_loss"]
                    loss = nll_loss + gamma * kl_loss
                    accelerator.backward(loss)

                if accelerator.sync_gradients:
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
                    completed_steps += 1
                    progress_bar.update(1)

                # Update gamma schedule, logging, and validation every 80 steps
                if accelerator.is_local_main_process and (completed_steps % 20 == 0):
                    # Update gamma for balora + annealing
                    if args.peft_method == "balora" and args.with_annealing:
                        cycle_length = args.max_train_steps // args.n_cycles
                        position_in_cycle = completed_steps % cycle_length
                        k = int(args.k)
                        gamma = (position_in_cycle / cycle_length) ** k

                    # Validation
                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for val_batch in val_dataloader:
                            output = model(**val_batch)
                            val_loss += output["loss"].detach().cpu().float()
                    val_loss /= len(val_dataloader)
                    model.train()

                    # Logging
                    if args.with_tracking:
                        to_log = {
                            "step": completed_steps,
                            "nll_loss": nll_loss.detach().cpu().float(),
                            "kl_loss": kl_loss.detach().cpu().float(),
                            "total_loss": loss.detach().cpu().float(),
                            "val_loss": val_loss.cpu().float(),
                            "gamma": gamma,
                            "lr": lr_scheduler.get_last_lr()[0],
                            "gpu_mem_allocated_gb": torch.cuda.memory_allocated() / 1e9,
                        }
                        accelerator.log(to_log)

                    # Save best checkpoint (main process only)
                    if accelerator.is_main_process and val_loss < best_val_loss:
                        if args.peft_method == "balora":
                            model.model.save_pretrained(args.output_dir + "/ckpt/", model.encoder_model)
                        else:
                            model.model.save_pretrained(args.output_dir + "/ckpt/")
                        best_val_loss = val_loss

        # End training
        accelerator.end_training()

    #  Validation at the end
    if args.ckpt_path and not args.train_vision:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        model = PeftModel.from_pretrained(
            model,
            args.ckpt_path,
            device_map={"": device},
        )
        if args.peft_method == "balora":
            model = add_balora_to_peft_model(model)
            posterior_path = os.path.join(args.ckpt_path, "posterior_model.pt")
            encoder_tokenizer = AutoTokenizer.from_pretrained(args.encoder_model_name_or_path, use_fast=not args.use_slow_tokenizer)
            encoder_model = CausalInferenceNetwork(
                model_name_or_path=args.encoder_model_name_or_path,
                n_layers=sum(1 for _, module in model.named_modules() if isinstance(module, LoraLayer))
                )
            encoder_model.load_state_dict(torch.load(posterior_path, map_location="cpu"), strict=False)
        else:
            encoder_model = None
        model = WrappedModel(model, encoder_model)
        batches = create_batch(val_data, args.per_device_eval_batch_size)
        total = len(batches)
        correct = 0
        current = 0
        pbar = tqdm(total=total)
        generation_config = GenerationConfig(
                        temperature=0.1,
                        top_p=0.75,
                        top_k=40,
                        num_beams=4,
                    )
        model.to(device)
        model.eval()
        for idx, batch in enumerate(batches):
            current += len(batch)
            instructions = [data.get('instruction') for data in batch]
            prompts = [generate_prompt(instruction, None) for instruction in instructions]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True)
            generation_output = model.generate(
                input_ids=inputs["input_ids"].to(device),
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=True,
                max_new_tokens=32,
            )
            s = generation_output.sequences
            raw_outputs = tokenizer.batch_decode(s, skip_special_tokens=True)
            outputs = [o.split("### Response:")[-1].strip() for o in raw_outputs]

            for data, output in zip(batch, outputs):
                label = data.get('answer')
                flag = False
                predict = extract_answer(args, output)
                if label == predict:
                    correct += 1
                    flag = True
                print(data["instruction"])
                print(raw_outputs)
                print(output)
                print('prediction:', predict)
                print('label:', label)
                print()
            pbar.update(1)
        print('---------------')
        print(f'accuracy {correct / current}')
        print('---------------')
        pbar.close()

        if accelerator.is_local_main_process:
            accelerator.log({
                "val_acc": correct / current,
            })

def create_batch(dataset, batch_size):
    batches = []
    num_batch = len(dataset)//batch_size if len(dataset) % batch_size == 0 else len(dataset)//batch_size + 1
    for i in range(num_batch):
        batch = dataset[i*batch_size: min((i+1)*batch_size, len(dataset))]
        batches.append(batch)
    return batches

def extract_answer(args, sentence: str) -> str:
    dataset = args.task_name
    sentence_ = sentence.strip().lower()
    
    if 'boolq' in dataset:
        pred_answers = re.findall(r'true|false', sentence_)
    elif 'piqa' in dataset:
        pred_answers = re.findall(r'solution1|solution2', sentence_)
    elif 'social_i_qa' in dataset or 'ARC' in dataset or 'openbookqa' in dataset:
        pred_answers = re.findall(r'answer1|answer2|answer3|answer4|answer5', sentence_)
    elif 'hellaswag' in dataset:
        pred_answers = re.findall(r'ending1|ending2|ending3|ending4', sentence_)
    elif 'winogrande' in dataset:
        pred_answers = re.findall(r'option1|option2', sentence_)
    else:
        return ""
    
    return pred_answers[0] if pred_answers else ""

def generate_prompt(instruction, input=None):
    if input:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

                ### Instruction:
                {instruction}

                ### Input:
                {input}

                ### Response:
                """  # noqa: E501
    else:
        return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request. 

                ### Instruction:
                {instruction}

                ### Response:
                """  # noqa: E501

def generate_prompt_train(data_point):
    # sorry about the formatting disaster gotta move fast
    if data_point["input"]:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

                ### Instruction:
                {data_point["instruction"]}
                
                ### Input:
                {data_point["input"]}
                
                ### Response:
                {data_point["output"]}""" # noqa: E501
    else:
        return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.  

                ### Instruction:
                {data_point["instruction"]}
                
                ### Response:
                {data_point["output"]}"""

if __name__ == "__main__":
    # FIX: Added proper main() function call logic
    args = parse_args()
    main()