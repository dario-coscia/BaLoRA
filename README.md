<h1 align="center">BaLoRA: Bayesian Low-Rank Adaptation of Large Scale Models - Official Repository </h1> 


<p align="center">
  <a href="https://dario-coscia.github.io/">Dario Coscia</a>
  ,
  <a href="https://sindylowe.com/">Sindy Löwe</a>
  ,
  <a href="https://scholar.google.com/citations?user=8200InoAAAAJ&hl=en">Max Welling</a>
</p>
<h3 align="center">  <a href="https://arxiv.org/abs/2605.08110">[Paper]</a>  </h3> 

<!--
<a href="">[Slides]</a>
-->

## 📔 Description

**BaLoRA** is a Bayesian extension of LoRA (Low-Rank Adaptation) that equips fine-tuned large-scale models with principled uncertainty estimates at negligible extra cost. A lightweight **inference network** reads the current input and outputs input-dependent variance scalings that modulate a Gaussian perturbation around the LoRA mean — a form of Variational Adaptive Dropout. A KL regulariser keeps the posterior close to the prior, yielding a proper variational lower bound.

By adopting BaLoRA, you can:

- Drop-in replace LoRA for any HuggingFace `PeftModel` or plain `nn.Module` with a single function call.
- Obtain calibrated uncertainty estimates at test time via MC sampling (training mode) or deterministic MAP inference (eval mode).
- Improve generalisation through Bayesian regularisation, especially in low-data regimes.

This repository contains the `balora` library and experiment scripts for NLP commonsense reasoning (LLaMA-2/3), materials property prediction (MoFTransformer / QMOF bandgap), and a vision efficiency benchmark (ViT-Large / CIFAR-10).

## 📝 Step-by-Step Guide: Build BaLoRA to finetune LLMs and more...
If you're interested in applying BaLoRA to finetune your favourite model, we've created a [Jupyter notebook](./notebooks/example.ipynb) that can be run on Google Colab. In this notebook, we walk through all the essential steps to build BaLoRA and give you a hands-on introduction to experimenting with our model!

## 🛠️ Installation and set up
Clone the git repository, create a virtual conda environment and install the requirements.
```bash
# clone project   
git clone https://github.com/dario-coscia/BaLoRA.git
cd BaLoRA

# create virtual environment
conda create -n venv python=3.11
conda activate venv

# install project
python -m pip install -r requirements.txt   
 ```    


## 💻 Quick start

We wrote two integration modes:

| Mode | Entry point | When to use |
|------|------------|-------------|
| **PEFT** | `add_balora_to_peft_model(peft_model)` | Any `transformers` model wrapped with `get_peft_model` |
| **Native PyTorch** | `add_balora_to_model(model, config)` | Any plain `nn.Module` (conv nets, GNNs, …) |


### 🤗 PEFT mode

```python
from peft import get_peft_model, LoraConfig
from balora import add_balora_to_peft_model, BaLoRAKLLoss

lora_config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
peft_model = get_peft_model(base_model, lora_config)

# Patch with BaLoRA in-place — adds .scatter_coefficients and .balora_kl_loss
add_balora_to_peft_model(peft_model, BaLoRAKLLoss(prior_probability=0.8))

# Training loop
for batch in dataloader:
    coefficients = inference_net(batch)           # (n_lora_layers,) per example
    peft_model.scatter_coefficients(coefficients)
    output = peft_model(**batch)
    loss = output["loss"] + peft_model.balora_kl_loss(coefficients)
    loss.backward()
```

### 🔥 Native PyTorch mode

```python
from balora import add_balora_to_model, BaLoRAConfig, BaLoRAKLLoss

config = BaLoRAConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
add_balora_to_model(model, config, BaLoRAKLLoss(prior_probability=0.8))

# Training loop (identical to PEFT mode)
for x, y in dataloader:
    coefficients = inference_net(x)
    model.scatter_coefficients(coefficients)
    loss = criterion(model(x), y) + model.balora_kl_loss(coefficients)
    loss.backward()
```

## 💾 Data to reproduce the experiments

### NLP – Commonsense Reasoning

Training data and evaluation benchmarks are included in [`nlp/data/`](nlp/data/):

| Split | File |
|-------|------|
| Training | `nlp/data/commonsense_170k.json` |
| BoolQ | `nlp/data/boolq/test.json` |
| PIQA | `nlp/data/piqa/test.json` |
| HellaSwag | `nlp/data/hellaswag/test.json` |
| WinoGrande | `nlp/data/winogrande/test.json` |
| ARC-Easy | `nlp/data/ARC-Easy/test.json` |
| ARC-Challenge | `nlp/data/ARC-Challenge/test.json` |
| OpenBookQA | `nlp/data/openbookqa/test.json` |
| Social-IQA | `nlp/data/social_i_qa/test.json` |

### Materials – QMOF Bandgap

The QMOF bandgap dataset and pretrained MoFTransformer checkpoints are loaded at runtime via `--dataset_path` and `--pretrained_ckpt_path`. Check original papers for checkpoints and datasets.

### Vision – Image Classification & Efficiency Benchmark

Datasets (CIFAR-10, CIFAR-100, Oxford Pets, Oxford Flowers, ImageNet-1K) are downloaded automatically via HuggingFace `datasets`. The ViT-Large base model and DeiT posterior encoder are fetched from the Hub on first run.

## 💻 Run Experiments

### NLP – Commonsense Reasoning

```bash
# Training
python nlp/main.py \
  --task_name nlp/data/commonsense_170k.json \
  --model_name_or_path meta-llama/Llama-2-7b-hf \
  --peft_method balora --lora_r 32 --lora_alpha 64 \
  --prior_probability 0.8 --num_train_epochs 3 --train_vision

# Evaluation
python nlp/main.py \
  --task_name nlp/data/boolq/test.json \
  --model_name_or_path meta-llama/Llama-2-7b-hf \
  --peft_method balora --ckpt_path path/to/ckpt
```

### Materials – QMOF Bandgap

```bash
# Training
python material/main.py \
  --peft_method balora --lora_r 64 --lora_alpha 128 \
  --prior_probability 0.1 \
  --dataset_path /path/to/qmof \
  --pretrained_ckpt_path /path/to/moftransformer

# Evaluation
python material/main.py \
  --peft_method balora --eval_only \
  --ckpt_path path/to/ckpt \
  --dataset_path /path/to/qmof \
  --pretrained_ckpt_path /path/to/moftransformer
```

### Vision – Image Classification (ViT-Large)

Supported datasets: `cifar10`, `cifar100`, `oxford-pets`, `oxford-flowers`, `imagenet-1k`.

```bash
# Training
python vision/main.py \
  --dataset cifar10 --peft_method balora \
  --lora_r 8 --lora_alpha 16 --prior_probability 0.1

# Evaluation
python vision/main.py \
  --dataset cifar10 --peft_method balora \
  --eval_only --ckpt_path path/to/ckpt
```

### Vision – Efficiency Benchmark (ViT-Large / CIFAR-10)

Compares trainable parameters, FLOPs, and GPU memory across Full FT, LoRA, DoRA, and BaLoRA.

```bash
python vision/benchmark_vision.py
```

## Citation  

```bibtex
@article{coscia2026balorabayesianlowrankadaptation,
      title={BaLoRA: Bayesian Low-Rank Adaptation of Large Scale Models}, 
      author={Dario Coscia and Sindy Löwe and Max Welling},
      year={2026},
      eprint={2605.08110},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.08110}, 
}
```
