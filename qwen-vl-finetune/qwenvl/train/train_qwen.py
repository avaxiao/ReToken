# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import logging
import pathlib
import torch
import transformers
import sys
from pathlib import Path
import random
import torch.nn as nn
import deepspeed
import math
import numpy as np


import torch.utils.checkpoint
from transformers import TrainerCallback, set_seed

# # Bypass the strict metadata checking that causes DeepSpeed ZeRO-3 to crash
# # when using use_reentrant=False

#     torch.utils.checkpoint._CheckpointFrame.check_recomputed_tensors_match = lambda self, *args, **kwargs: None


project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from trainer import replace_qwen3_vl_attention_class

from transformers import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration
)
from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoProcessor, Trainer
from torch.utils.data import DataLoader
local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


class EffectiveBatchSampler(torch.utils.data.Sampler):
    """
    Ensures each effective batch has the same composition
    regardless of GPU count or grad accumulation steps.
    """
    def __init__(self, dataset_size, effective_batch_size, 
                 per_device_batch_size, rank, world_size, 
                 seed=42, drop_last=True):
        self.dataset_size = dataset_size
        self.effective_batch_size = effective_batch_size
        self.per_device_batch_size = per_device_batch_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.drop_last = drop_last

        assert effective_batch_size % world_size == 0, \
            "effective_batch_size must be divisible by world_size"
        # each GPU's share within one effective batch
        self.per_gpu_batch_size = effective_batch_size // world_size

    def __iter__(self):
        # Step 1: shuffle the full dataset with fixed seed
        g = torch.Generator()
        g.manual_seed(self.seed)
        global_indices = torch.randperm(self.dataset_size, generator=g).tolist()

        # Step 2: group into effective batches
        effective_batches = [
            global_indices[i : i + self.effective_batch_size]
            for i in range(0, len(global_indices), self.effective_batch_size)
        ]
        if self.drop_last and len(effective_batches[-1]) < self.effective_batch_size:
            effective_batches = effective_batches[:-1]

        # Step 3: each GPU takes its slice from each effective batch
        for batch in effective_batches:
            start = self.rank * self.per_gpu_batch_size
            end = start + self.per_gpu_batch_size
            yield from batch[start:end]

    def __len__(self):
        num_effective_batches = self.dataset_size // self.effective_batch_size
        return num_effective_batches * self.per_gpu_batch_size


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class SeededTrainer(Trainer):
    def get_train_dataloader(self):
        effective_batch_size = (
            self.args.per_device_train_batch_size
            * self.args.world_size
            * self.args.gradient_accumulation_steps
        )

        sampler = EffectiveBatchSampler(
            dataset_size=len(self.train_dataset),
            effective_batch_size=effective_batch_size,
            per_device_batch_size=self.args.per_device_train_batch_size,
            rank=self.args.process_index,
            world_size=self.args.world_size,
            seed=self.args.seed,
            drop_last=self.args.dataloader_drop_last,
        )

        g = torch.Generator()
        g.manual_seed(self.args.seed)

        return DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            sampler=sampler,
            worker_init_fn=seed_worker,
            generator=g,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            drop_last=False,  # sampler already handles drop_last
        )


class StopAtStepCallback(TrainerCallback):
    def __init__(self, stop_step):
        self.stop_step = stop_step
        self.start_step = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_step = state.global_step
        if self.start_step is None:
            self.start_step = 0

    def on_step_end(self, args, state, control, **kwargs):
        if (state.global_step - self.start_step) >= self.stop_step:
            control.should_save = True
            control.should_training_stop = True
        return control


def set_all_seeds(seed: int = 42):
    # Python built-in
    random.seed(seed)

    # Environment variable (covers some C-level ops)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch CPU
    torch.manual_seed(seed)

    # PyTorch GPU (all GPUs)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-GPU

    # cuDNN determinism
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # disable auto-tuner
    torch.use_deterministic_algorithms(True, warn_only=True)

    # HuggingFace (covers trainer internal ops)
    set_seed(seed)


def load_custom_retriever_params(model, checkpoint_path):
    from pathlib import Path
    ckpt_path = Path(checkpoint_path)

    custom_state = {}
    CUSTOM_KEYS = ('retriever_gate_bias', 'retriever_gate_temperature', 'retriever_prompt_token', 'retriever_prompt_proj')

    safetensor_files = sorted(ckpt_path.glob("*.safetensors"))
    if safetensor_files:
        from safetensors.torch import load_file
        for f in safetensor_files:
            sd = load_file(str(f), device='cpu')
            for k, v in sd.items():
                if any(ck in k for ck in CUSTOM_KEYS):
                    custom_state[k] = v
    else:
        bin_file = ckpt_path / "pytorch_model.bin"
        if bin_file.exists():
            sd = torch.load(str(bin_file), map_location='cpu')
            for k, v in sd.items():
                if any(ck in k for ck in CUSTOM_KEYS):
                    custom_state[k] = v

    if not custom_state:
        print("[custom_param_loader] No custom retriever params found in checkpoint, keeping initialized values.")
        return

    lang_model = getattr(model, "language_model", model.model.language_model)
    restored_keys = []

    for key, val in custom_state.items():
        parts = key.split(".")
        try:
            lm_idx = parts.index("language_model")
        except ValueError:
            print(f"[custom_param_loader] Skipping unrecognized key: {key}")
            continue

        remaining = parts[lm_idx + 1:]  # e.g. ['layers', '18', 'self_attn', 'retriever_gate_bias']
        obj = lang_model
        try:
            for part in remaining[:-1]:
                obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
            param_name = remaining[-1]
            param = getattr(obj, param_name)
            if isinstance(param, nn.Parameter):
                with torch.no_grad():
                    param.data.copy_(val.to(param.device).to(param.dtype))
                restored_keys.append(key)
        except Exception as e:
            print(f"[custom_param_loader] Failed to restore {key}: {e}")

    return restored_keys


def initialize_mm_retriever(model, with_projection=True):

    embed_weight = model.get_input_embeddings().weight
    with deepspeed.zero.GatheredParameters([embed_weight]):
        mean_embedding = embed_weight.to(torch.float32).mean(dim=0, keepdim=True).to(embed_weight.dtype)

    if model.config.trained_module == "retrieval_token":
        # One learnable retrieval token, shaped (1, hidden).
        base = mean_embedding.repeat(1, 1)                       # (1, hidden)
        learnable_retrieval_token = nn.Parameter(base)
        learnable_retrieval_token.ds_persist = True
        model.language_model.retriever_prompt_token = learnable_retrieval_token

        # Learnable projection for the prompt token at each retrieval layer.
        # Initialized from v_proj (V·V mode) or q_proj (Q·K mode).
        model.config.with_projection = getattr(model, "language_model", model.model.language_model).config.with_projection = with_projection
        if with_projection:
            for layer_idx in model.config.retrieval_layer_idx:
                attn_module = getattr(model, "language_model", model.model.language_model).layers[layer_idx].self_attn

                src_proj = attn_module.v_proj if model.config.retrieve_with_V_V else attn_module.q_proj
                retriever_prompt_proj = nn.Linear(
                    src_proj.in_features,
                    src_proj.out_features,
                    bias=src_proj.bias is not None,
                )
                with deepspeed.zero.GatheredParameters([src_proj.weight]):
                    retriever_prompt_proj.weight.data.copy_(src_proj.weight.data)
                if src_proj.bias is not None:
                    with deepspeed.zero.GatheredParameters([src_proj.bias]):
                        retriever_prompt_proj.bias.data.copy_(src_proj.bias.data)

                attn_module.retriever_prompt_proj = retriever_prompt_proj
                attn_module.retriever_prompt_proj.ds_persist = True

    elif model.config.trained_module != "none":
        print(f"trained_module {model.config.trained_module} is not supported")
        raise ValueError(f"trained_module {model.config.trained_module} is not supported")

    return model


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def set_model(model_args, model):
    if model_args.tune_mm_vision:
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_mlp:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_llm:
        if len(model_args.LLM_tune_layers_idx) == 0:
            for n, p in model.language_model.named_parameters():
                p.requires_grad = True
            model.lm_head.weight.requires_grad = True
            if model.lm_head.bias is not None:
                model.lm_head.bias.requires_grad = True
        else:
            for n, p in model.language_model.named_parameters():
                if n.startswith("layers."):
                    cur_layer_idx = int(n.split(".")[1])
                    if cur_layer_idx in model_args.LLM_tune_layers_idx:
                        p.requires_grad = True
                    else:
                        p.requires_grad = False
            model.lm_head.weight.requires_grad = False
            if model.lm_head.bias is not None:
                model.lm_head.bias.requires_grad = False
    else:
        for n, p in model.language_model.named_parameters():
            p.requires_grad = False
        model.lm_head.weight.requires_grad = False
        if model.lm_head.bias is not None:
            model.lm_head.bias.requires_grad = False

    if model_args.tune_mm_retriever:
        for n, p in model.language_model.named_parameters():
            if "retriever_" in n:
                p.requires_grad = True

    model.language_model.embed_tokens.requires_grad_(False)
    model.lm_head.weight.requires_grad = False
    if model.lm_head.bias is not None:
        model.lm_head.bias.requires_grad = False

    # [print(n) for n, p in model.named_parameters() if not p.requires_grad]

    print("--------------- Start of Trainable Parameters List ---------------") 
    [print(n) for n, p in model.named_parameters() if p.requires_grad]
    print("---------------- End of Trainable Parameters List ----------------") 

    print("Trainable Parameters Count: ", sum(p.requires_grad for p in model.parameters()))
    print("Non-Trainable Parameters Count: ", sum(not p.requires_grad for p in model.parameters()))
    return


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    seed = training_args.seed
    training_args.data_seed = seed
    set_all_seeds(seed)
    print(f"seed: {seed}")

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    if "qwen3" in model_args.model_name_or_path.lower() and "a" in Path(model_args.model_name_or_path.rstrip("/")).name.lower():
        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
    elif "qwen3" in model_args.model_name_or_path.lower():
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
    else:
        raise ValueError(
            f"Unsupported backbone: {model_args.model_name_or_path}. "
            f"The ReToken patches target Qwen3-VL only.")

    processor_path = model_args.base_model_name_or_path or model_args.model_name_or_path
    print(f'the initlized model is {model_args.model_name_or_path} the class is {model.__class__.__name__}')
    processor = AutoProcessor.from_pretrained(
        processor_path,
    )

    model.config.loss_type = getattr(model, "language_model", model.model.language_model).config.loss_type = training_args.loss_type
    model.config.retrieval_layer_idx = getattr(model, "language_model", model.model.language_model).config.retrieval_layer_idx = sorted(model_args.retrieval_layer_idx)

    model.config.LLM_tune_layers_idx = getattr(model, "language_model", model.model.language_model).config.LLM_tune_layers_idx = model_args.LLM_tune_layers_idx
    model.config.tune_mm_retriever = getattr(model, "language_model", model.model.language_model).config.tune_mm_retriever = model_args.tune_mm_retriever
    model.config.retrieve_with_V_V = getattr(model, "language_model", model.model.language_model).config.retrieve_with_V_V = model_args.retrieve_with_V_V

    if model_args.tune_mm_retriever:
        model.config.trained_module = getattr(model, "language_model", model.model.language_model).config.trained_module = model_args.trained_module
        model = initialize_mm_retriever(model)

    for layer_idx in model.config.retrieval_layer_idx:
        retriever_gate_temperature = nn.Parameter(torch.tensor(math.log(10.0)))
        retriever_gate_temperature.ds_persist = True
        retriever_gate_bias = nn.Parameter(torch.zeros(1))
        retriever_gate_bias.ds_persist = True

        if model.config.loss_type == "generation":
            nn.init.constant_(retriever_gate_bias, -1.0)
        else:
            nn.init.constant_(retriever_gate_bias, -1.0)

        attn_module = getattr(model, "language_model", model.model.language_model).layers[layer_idx].self_attn
        attn_module.retriever_gate_temperature = retriever_gate_temperature
        attn_module.retriever_gate_bias = retriever_gate_bias

        print(f"retriever_gate_temperature and bias are initialized for layers {layer_idx}")

    restored_keys = load_custom_retriever_params(model, model_args.model_name_or_path)
    if restored_keys is not None:
        print("--------------- Start of Custom Retriever Parameters List ---------------") 
        for key in restored_keys:
            print(f"[custom_param_loader] Restored: {key}")
        print("---------------- End of Custom Retriever Parameters List ----------------") 

    if data_args.data_flatten or data_args.data_packing:
        replace_qwen3_vl_attention_class(model_args)
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        gradient_checkpointing_kwargs = {
            "use_reentrant": False,
            "determinism_check": "none",
        }
        training_args.gradient_checkpointing_kwargs = gradient_checkpointing_kwargs

        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        processor_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType
        print("LoRA enabled")

        for p in model.parameters():
            p.requires_grad = False

        lora_config = LoraConfig(
            r=training_args.lora_r or 64,
            lora_alpha=training_args.lora_alpha or 128,
            lora_dropout=training_args.lora_dropout or 0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Qwen 的 attention 线性层
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
    else:
        set_model(model_args, model)

        if torch.distributed.get_rank() == 0:
            if hasattr(model, "visual"):
                model.visual.print_trainable_parameters()
            else:
                model.model.visual.print_trainable_parameters()
            model.model.print_trainable_parameters()

    data_args.do_eval = training_args.do_eval
    data_module = make_supervised_data_module(processor, data_args=data_args, seed=seed)

    if training_args.stop_at_step is not None:
        trainer = SeededTrainer(
            model=model, processing_class=tokenizer, args=training_args, callbacks=[StopAtStepCallback(training_args.stop_at_step)], **data_module
        )
    else:
        trainer = SeededTrainer(
            model=model, processing_class=tokenizer, args=training_args, **data_module
        )

    trainer.model.model.tokenizer = tokenizer

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)

    processor.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
