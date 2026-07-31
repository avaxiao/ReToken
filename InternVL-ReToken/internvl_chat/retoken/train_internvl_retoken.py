"""ReToken training entry for InternVL3.5-8B (frozen VLM, class-balanced BCE).

Loads OpenGVLab/InternVL3_5-8B via trust_remote_code, enables the ReToken
mechanism (X_r / W_r / tau, VLM frozen), and trains with a standard HF Trainer
whose loss is the model's returned retrieval BCE loss.

Launched by scripts/train_internvl3_5_8b_retoken.sh.
"""

import os
from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import (AutoModel, AutoTokenizer, HfArgumentParser, Trainer,
                          TrainingArguments, set_seed)

from retoken.retoken_patch import enable_retoken
from retoken.data import ReTokenDataset, ReTokenCollator


# --- paths ----------------------------------------------------------------------
# The dataset root and annotation file are training parameters: pass --data_root /
# --anno_path (the launcher forwards both). The literal here is only the default
# when they are omitted, so editing this one line also works.
DEFAULT_DATA_ROOT = "/path/to/datasets"
# --------------------------------------------------------------------------------


def load_retoken_weights(model, model_name_or_path):
    """Restore retriever_* tensors from a ReToken checkpoint's safetensors.

    A checkpoint like AvaXiao/ReToken-InternVL3.5-8B carries the 4 trained
    tensors inside its shards, but from_pretrained drops them as 'unexpected'
    (the stock class has no such modules). Call AFTER enable_retoken so the
    modules exist, then copy the saved values over the fresh initialization."""
    import glob
    from safetensors.torch import load_file

    if os.path.isdir(model_name_or_path):
        snap = model_name_or_path
    else:
        from huggingface_hub import snapshot_download
        snap = snapshot_download(model_name_or_path, allow_patterns=['*.safetensors*'])

    restored = []
    for f in sorted(glob.glob(os.path.join(snap, '*.safetensors'))):
        sd = load_file(f, device='cpu')
        for key, val in sd.items():
            if 'retriever_' not in key:
                continue
            obj = model
            parts = key.split('.')
            try:
                for part in parts[:-1]:
                    obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
                param = getattr(obj, parts[-1])
                with torch.no_grad():
                    param.data.copy_(val.to(param.device, param.dtype))
                restored.append(key)
            except Exception as e:
                print(f"[retoken_loader] failed to restore {key}: {e}")
    if restored:
        print(f"[retoken_loader] restored {len(restored)} tensors:")
        for k in restored:
            print(f"  {k}")
    else:
        print("[retoken_loader] no retriever_* tensors found; keeping fresh init")
    return restored


class ReTokenTrainer(Trainer):
    """Trainer that also logs the retrieval diagnostics computed in the model
    forward (retrieval score gap pos_neg_gap_layer*, and bce/lm in combination
    mode) to wandb/console alongside loss/grad_norm/lr. HF's default logging
    only emits loss/grad_norm/lr; these aux metrics live on model._retoken_aux."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # CRITICAL: our forward has **kwargs, so HF would set this True, compute
        # num_items_in_batch from `labels`, and NOT divide the loss by
        # gradient_accumulation_steps -- treating our batch-MEAN BCE as a
        # token-summed CE. That inflates both the logged loss and the gradients
        # by grad_accum (=> effective LR x grad_accum). Force the classic path:
        # divide loss by grad_accum, no num_items_in_batch normalization.
        self.model_accepts_loss_kwargs = False

    def log(self, logs, *args, **kwargs):
        try:
            m = self.accelerator.unwrap_model(self.model)
            buf = getattr(m, "_retoken_aux_buffer", None)
            if buf:
                # average each aux metric over all micro-batches since the last
                # log (= one optimizer step = eff-bs examples) -> stable signal
                for k in buf[0].keys():
                    vals = [b[k] for b in buf if k in b]
                    if vals:
                        logs[f"retrieval/{k}"] = float(sum(vals) / len(vals))
                m._retoken_aux_buffer = []
        except Exception:
            pass
        return super().log(logs, *args, **kwargs)


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="OpenGVLab/InternVL3_5-8B")
    # Retrieval layer(s); default = last layer, read from config if left empty.
    retrieval_layer_idx: Optional[str] = field(
        default="", metadata={"help": "e.g. '35' or '34-35'; empty = last layer"})
    loss_type: str = field(
        default="retrieval",
        metadata={"help": "'retrieval' (BCE only) or 'combination' (BCE + LM). "
                          "combination only adds trainable signal if some VLM "
                          "layers are also unfrozen."})


@dataclass
class DataArguments:
    anno_path: str = field(
        default=f"{DEFAULT_DATA_ROOT}/gated_retriever/retoken_simple_single_conv_filtered.json")
    data_root: str = field(default=DEFAULT_DATA_ROOT)
    max_images: int = field(default=24)
    template_name: str = field(default="internvl2_5")


def _parse_layers(spec, num_hidden_layers):
    if not spec:
        return [num_hidden_layers - 1]
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(spec)]


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    set_seed(training_args.seed)

    print(f"Loading {model_args.model_name_or_path} (trust_remote_code) ...")
    model = AutoModel.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=True,
        dtype=torch.bfloat16, low_cpu_mem_usage=True)
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=True, use_fast=False)

    layers = _parse_layers(model_args.retrieval_layer_idx,
                           model.language_model.config.num_hidden_layers)
    enable_retoken(model, tokenizer, retrieval_layer_idx=layers,
                   loss_type=model_args.loss_type)
    # warm start: if the loaded checkpoint carries trained retriever_* tensors
    # (e.g. AvaXiao/ReToken-InternVL3.5-8B), restore them over the fresh init
    load_retoken_weights(model, model_args.model_name_or_path)

    # Enable gradient checkpointing on the (frozen) submodules ourselves, then
    # turn the Trainer flag OFF so HF doesn't also call gradient_checkpointing_enable
    # on the InternVLChatModel wrapper. use_reentrant=False is required so the graph
    # still reaches the trainable X_r through the frozen layers.
    if training_args.gradient_checkpointing:
        model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        try:
            model.vision_model.gradient_checkpointing = True
        except Exception:
            pass
        model.language_model.config.use_cache = False
        model.enable_input_require_grads()
        training_args.gradient_checkpointing = False

    train_ds = ReTokenDataset(
        data_args.anno_path, data_args.data_root, tokenizer,
        num_image_token=model.num_image_token,
        image_size=model.config.force_image_size,
        template_name=data_args.template_name,
        max_images=data_args.max_images)
    collator = ReTokenCollator(pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)

    trainer = ReTokenTrainer(
        model=model, args=training_args, train_dataset=train_ds,
        data_collator=collator, processing_class=tokenizer)
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint
                  if hasattr(training_args, "resume_from_checkpoint") else None)
    trainer.save_state()
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    main()
