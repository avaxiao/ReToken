import transformers

from qwenvl.data import DEFAULT_DATA_ROOT
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelArguments:

    trained_module: str = field(default="retrieval_token", metadata={"choices": ["retrieval_token", "none"]})
    base_model_name_or_path: Optional[str] = field(default="Qwen/Qwen3-VL-8B-Instruct")

    tune_mm_retriever: bool = field(default=False)
    retrieve_with_V_V: bool = field(default=False)
    retrieval_layer_idx: list[int] = field(default_factory=lambda: [])

    model_name_or_path: Optional[str] = field(default="Qwen/Qwen3-VL-8B-Instruct")
    LLM_tune_layers_idx: list[int] = field(default_factory=lambda: [])
    tune_mm_llm: bool = field(default=False)
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)


@dataclass
class DataArguments:
    dataset_use: str = field(default="")
    # Dataset root the registry entries in qwenvl/data/__init__.py resolve
    # against; DEFAULT_DATA_ROOT there is the fallback when --data_root is omitted.
    data_root: str = field(default=DEFAULT_DATA_ROOT)
    # separate eval dataset(s); when set, the eval split is loaded from these
    # registry names instead of being carved out of dataset_use via "%NN"
    eval_dataset_use: str = field(default="")
    data_flatten: bool = field(default=False)
    data_packing: bool = field(default=False)
    max_pixels: int = field(default=28 * 28 * 576)
    min_pixels: int = field(default=28 * 28 * 16)


@dataclass
class TrainingArguments(transformers.TrainingArguments):

    loss_type: str = field(default="retrieval", metadata={"choices": ["retrieval", "generation", "combination"]})
    retriever_lr: Optional[float] = None

    stop_at_step: Optional[int] = field(default=None)

    max_grad_norm: float = field(default=1.0)

    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    mm_projector_lr: Optional[float] = None
    vision_tower_lr: Optional[float] = None

    ## Lora config
    lora_enable: bool = field(default=False)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.0)
