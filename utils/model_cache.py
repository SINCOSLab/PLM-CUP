"""
In-memory base-model cache for PLM-CUP with deepcopy isolation.
"""

import copy
import os
import torch
from transformers import AutoModel, GPT2Model

from utils.amp_compat import pretrained_dtype_kwargs


class ModelCache:
    """In-memory pretrained base-model cache returning isolated deep copies."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelCache, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.cached_model = None
        self.cached_key = None

    def _get_model_key(self, model_type, model_path, dtype_name):
        return f"{model_type}:{model_path}:{dtype_name}"

    def get_or_load_model(
        self, model_type, model_path, model_config=None, torch_dtype=None
    ):
        """Return an isolated deepcopy of the clean pretrained base model."""
        dtype_name = str(torch_dtype) if torch_dtype is not None else "default"
        model_key = self._get_model_key(model_type, model_path, dtype_name)

        if self.cached_key == model_key and self.cached_model is not None:
            return copy.deepcopy(self.cached_model), True

        if self.cached_key and self.cached_key != model_key:
            self.clear_cache()

        common_args = {
            "output_attentions": False,
            "output_hidden_states": False,
            "low_cpu_mem_usage": True,
        }

        is_local = os.path.isdir(model_path) and os.path.exists(
            os.path.join(model_path, "config.json")
        )
        if is_local:
            common_args["local_files_only"] = True

        if model_type == "gpt2":
            common_args.update(pretrained_dtype_kwargs(torch_dtype))
            model = GPT2Model.from_pretrained(model_path, **common_args)
        elif model_type == "qwen3-0.6b":
            effective_dtype = torch.float16 if torch_dtype is None else torch_dtype
            common_args.update(
                {
                    "trust_remote_code": True,
                    "attn_implementation": "eager",
                }
            )
            common_args.update(pretrained_dtype_kwargs(effective_dtype))
            model = AutoModel.from_pretrained(model_path, **common_args)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        self.cached_model = model.to("cpu")
        self.cached_key = model_key
        return copy.deepcopy(self.cached_model), False

    def clear_cache(self):
        self.cached_model = None
        self.cached_key = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_model_cache = ModelCache()


def get_cached_model(model_type, model_path, model_config=None, torch_dtype=None):
    return _model_cache.get_or_load_model(
        model_type, model_path, model_config, torch_dtype=torch_dtype
    )


def clear_model_cache():
    _model_cache.clear_cache()
