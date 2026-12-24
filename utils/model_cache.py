"""
In-process base-model cache for PLM-CUP with deepcopy isolation.
"""

import copy
import os
import pickle
import tempfile
import time
from pathlib import Path
import torch
from transformers import GPT2Model, AutoModel


class ModelCache:
    """In-process base-model cache returning isolated deep copies."""

    _instance = None
    _cache_dir = os.path.join(Path.home(), ".cache", "plm_cup_model_cache")
    _cache_file = os.path.join(_cache_dir, "cached_model.pkl")
    _info_file = os.path.join(_cache_dir, "cache_info.pkl")

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelCache, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._initialized = True
        self._enable_disk_pickle = (
            os.environ.get("PLM_CUP_ENABLE_PICKLE_CACHE", "0") == "1"
        )
        self.cached_model = None
        self.cache_info = {}
        if self._enable_disk_pickle:
            os.makedirs(self._cache_dir, exist_ok=True)
            self.cache_info = self._load_cache_info()

    def _load_cache_info(self):
        if os.path.exists(self._info_file):
            try:
                with open(self._info_file, "rb") as f:
                    return pickle.load(f)
            except Exception:
                pass
        return {}

    def _save_cache_info(self):
        if not self._enable_disk_pickle:
            return
        os.makedirs(self._cache_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=self._cache_dir, prefix="info_", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(self.cache_info, f)
            os.replace(tmp_path, self._info_file)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _get_model_key(self, model_type, model_path, dtype_name):
        return f"{model_type}:{model_path}:{dtype_name}"

    def get_or_load_model(
        self, model_type, model_path, model_config=None, torch_dtype=None
    ):
        """Return an isolated deepcopy of the clean pretrained base model."""
        dtype_name = str(torch_dtype) if torch_dtype is not None else "default"
        model_key = self._get_model_key(model_type, model_path, dtype_name)
        current_cached_key = self.cache_info.get("model_key")

        if current_cached_key == model_key and self.cached_model is not None:
            return copy.deepcopy(self.cached_model), True

        if current_cached_key and current_cached_key != model_key:
            self.clear_cache()

        if (
            self._enable_disk_pickle
            and os.path.exists(self._cache_file)
            and self.cache_info.get("model_key") == model_key
        ):
            try:
                with open(self._cache_file, "rb") as f:
                    self.cached_model = pickle.load(f)
                return copy.deepcopy(self.cached_model), True
            except Exception:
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
            if torch_dtype is not None:
                common_args["torch_dtype"] = torch_dtype
            model = GPT2Model.from_pretrained(model_path, **common_args)
        elif model_type == "qwen3-0.6b":
            effective_dtype = torch.float16 if torch_dtype is None else torch_dtype
            common_args.update(
                {
                    "trust_remote_code": True,
                    "torch_dtype": effective_dtype,
                    "attn_implementation": "eager",
                }
            )
            model = AutoModel.from_pretrained(model_path, **common_args)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        model = model.to("cpu")

        self.cached_model = model
        self.cache_info = {
            "model_key": model_key,
            "model_type": model_type,
            "model_path": model_path,
            "dtype": dtype_name,
            "cached_at": time.time(),
        }

        if self._enable_disk_pickle:
            self._save_cache_info()
            try:
                fd, tmp_path = tempfile.mkstemp(
                    dir=self._cache_dir, prefix="model_", suffix=".tmp"
                )
                with os.fdopen(fd, "wb") as f:
                    pickle.dump(model, f)
                os.replace(tmp_path, self._cache_file)
            except Exception:
                pass

        return copy.deepcopy(self.cached_model), False

    def clear_cache(self):
        self.cached_model = None
        self.cache_info = {}

        if self._enable_disk_pickle:
            for file in [self._cache_file, self._info_file]:
                if os.path.exists(file):
                    try:
                        os.remove(file)
                    except OSError:
                        pass

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_model_cache = ModelCache()


def get_cached_model(model_type, model_path, model_config=None, torch_dtype=None):
    return _model_cache.get_or_load_model(
        model_type, model_path, model_config, torch_dtype=torch_dtype
    )


def clear_model_cache():
    _model_cache.clear_cache()
