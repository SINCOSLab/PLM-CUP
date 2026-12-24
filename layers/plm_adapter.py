import os
import sys
import torch
import torch.nn as nn
from transformers import AutoModel, GPT2Model

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.amp_compat import pretrained_dtype_kwargs
try:
    from utils.model_cache import get_cached_model
except ImportError:
    get_cached_model = None


class LoRALinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        r=8,
        lora_alpha=32,
        bias=False,
        check_nan=False,
    ):
        super().__init__()
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r
        self.check_nan = check_nan

        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)

        nn.init.normal_(self.lora_A.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        if x.dtype != self.linear.weight.dtype:
            x = x.to(self.linear.weight.dtype)

        result = self.linear(x)
        lora_output = self.lora_B(self.lora_A(x))

        output = result + lora_output * self.scaling
        if self.check_nan and (torch.isnan(output).any() or torch.isinf(output).any()):
            return result
        return output


class LoRAConv1D(nn.Module):
    def __init__(self, original_conv1d, r=8, lora_alpha=32):
        super().__init__()
        self.original_conv1d = original_conv1d
        self.nx = original_conv1d.weight.shape[0]
        self.nf = original_conv1d.weight.shape[1]

        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r

        self.original_conv1d.weight.requires_grad = False
        self.original_conv1d.bias.requires_grad = False

        target_device = original_conv1d.weight.device
        target_dtype = original_conv1d.weight.dtype
        self.lora_A = nn.Linear(self.nx, r, bias=False).to(
            device=target_device, dtype=target_dtype
        )
        self.lora_B = nn.Linear(r, self.nf, bias=False).to(
            device=target_device, dtype=target_dtype
        )

        nn.init.normal_(self.lora_A.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        base_output = self.original_conv1d(x)
        lora_output = self.lora_B(self.lora_A(x))
        return base_output + lora_output * self.scaling


class PLMAdapter(nn.Module):
    def __init__(
        self,
        device="cuda:0",
        gpt_layers=6,
        U=1,
        gpt_path=None,
        pretrain_model="gpt2",
        use_lora=False,
        lora_r=8,
        lora_alpha=32,
        amp_mode="legacy",
    ):
        super(PLMAdapter, self).__init__()

        self.device = device
        self.gpt_layers = gpt_layers
        self.U = U
        self.pretrain_model = pretrain_model
        self.use_lora = str(use_lora).lower() == "true"
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.amp_mode = amp_mode

        if gpt_path is None:
            raise ValueError(f"gpt_path is required for model {pretrain_model}")

        self._load_model(gpt_path)

        self.hidden_size = self.model.config.hidden_size
        self.num_heads = self.model.config.num_attention_heads

        self._limit_layers()

        if self.amp_mode == "legacy" and self.pretrain_model == "qwen3-0.6b":
            if next(self.model.parameters()).dtype != torch.float16:
                self.model = self.model.half()
        elif self.amp_mode != "legacy":
            if next(self.model.parameters()).dtype != torch.float32:
                self.model = self.model.float()

        if self.use_lora:
            self._apply_lora()
        else:
            self._apply_traditional_finetuning()

    def _load_model(self, model_path):
        requested_dtype = None if self.amp_mode == "legacy" else torch.float32

        if get_cached_model:
            self.model, _ = get_cached_model(
                self.pretrain_model, model_path, None, torch_dtype=requested_dtype
            )
            target_device = torch.device(self.device)
            if (
                target_device.type != "cpu"
                and hasattr(self.model, "device")
                and self.model.device != target_device
            ):
                self.model = self.model.to(target_device)
            return

        common_args = {
            "output_attentions": False,
            "output_hidden_states": False,
            "low_cpu_mem_usage": True,
        }

        is_local_model = os.path.isdir(model_path) and os.path.exists(
            os.path.join(model_path, "config.json")
        )
        if is_local_model:
            common_args["local_files_only"] = True

        if self.pretrain_model == "gpt2":
            common_args.update(pretrained_dtype_kwargs(requested_dtype))
            self.model = GPT2Model.from_pretrained(model_path, **common_args)
        elif self.pretrain_model == "qwen3-0.6b":
            effective_dtype = (
                torch.float16 if requested_dtype is None else requested_dtype
            )
            common_args.update(
                {
                    "trust_remote_code": True,
                    "attn_implementation": "eager",
                }
            )
            common_args.update(pretrained_dtype_kwargs(effective_dtype))
            self.model = AutoModel.from_pretrained(model_path, **common_args)
        else:
            raise ValueError(f"Unsupported model type: {self.pretrain_model}")

    def _limit_layers(self):
        if self.gpt_layers == -1:
            if hasattr(self.model, "h"):
                self.gpt_layers = len(self.model.h)
            elif hasattr(self.model, "layers"):
                self.gpt_layers = len(self.model.layers)
        else:
            if hasattr(self.model, "h"):
                self.model.h = self.model.h[: self.gpt_layers]
            elif hasattr(self.model, "layers"):
                self.model.layers = self.model.layers[: self.gpt_layers]

    def _apply_lora(self):
        if self.pretrain_model == "gpt2":
            for layer in self.model.h:
                attn = layer.attn
                old_c_attn = attn.c_attn
                if isinstance(old_c_attn, LoRAConv1D):
                    continue
                attn.c_attn = LoRAConv1D(
                    old_c_attn, r=self.lora_r, lora_alpha=self.lora_alpha
                )
        elif self.pretrain_model == "qwen3-0.6b":
            layers = (
                self.model.layers if hasattr(self.model, "layers") else self.model.h
            )
            for layer in layers:
                attn = layer.self_attn if hasattr(layer, "self_attn") else layer.attn
                for proj_name in ["q_proj", "k_proj", "v_proj"]:
                    if not hasattr(attn, proj_name):
                        continue
                    old_proj = getattr(attn, proj_name)
                    if isinstance(old_proj, LoRALinear):
                        continue
                    has_bias = old_proj.bias is not None
                    lora_proj = LoRALinear(
                        old_proj.in_features,
                        old_proj.out_features,
                        r=self.lora_r,
                        lora_alpha=self.lora_alpha,
                        bias=has_bias,
                        check_nan=(self.amp_mode == "legacy"),
                    )
                    target_device = old_proj.weight.device
                    target_dtype = old_proj.weight.dtype
                    lora_proj = lora_proj.to(device=target_device, dtype=target_dtype)
                    lora_proj.linear.weight.data.copy_(old_proj.weight.data)
                    if has_bias:
                        lora_proj.linear.bias.data.copy_(old_proj.bias.data)
                    setattr(attn, proj_name, lora_proj)

        for name, param in self.model.named_parameters():
            param.requires_grad = "lora" in name

    def _apply_traditional_finetuning(self):
        if self.pretrain_model == "gpt2":
            if hasattr(self.model, "wpe"):
                self.model.wpe.weight.requires_grad = True

            for layer_index, layer in enumerate(self.model.h):
                for name, param in layer.named_parameters():
                    if layer_index < self.gpt_layers - self.U:
                        param.requires_grad = "ln" in name
                    else:
                        param.requires_grad = ("mlp" not in name) and (
                            "ln" in name or "attn" in name
                        )
        else:
            layers = (
                self.model.layers if hasattr(self.model, "layers") else self.model.h
            )
            for layer_index, layer in enumerate(layers):
                for name, param in layer.named_parameters():
                    lname = name.lower()
                    if layer_index < self.gpt_layers - self.U:
                        param.requires_grad = "norm" in lname or "layernorm" in lname
                    else:
                        if "mlp" in lname or "feed_forward" in lname:
                            param.requires_grad = False
                        else:
                            param.requires_grad = (
                                "norm" in lname
                                or "layernorm" in lname
                                or "attn" in lname
                                or "attention" in lname
                            )

    def forward(self, x):
        model_dtype = next(self.model.parameters()).dtype
        if x.dtype != model_dtype:
            x = x.to(model_dtype)

        batch_size, seq_len = x.size(0), x.size(1)
        attention_mask = torch.ones(
            batch_size, seq_len, dtype=torch.long, device=x.device
        )

        outputs = self.model(
            inputs_embeds=x,
            attention_mask=attention_mask,
            output_attentions=False,
            output_hidden_states=False,
        )
        return outputs.last_hidden_state
