import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.gdaconv import (
    FeatureProjectionLayer,
    GDAConv,
    GDAConvExtended,
    NodeTransformLayer,
)
from layers.plm_adapter import PLMAdapter
from layers.semantic_decomposition import SeasonalModule, TrendModule
from layers.spatiotemporal_embedding import SpatioTemporalEmbedding
from utils.amp_compat import safe_torch_load


class PLM_CUP(nn.Module):
    def __init__(
        self,
        device,
        input_dim=3,
        channels=64,
        num_nodes=None,
        input_len=12,
        output_len=12,
        dropout=0.1,
        gpt_path="",
        gpt_layers=6,
        U=1,
        small_value_threshold=1.0,
        use_lora=True,
        lora_r=8,
        lora_alpha=32,
        is_transfer=False,
        source_nodes=None,
        pretrained_model_path=None,
        pretrain_model="gpt2",
        attention_mode="legacy",
        prune_unused_branches=False,
        amp_mode="legacy",
    ):
        super().__init__()

        self.device = device
        self.num_nodes = num_nodes
        self.node_dim = channels
        self.input_len = input_len
        self.input_dim = input_dim
        self.output_len = output_len
        self.dropout = dropout
        self.gpt_path = gpt_path
        self.gpt_layers = gpt_layers
        self.U = U
        self.use_lora = use_lora
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.gpt_channel = 256
        self.is_transfer = is_transfer
        self.source_nodes = source_nodes
        self.attention_mode = attention_mode
        self.prune_unused_branches = bool(prune_unused_branches)
        self.amp_mode = amp_mode

        if num_nodes is None:
            raise ValueError("num_nodes must be provided")

        if self.is_transfer and self.source_nodes is None:
            raise ValueError("source_nodes must be provided when is_transfer is True")

        if num_nodes in (358, 307, 883, 170):
            time = 288
        elif num_nodes in (250, 266):
            time = 48
        else:
            time = 24

        gpt_channel = self.gpt_channel
        prune = self.prune_unused_branches

        self.Temb = SpatioTemporalEmbedding(time, gpt_channel, dropout=dropout)

        self.node_emb = nn.Parameter(torch.empty(self.num_nodes, gpt_channel))
        nn.init.xavier_uniform_(self.node_emb)

        self.start_conv = GDAConv(
            self.input_dim * self.input_len,
            gpt_channel,
            type=True,
            prune_unused_branches=prune,
        )

        self.fusion_transform = GDAConv(
            gpt_channel * 3,
            gpt_channel,
            type=True,
            prune_unused_branches=prune,
        )

        self.trend_module = TrendModule(
            input_size=gpt_channel,
            degree=7,
            num_nodes=num_nodes,
            small_value_threshold=small_value_threshold,
        )
        self.seasonal_module = SeasonalModule(
            input_size=gpt_channel,
            num_harmonics=2,
            num_nodes=num_nodes,
            small_value_threshold=small_value_threshold,
        )

        self.trend_preproc = GDAConvExtended(
            gpt_channel, gpt_channel, type=True, prune_unused_branches=prune
        )
        self.seasonal_preproc = GDAConvExtended(
            gpt_channel, gpt_channel, type=True, prune_unused_branches=prune
        )

        self.feature_transform = GDAConv(
            gpt_channel * 2, gpt_channel, type=True, prune_unused_branches=prune
        )

        self.plm = PLMAdapter(
            device=self.device,
            gpt_layers=self.gpt_layers,
            U=self.U,
            gpt_path=self.gpt_path,
            pretrain_model=pretrain_model,
            use_lora=self.use_lora,
            lora_r=self.lora_r,
            lora_alpha=self.lora_alpha,
            amp_mode=self.amp_mode,
        )

        plm_channel = self.plm.hidden_size

        self.to_plm = FeatureProjectionLayer(
            gpt_channel, plm_channel, type=False, prune_unused_branches=prune
        )

        self.from_plm = FeatureProjectionLayer(
            plm_channel, gpt_channel, type=False, prune_unused_branches=prune
        )

        self.temporal_attention = nn.ModuleDict(
            {
                "query_proj": GDAConv(
                    gpt_channel, gpt_channel, type=False, prune_unused_branches=prune
                ),
                "key_proj": GDAConv(
                    gpt_channel, gpt_channel, type=True, prune_unused_branches=prune
                ),
                "value_proj": GDAConv(
                    gpt_channel, gpt_channel, type=True, prune_unused_branches=prune
                ),
                "output_proj": GDAConv(
                    gpt_channel, gpt_channel, type=False, prune_unused_branches=prune
                ),
            }
        )

        self.step_embeddings = nn.Parameter(torch.empty(self.output_len, gpt_channel))
        nn.init.xavier_uniform_(self.step_embeddings)

        self.regression_layer = nn.Sequential(
            GDAConv(gpt_channel, gpt_channel, type=True, prune_unused_branches=prune),
            nn.Conv2d(gpt_channel, self.output_len, kernel_size=(1, 1)),
        )

        if self.is_transfer:
            self.forward_mapper = NodeTransformLayer(
                source_nodes=num_nodes,
                target_nodes=source_nodes,
                channel_size=gpt_channel,
                dropout=dropout,
                prune_unused_branches=prune,
            )

            self.backward_mapper = NodeTransformLayer(
                source_nodes=source_nodes,
                target_nodes=num_nodes,
                channel_size=gpt_channel,
                dropout=dropout,
                prune_unused_branches=prune,
            )

            if pretrained_model_path is not None:
                self.load_pretrained_components(pretrained_model_path)

        self._check_and_set_dtype()

    def _check_and_set_dtype(self):
        if self.amp_mode != "legacy":
            return
        plm_dtype = next(self.plm.parameters()).dtype
        if plm_dtype == torch.float16:
            other_dtype = next(
                (p.dtype for name, p in self.named_parameters() if "plm" not in name),
                torch.float32,
            )
            if other_dtype != torch.float16:
                for name, module in self.named_modules():
                    if "plm" not in name and hasattr(module, "half"):
                        module.half()

    def param_num(self):
        return sum(param.nelement() for param in self.parameters())

    def load_pretrained_components(self, pretrained_model_path):
        component_A_path = f"{pretrained_model_path}_A.pth"
        component_B_path = f"{pretrained_model_path}_B.pth"

        if not os.path.exists(component_A_path):
            raise ValueError(f"Component A not found at {component_A_path}")

        component_A = safe_torch_load(component_A_path, map_location=self.device)
        strict_a = not self.prune_unused_branches
        self.trend_module.load_state_dict(component_A["trend_module"], strict=strict_a)
        self.seasonal_module.load_state_dict(
            component_A["seasonal_module"], strict=strict_a
        )
        self.trend_preproc.load_state_dict(
            component_A["trend_preproc"], strict=strict_a
        )
        self.seasonal_preproc.load_state_dict(
            component_A["seasonal_preproc"], strict=strict_a
        )
        self.feature_transform.load_state_dict(
            component_A["feature_transform"], strict=strict_a
        )

        if not os.path.exists(component_B_path):
            raise ValueError(f"Component B not found at {component_B_path}")

        component_B = safe_torch_load(component_B_path, map_location=self.device)
        try:
            self.plm.load_state_dict(component_B["plm"])
        except RuntimeError as e:
            if "Unexpected key(s)" in str(e) or "Missing key(s)" in str(e):
                current_state = self.plm.state_dict()
                pretrained_state = component_B["plm"]
                matched_params = {
                    key: value
                    for key, value in pretrained_state.items()
                    if key in current_state and current_state[key].shape == value.shape
                }
                self.plm.load_state_dict(matched_params, strict=False)
            else:
                raise

    def forward(self, history_data):
        model_dtype = next(self.parameters()).dtype
        if history_data.dtype != model_dtype:
            history_data = history_data.to(model_dtype)

        input_data = history_data
        batch_size, _, num_nodes, _ = input_data.shape

        tem_emb = self.Temb(history_data.permute(0, 3, 2, 1))

        node_emb = [
            self.node_emb.unsqueeze(0)
            .expand(batch_size, -1, -1)
            .transpose(1, 2)
            .unsqueeze(-1)
        ]

        input_data = input_data.transpose(1, 2).contiguous()
        input_data = (
            input_data.view(batch_size, num_nodes, -1).transpose(1, 2).unsqueeze(-1)
        )
        input_data = self.start_conv(input_data)

        data_st = torch.cat([input_data, tem_emb] + node_emb, dim=1)
        data_st = self.fusion_transform(data_st)

        if self.is_transfer:
            data_in_source_space = self.forward_mapper(data_st)
            trend_output = self.trend_preproc(self.trend_module(data_in_source_space))
            seasonal_output = self.seasonal_preproc(
                self.seasonal_module(data_in_source_space)
            )
            combined_source = self.feature_transform(
                torch.cat([trend_output, seasonal_output], dim=1)
            )
            combined_output = self.backward_mapper(combined_source)
        else:
            trend_output = self.trend_preproc(self.trend_module(data_st))
            seasonal_output = self.seasonal_preproc(self.seasonal_module(data_st))
            combined_output = self.feature_transform(
                torch.cat([trend_output, seasonal_output], dim=1)
            )

        features = combined_output.squeeze(-1).permute(0, 2, 1)
        features = self.from_plm(self.plm(self.to_plm(features)))
        features = features.permute(0, 2, 1).unsqueeze(-1) + data_st

        features_residual = features
        query = self.temporal_attention["query_proj"](features)
        key = self.temporal_attention["key_proj"](features)
        value = self.temporal_attention["value_proj"](features)

        if self.attention_mode == "fixed":
            num_heads = 4
            head_dim = self.gpt_channel // num_heads

            q = (
                query.squeeze(-1)
                .permute(0, 2, 1)
                .unsqueeze(1)
                .expand(-1, self.output_len, -1, -1)
            )
            q = q + self.step_embeddings.unsqueeze(0).unsqueeze(2)
            k = (
                key.squeeze(-1)
                .permute(0, 2, 1)
                .unsqueeze(1)
                .expand(-1, self.output_len, -1, -1)
            )
            v = (
                value.squeeze(-1)
                .permute(0, 2, 1)
                .unsqueeze(1)
                .expand(-1, self.output_len, -1, -1)
            )

            q = q.reshape(
                batch_size * self.output_len, num_nodes, num_heads, head_dim
            ).transpose(1, 2)
            k = k.reshape(
                batch_size * self.output_len, num_nodes, num_heads, head_dim
            ).transpose(1, 2)
            v = v.reshape(
                batch_size * self.output_len, num_nodes, num_heads, head_dim
            ).transpose(1, 2)

            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0
            )
            attn_out = (
                attn_out.transpose(1, 2)
                .contiguous()
                .reshape(batch_size, self.output_len, num_nodes, self.gpt_channel)
                .permute(0, 3, 2, 1)
            )

            features = self.temporal_attention["output_proj"](attn_out)
            features = features.mean(dim=-1, keepdim=True) + features_residual
        else:
            step_emb = self.step_embeddings.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            step_emb = step_emb.expand(batch_size, -1, num_nodes, 1, -1)

            query = query.unsqueeze(1).expand(-1, self.output_len, -1, -1, -1)
            query = query.permute(0, 1, 3, 4, 2) + step_emb

            key = (
                key.unsqueeze(1)
                .expand(-1, self.output_len, -1, -1, -1)
                .permute(0, 1, 3, 4, 2)
            )
            value = (
                value.unsqueeze(1)
                .expand(-1, self.output_len, -1, -1, -1)
                .permute(0, 1, 3, 4, 2)
            )

            attention_scores = torch.matmul(query, key.transpose(-2, -1)) / (
                self.gpt_channel**0.5
            )
            attention_weights = F.softmax(attention_scores, dim=-1)

            attended_features = torch.matmul(attention_weights, value)
            attended_features = attended_features.permute(0, 4, 2, 3, 1)

            features = attended_features.permute(0, 1, 2, 4, 3).contiguous()
            features = features.view(batch_size, self.gpt_channel, num_nodes, -1)

            features = self.temporal_attention["output_proj"](features)
            features = features.mean(dim=-1, keepdim=True)

        return self.regression_layer(features)

    def save_component_A(self, path):
        component_A = {
            "trend_module": self.trend_module.state_dict(),
            "seasonal_module": self.seasonal_module.state_dict(),
            "trend_preproc": self.trend_preproc.state_dict(),
            "seasonal_preproc": self.seasonal_preproc.state_dict(),
            "feature_transform": self.feature_transform.state_dict(),
        }
        torch.save(component_A, path)

    def save_component_B(self, path):
        torch.save({"plm": self.plm.state_dict()}, path)
