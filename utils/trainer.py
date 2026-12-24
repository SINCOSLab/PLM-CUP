import json
from datetime import datetime
import torch
from utils.metrics import MAE_torch, MAPE_torch, RMSE_torch, WMAPE_torch
from utils.ranger import Ranger
from utils.amp_compat import (
    make_autocast,
    make_grad_scaler,
    make_reduce_lr_on_plateau,
    resolve_runtime_amp,
)
from utils.domain_shift_regularizer import DomainShiftRegularizer


class trainer:
    def __init__(
        self,
        scaler,
        learning_rate,
        weight_decay,
        lr_decay,
        lr_decay_patience,
        min_learning_rate,
        model,
        device,
        is_pems=False,
        use_domain_shift_regularization=False,
        domain_shift_config=None,
        lr_schedule_mode="legacy",
        warmup_total_steps=None,
        amp_mode="legacy",
        plm_hook_point="to_plm",
    ):
        self.model = model
        self.model.to(device)
        self.device = device
        self.lr_schedule_mode = lr_schedule_mode
        self.amp_mode = amp_mode
        self.plm_hook_point = plm_hook_point

        self.use_domain_shift_regularization = use_domain_shift_regularization
        self.domain_shift_regularizer = None

        self.ds_log = []
        self.current_epoch = 0
        self.batch_count = 0

        if self.use_domain_shift_regularization:
            plm_channel = 768
            if hasattr(model, "plm") and hasattr(model.plm, "hidden_size"):
                plm_channel = model.plm.hidden_size

            default_config = {
                "method": "kernel_alignment",
                "phi": 0.01,
                "plm_channel": plm_channel,
            }

            self.detach_features = False

            if domain_shift_config:
                self.detach_features = domain_shift_config.get("detach_features", False)
                config_copy = domain_shift_config.copy()
                config_copy.pop("detach_features", None)
                default_config.update(config_copy)
                if "plm_channel" not in config_copy:
                    default_config["plm_channel"] = plm_channel

            self.domain_shift_regularizer = DomainShiftRegularizer(**default_config).to(
                device
            )

        opt_params = list(self.model.parameters())
        if self.domain_shift_regularizer is not None:
            reg_params = list(self.domain_shift_regularizer.parameters())
            if reg_params:
                opt_params.extend(reg_params)
        self._opt_params = opt_params

        self.optimizer = Ranger(
            self._opt_params, lr=learning_rate, weight_decay=weight_decay
        )

        self.scheduler = make_reduce_lr_on_plateau(
            self.optimizer,
            mode="min",
            factor=lr_decay,
            patience=lr_decay_patience,
            min_lr=min_learning_rate,
            verbose=True,
        )

        self.loss = MAE_torch
        self.scaler = scaler
        self.clip = 5
        self.learning_rate = learning_rate
        self.warmup_steps = 1600 if is_pems else 800
        self.warmup_total_steps = (
            max(1, int(warmup_total_steps)) if warmup_total_steps is not None else 50
        )
        self.current_step = 0

        self.use_fp16 = any(p.dtype == torch.float16 for p in model.parameters())
        self.amp_policy = resolve_runtime_amp(self.amp_mode, self.device, self.use_fp16)
        self.grad_scaler = make_grad_scaler(
            self.device,
            enabled=self.amp_policy["use_grad_scaler"],
            init_scale=2.0**16,
            growth_factor=2,
            backoff_factor=0.5,
            growth_interval=2000,
        )

    def _extract_plm_features(self, model, input):
        """Extract features from the configured hook point ('to_plm' or 'plm')."""
        features = {}

        def hook_fn(module, module_input, module_output):
            features["plm"] = module_output

        handle = None
        target_module = getattr(model, self.plm_hook_point, None)
        if target_module is None and hasattr(model, "to_plm"):
            target_module = model.to_plm
        if target_module is not None:
            handle = target_module.register_forward_hook(hook_fn)

        try:
            output = model(input)
        finally:
            if handle is not None:
                handle.remove()

        return output, features.get("plm", None)

    def _apply_step_lr_schedule(self):
        if self.lr_schedule_mode == "standard_warmup":
            if self.current_step < self.warmup_total_steps:
                ratio = 0.1 + 0.9 * (
                    float(self.current_step + 1) / float(self.warmup_total_steps)
                )
                target_lr = self.learning_rate * ratio
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = target_lr
            return

        if self.current_step < self.warmup_steps:
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate * 10
        elif self.current_step < self.warmup_steps * 1.5:
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate * 5
        elif self.current_step < self.warmup_steps * 2.5:
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate * 2
        elif self.current_step == self.warmup_steps * 2.5:
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate

    def is_in_warmup(self):
        return (
            self.lr_schedule_mode == "standard_warmup"
            and self.current_step < self.warmup_total_steps
        )

    def set_epoch(self, epoch):
        """Set current epoch for logging"""
        self.current_epoch = epoch
        self.batch_count = 0

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        self.batch_count += 1

        current_dtype = next(self.model.parameters()).dtype
        policy = resolve_runtime_amp(
            self.amp_mode, self.device, current_dtype == torch.float16
        )

        with make_autocast(
            self.device,
            dtype=policy["autocast_dtype"],
            enabled=policy["autocast_enabled"],
        ):
            if (
                self.use_domain_shift_regularization
                and self.domain_shift_regularizer is not None
            ):
                output, plm_features = self._extract_plm_features(self.model, input)
            else:
                output = self.model(input)
                plm_features = None

            output = output.transpose(1, 3)
            if output.dtype != torch.float32:
                output = output.float()
            real = torch.unsqueeze(real_val, dim=1).float()
            predict = self.scaler.inverse_transform(output)
            base_loss = self.loss(predict, real, 0.0)

            if (
                self.use_domain_shift_regularization
                and self.domain_shift_regularizer is not None
                and plm_features is not None
            ):
                plm_features_input = (
                    plm_features.detach() if self.detach_features else plm_features
                )
                total_loss, ds_value = self.domain_shift_regularizer(
                    plm_features_input, real_val, base_loss
                )
                self.ds_log.append(
                    {
                        "epoch": self.current_epoch,
                        "batch": self.batch_count,
                        "base_loss": base_loss.item(),
                        "ds_value": ds_value,
                        "total_loss": total_loss.item(),
                        "timestamp": datetime.now().isoformat(),
                    }
                )
                self.ds_value = ds_value
            else:
                total_loss = base_loss
                self.ds_value = 0.0

        self._apply_step_lr_schedule()

        if policy["use_grad_scaler"]:
            if self.grad_scaler is None:
                self.grad_scaler = make_grad_scaler(self.device, enabled=True)
            self.grad_scaler.scale(total_loss).backward()
            if self.clip is not None:
                self.grad_scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self._opt_params, self.clip)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            total_loss.backward()
            if self.clip is not None:
                torch.nn.utils.clip_grad_norm_(self._opt_params, self.clip)
            self.optimizer.step()

        with torch.no_grad():
            mape = MAPE_torch(predict, real, 0.0).item()
            rmse = RMSE_torch(predict, real, 0.0).item()
            wmape = WMAPE_torch(predict, real, 0.0).item()
        self.current_step += 1

        return base_loss.item(), mape, rmse, wmape, self.ds_value

    @torch.no_grad()
    def eval(self, input, real_val):
        self.model.eval()
        current_dtype = next(self.model.parameters()).dtype
        policy = resolve_runtime_amp(
            self.amp_mode, self.device, current_dtype == torch.float16
        )

        with make_autocast(
            self.device,
            dtype=policy["autocast_dtype"],
            enabled=policy["autocast_enabled"],
        ):
            output = self.model(input)

        output = output.transpose(1, 3)
        if output.dtype != torch.float32:
            output = output.float()

        real = torch.unsqueeze(real_val, dim=1).float()
        predict = self.scaler.inverse_transform(output)
        loss = self.loss(predict, real, 0.0)
        mape = MAPE_torch(predict, real, 0.0).item()
        rmse = RMSE_torch(predict, real, 0.0).item()
        wmape = WMAPE_torch(predict, real, 0.0).item()
        return loss.item(), mape, rmse, wmape

    def save_ds_log(self, filepath):
        """Save domain shift regularization log to file"""
        if self.ds_log:
            with open(filepath, "w") as f:
                json.dump(self.ds_log, f, indent=2)
