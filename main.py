import importlib
import inspect
import os
import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from utils.amp_compat import make_autocast, resolve_runtime_amp, safe_torch_load
from utils.config import get_args
from utils.data_loader import load_dataset
from utils.metrics import metric
from utils.seed import seed_it
from utils.trainer import trainer

PEMS_NODES = [358, 883, 170, 307]


def _clone_state_dict(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def extract_source_domain(pretrained_model_path):
    if not pretrained_model_path:
        return None

    path_parts = pretrained_model_path.split("/")
    for part in path_parts:
        if part in ["logs", "finish", "running"]:
            continue
        if any(
            dataset in part.upper()
            for dataset in ["PEMS", "CHBIKE", "NYCTAXI", "HK", "NJ", "SH"]
        ):
            return part

    if "logs" in path_parts:
        logs_idx = path_parts.index("logs")
        if logs_idx + 1 < len(path_parts):
            return path_parts[logs_idx + 1]

    return None


def main(retry_count=0):
    args = get_args()
    seed_it(args.seed)
    dataloader = load_dataset(
        args.data,
        args.batch_size,
        args.batch_size,
        args.batch_size,
        args.train_ratio,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    scaler = dataloader["scaler"]

    norm_data_path = os.path.normpath(args.data) if args.data else ""
    data_name = os.path.basename(norm_data_path) or "unknown_data"
    if os.path.isdir(norm_data_path):
        parent_dir = os.path.basename(os.path.dirname(norm_data_path))

        data_mapping = {
            ("CHBike", "pick"): ("CHBike_pick", 250),
            ("CHBike", "drop"): ("CHBike_drop", 250),
            ("NYCTaxi", "pick"): ("NYCTaxi_pick", 266),
            ("NYCTaxi", "drop"): ("NYCTaxi_drop", 266),
            ("bike_pick",): ("CHBike_pick", 250),
            ("bike_drop",): ("CHBike_drop", 250),
            ("taxi_pick",): ("NYCTaxi_pick", 266),
            ("taxi_drop",): ("NYCTaxi_drop", 266),
            ("PEMS03",): ("PEMS03", 358),
            ("PEMS04",): ("PEMS04", 307),
            ("PEMS07",): ("PEMS07", 883),
            ("PEMS08",): ("PEMS08", 170),
            ("NJ",): ("NJ", 225),
            ("HK",): ("HK", 225),
            ("SH",): ("SH", 225),
        }

        key = (
            (parent_dir, data_name)
            if parent_dir in ["CHBike", "NYCTaxi"]
            else (data_name,)
        )
        if key in data_mapping:
            data_name, args.num_nodes = data_mapping[key]

    device = torch.device(args.device)
    current_time = time.strftime("%m-%d-%H-%M-%S")

    source_domain = None
    if args.is_transfer and args.pretrained_model_path:
        source_domain = extract_source_domain(args.pretrained_model_path)

    save_dir = os.path.join(os.path.dirname(__file__), args.save)
    pretrain_model_clean = args.pretrain_model.replace("-", "_").replace(".", "_")
    lora_status = "use_lora" if str(args.use_lora).lower() == "true" else "not_use_lora"
    timestamp_folder = (
        f"{current_time}_from_{source_domain}" if source_domain else current_time
    )

    output_dir = os.path.join(
        save_dir,
        data_name,
        args.model,
        pretrain_model_clean,
        lora_status,
        f"{args.gpt_layers}_{args.U}",
        timestamp_folder,
    )
    os.makedirs(output_dir, exist_ok=True)

    try:
        model_module = importlib.import_module("models." + args.model)
        model_class = getattr(model_module, args.model)

        model_kwargs = {
            "device": device,
            "input_dim": args.input_dim,
            "channels": args.channels,
            "num_nodes": args.num_nodes,
            "input_len": args.input_len,
            "output_len": args.output_len,
            "dropout": args.dropout,
            "gpt_path": args.gpt_path,
            "pretrain_model": args.pretrain_model,
            "gpt_layers": args.gpt_layers,
            "U": args.U,
            "small_value_threshold": 1.0,
            "use_lora": args.use_lora,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
        }

        if args.is_transfer:
            model_kwargs.update(
                {
                    "is_transfer": args.is_transfer,
                    "source_nodes": args.source_nodes,
                    "pretrained_model_path": args.pretrained_model_path,
                }
            )

        sig_params = inspect.signature(model_class.__init__).parameters
        for k, v in {
            "attention_mode": args.attention_mode,
            "prune_unused_branches": args.prune_unused_branches,
            "amp_mode": args.amp_mode,
        }.items():
            if k in sig_params:
                model_kwargs[k] = v

        model = model_class(**model_kwargs)
    except ImportError:
        raise ImportError(f"Model {args.model} not found in models directory")
    except AttributeError:
        raise AttributeError(f"Model {args.model} not found in {args.model}.py")

    loss = float("inf")
    bestid = None
    epochs_since_best_mae = 0
    his_loss = []
    best_model_state = None

    actual_lr = args.learning_rate * (0.5**retry_count)
    actual_min_lr = args.min_learning_rate * (0.5**retry_count)
    steps_per_epoch = max(1, len(dataloader["train_loader"]))
    warmup_total_steps = max(1, args.warmup_epochs * steps_per_epoch)
    use_reg = args.reg_method != "none"

    engine = trainer(
        scaler,
        actual_lr,
        args.weight_decay,
        args.lr_decay,
        args.lr_decay_patience,
        actual_min_lr,
        model,
        device,
        is_pems=args.num_nodes in PEMS_NODES,
        use_domain_shift_regularization=use_reg,
        domain_shift_config={
            "method": args.reg_method if use_reg else "simple_cosine",
            "phi": args.reg_phi,
            "detach_features": False,
        },
        lr_schedule_mode=args.lr_schedule_mode,
        warmup_total_steps=warmup_total_steps,
        amp_mode=args.amp_mode,
        plm_hook_point=args.plm_hook_point,
    )

    if args.load_model is not None and os.path.exists(args.load_model):
        try:
            engine.model.load_state_dict(
                safe_torch_load(args.load_model, map_location=device)
            )
        except Exception as e:
            print(f"Warning: Failed to load checkpoint {args.load_model}: {e}")

    nan_stopped_late = False
    for i in range(1, args.epochs + 1):
        engine.set_epoch(i)
        train_loss, train_mape, train_rmse, train_wmape, train_ds = [], [], [], [], []

        train_progress = tqdm(
            dataloader["train_loader"],
            total=len(dataloader["train_loader"]),
            desc=f"Epoch {i}/{args.epochs}",
        )
        for batch_x, batch_y in train_progress:
            trainx = batch_x.to(device).transpose(1, 3)
            trainy = batch_y.to(device).transpose(1, 3)
            metrics = engine.train(trainx, trainy[:, 0, :, :])
            if any(np.isnan(m) or np.isinf(m) for m in metrics):
                print(f"NaN/Inf detected in metrics: {metrics}")
                if args.epochs // 2 < i and best_model_state is not None:
                    nan_stopped_late = True
                    break
                return False
            train_loss.append(metrics[0])
            train_mape.append(metrics[1])
            train_rmse.append(metrics[2])
            train_wmape.append(metrics[3])
            ds_value = metrics[4] if len(metrics) > 4 else 0.0
            train_ds.append(ds_value)

            train_progress.set_postfix(
                {
                    "Loss": f"{train_loss[-1]:.4f}",
                    "RMSE": f"{train_rmse[-1]:.4f}",
                    "MAPE": f"{train_mape[-1]:.4f}",
                    "WMAPE": f"{train_wmape[-1]:.4f}",
                    "DS": f"{ds_value:.4f}",
                }
            )
        if nan_stopped_late:
            break

        valid_loss, valid_mape, valid_wmape, valid_rmse = [], [], [], []
        val_progress = tqdm(
            dataloader["val_loader"],
            total=len(dataloader["val_loader"]),
            desc=f"Validation {i}/{args.epochs}",
        )
        for batch_x, batch_y in val_progress:
            testx = batch_x.to(device).transpose(1, 3)
            testy = batch_y.to(device).transpose(1, 3)
            metrics = engine.eval(testx, testy[:, 0, :, :])
            valid_loss.append(metrics[0])
            valid_mape.append(metrics[1])
            valid_rmse.append(metrics[2])
            valid_wmape.append(metrics[3])

            val_progress.set_postfix(
                {
                    "Loss": f"{np.mean(valid_loss):.4f}",
                    "RMSE": f"{np.mean(valid_rmse):.4f}",
                    "MAPE": f"{np.mean(valid_mape):.4f}",
                    "WMAPE": f"{np.mean(valid_wmape):.4f}",
                }
            )

        mvalid_loss = float(np.mean(valid_loss))
        if not engine.is_in_warmup():
            engine.scheduler.step(mvalid_loss)

        his_loss.append(mvalid_loss)

        if mvalid_loss < loss:
            loss = mvalid_loss
            best_model_state = _clone_state_dict(engine.model)
            bestid = i
            epochs_since_best_mae = 0
        else:
            epochs_since_best_mae += 1

        if epochs_since_best_mae >= args.es_patience and i >= 80:
            break

    if bestid is None:
        print("No valid best epoch recorded.")
        return False

    print(
        f"Training completed. Best epoch: {bestid}, Valid loss: {round(his_loss[bestid - 1], 4)}"
    )

    if best_model_state is not None:
        engine.model.load_state_dict(best_model_state)
        engine.model.to(device)

    engine.model.eval()
    current_dtype = next(engine.model.parameters()).dtype
    amp_policy = resolve_runtime_amp(
        args.amp_mode, device, current_dtype == torch.float16
    )

    outputs = []
    realy = dataloader["y_test"].to(device).transpose(1, 3)[:, 0, :, :].float()

    for x, _ in dataloader["test_loader"]:
        testx = x.to(device).transpose(1, 3)
        with torch.no_grad():
            with make_autocast(
                device,
                dtype=amp_policy["autocast_dtype"],
                enabled=amp_policy["autocast_enabled"],
            ):
                preds = engine.model(testx).transpose(1, 3)
        if preds.dtype != torch.float32:
            preds = preds.float()
        outputs.append(preds.squeeze(1))

    yhat = torch.cat(outputs, dim=0)[: realy.size(0), ...]

    amae, amape, armse, awmape = [], [], [], []
    test_result = []

    for i in range(args.output_len):
        pred = scaler.inverse_transform(yhat[:, :, i])
        real = realy[:, :, i]
        metrics = metric(pred, real)

        test_result.append(
            pd.Series(
                dict(
                    horizon=i + 1,
                    test_mae=metrics[0],
                    test_rmse=metrics[2],
                    test_mape=metrics[1],
                    test_wmape=metrics[3],
                )
            )
        )
        amae.append(metrics[0])
        amape.append(metrics[1])
        armse.append(metrics[2])
        awmape.append(metrics[3])

    test_result.append(
        pd.Series(
            dict(
                horizon="avg",
                test_mae=np.mean(amae),
                test_rmse=np.mean(armse),
                test_mape=np.mean(amape),
                test_wmape=np.mean(awmape),
            )
        )
    )

    pd.DataFrame(test_result).round(8).to_csv(
        os.path.join(output_dir, "test_results.csv"), index=False
    )

    print(
        f"Test MAE: {np.mean(amae):.4f}, RMSE: {np.mean(armse):.4f}, MAPE: {np.mean(amape):.4f}, WMAPE: {np.mean(awmape):.4f}"
    )

    if best_model_state is not None:
        torch.save(best_model_state, os.path.join(output_dir, "best_model.pth"))

    if not args.is_transfer:
        engine.model.save_component_A(
            os.path.join(output_dir, f"best_epoch_{bestid}_component_A.pth")
        )
        engine.model.save_component_B(
            os.path.join(output_dir, f"best_epoch_{bestid}_component_B.pth")
        )

    return True


if __name__ == "__main__":
    MAX_RETRIES = 3
    retry_count = 0
    while retry_count < MAX_RETRIES:
        t1 = time.time()
        result = main(retry_count=retry_count)
        t2 = time.time()
        if result:
            print("Total time spent: {:.4f}".format(t2 - t1))
            break
        retry_count += 1
        print(f"Retrying... ({retry_count}/{MAX_RETRIES})")
