import argparse
import os


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", type=str, default="cuda:0", help="cuda device number"
    )
    parser.add_argument("--data", type=str, default="", help="data path")
    parser.add_argument("--input_dim", type=int, default=3, help="input_dim")
    parser.add_argument("--channels", type=int, default=64, help="number of features")
    parser.add_argument("--num_nodes", type=int, default=250, help="number of nodes")
    parser.add_argument("--input_len", type=int, default=6, help="input_len")
    parser.add_argument("--output_len", type=int, default=1, help="out_len")
    parser.add_argument("--batch_size", type=int, default=64, help="batch size")
    parser.add_argument("--dropout", type=float, default=0.1, help="dropout rate")
    parser.add_argument(
        "--weight_decay", type=float, default=0.0001, help="weight decay rate"
    )
    parser.add_argument("--print_every", type=int, default=50, help="")
    parser.add_argument("--epochs", type=int, default=200, help="100~500")
    parser.add_argument(
        "--es_patience", type=int, default=60, help="early stopping patience"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=0.0005, help="learning rate"
    )
    parser.add_argument(
        "--lr_decay", type=float, default=0.2, help="learning rate decay"
    )
    parser.add_argument(
        "--lr_decay_patience", type=int, default=30, help="learning rate decay patience"
    )
    parser.add_argument(
        "--min_learning_rate", type=float, default=5e-5, help="minimum learning rate"
    )
    parser.add_argument(
        "--gpt_layers", type=int, default=6, help="number of gpt layers"
    )
    parser.add_argument("--U", type=int, default=1, help="U")
    parser.add_argument("--model", type=str, default="", help="model name")
    parser.add_argument(
        "--load_model", type=str, default=None, help="path to pretrained model"
    )
    parser.add_argument(
        "--save",
        type=str,
        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs"),
        help="save path",
    )
    parser.add_argument("--gpt_path", type=str, default="", help="pretrained gpt path")
    parser.add_argument(
        "--pretrain_model",
        type=str,
        default="gpt2",
        choices=["gpt2", "qwen3-0.6b"],
        help="which pretrained model to use (gpt2/qwen3-0.6b)",
    )
    parser.add_argument("--use_lora", type=str, default="True", help="use lora")
    parser.add_argument("--lora_r", type=int, default=8, help="lora r")
    parser.add_argument("--lora_alpha", type=int, default=32, help="lora alpha")
    parser.add_argument(
        "--seed", type=int, default=42, help="random seed for reproducibility"
    )
    parser.add_argument(
        "--train_ratio",
        type=int,
        default=100,
        help="percentage of training data to use (10, 20, ..., 100)",
    )
    parser.add_argument(
        "--is_transfer",
        type=lambda x: str(x).lower() == "true",
        default=False,
        help="whether to use transfer learning",
    )
    parser.add_argument(
        "--source_nodes",
        type=int,
        default=None,
        help="number of nodes in source domain",
    )
    parser.add_argument(
        "--pretrained_model_path",
        type=str,
        default=None,
        help="path to pretrained component prefix (without _A.pth / _B.pth suffix)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=-1,
        help="DataLoader num_workers (-1 for safe auto-detect)",
    )
    parser.add_argument(
        "--fix_mode",
        type=str,
        default="engineering",
        choices=["engineering", "full"],
        help=(
            "'engineering' enables stability fixes while keeping paper-aligned legacy switches; "
            "'full' also enables multi-head attention, branch pruning, standard warmup, BF16/AMP, and post-PLM alignment."
        ),
    )
    parser.add_argument(
        "--attention_mode",
        type=str,
        default="auto",
        choices=["auto", "legacy", "fixed"],
        help="temporal_attention mode ('legacy' or 'fixed' multi-head cross-node attention)",
    )
    parser.add_argument(
        "--prune_unused_branches",
        type=str,
        default="auto",
        choices=["auto", "false", "true"],
        help="whether to prune unused branch parameters in GDAConv/FeatureProjectionLayer",
    )
    parser.add_argument(
        "--lr_schedule_mode",
        type=str,
        default="auto",
        choices=["auto", "legacy", "standard_warmup"],
        help="LR schedule mode ('legacy' or 'standard_warmup')",
    )
    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=5,
        help="linear warmup epochs when lr_schedule_mode=standard_warmup",
    )
    parser.add_argument(
        "--amp_mode",
        type=str,
        default="auto",
        choices=["auto", "legacy", "bf16", "fp16_amp", "fp32"],
        help="precision mode ('legacy', 'bf16', 'fp16_amp', 'fp32')",
    )
    parser.add_argument(
        "--plm_hook_point",
        type=str,
        default="auto",
        choices=["auto", "to_plm", "plm"],
        help="domain-shift regularizer hook point ('to_plm' or 'plm')",
    )
    parser.add_argument(
        "--reg_method",
        type=str,
        default="simple_cosine",
        choices=[
            "simple_cosine",
            "sliced_mmd",
            "learned_projection",
            "kernel_alignment",
            "cosine_similarity",
            "none",
        ],
        help="domain-shift regularization method ('none' disables regularizer)",
    )
    parser.add_argument(
        "--reg_phi",
        type=float,
        default=0.01,
        help="domain-shift regularization weight phi",
    )
    args = parser.parse_args()
    return resolve_fix_flags(args)


def resolve_fix_flags(args):
    """Resolve 'auto' switches according to --fix_mode."""
    is_full = getattr(args, "fix_mode", "engineering") == "full"

    if args.attention_mode == "auto":
        args.attention_mode = "fixed" if is_full else "legacy"
    if args.prune_unused_branches == "auto":
        args.prune_unused_branches = is_full
    else:
        args.prune_unused_branches = str(args.prune_unused_branches).lower() == "true"
    if args.lr_schedule_mode == "auto":
        args.lr_schedule_mode = "standard_warmup" if is_full else "legacy"
    if args.amp_mode == "auto":
        args.amp_mode = "bf16" if is_full else "legacy"
    if args.plm_hook_point == "auto":
        args.plm_hook_point = "plm" if is_full else "to_plm"

    return args
