"""NanoWakeWord Training Pipeline.

A UV-based CLI for training custom wake word models with NanoWakeWord.
Adapted from the official Colab notebook by the NanoWakeWord team.

Usage:
    uv run python main.py prepare-data                    # download datasets
    uv run python main.py create-config                    # generate training config
    uv run python main.py train                            # run training
    uv run python main.py all                              # full pipeline
"""

# ---------------------------------------------------------------------------
# Shim: pkg_resources was removed from setuptools >=81 and Python 3.13.
# The 'pronouncing' package imports resource_stream from it at module level.
# ---------------------------------------------------------------------------
import importlib.resources
import importlib.util
import sys
import types

if importlib.util.find_spec("pkg_resources") is None:
    _pkg_resources = types.ModuleType("pkg_resources")

    def _resource_stream(package, resource):
        return importlib.resources.open_binary(package, resource)

    _pkg_resources.resource_stream = _resource_stream
    sys.modules["pkg_resources"] = _pkg_resources

# ---------------------------------------------------------------------------
# Fix fork+ONNX deadlock: use spawn instead of fork for multiprocessing.
# Must happen before any worker pools are created.
# ---------------------------------------------------------------------------
import multiprocessing
if multiprocessing.get_start_method(allow_none=True) != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

# ---------------------------------------------------------------------------
# Suppress noisy torchaudio deprecation warnings (upstream issue, not ours).
# ---------------------------------------------------------------------------
import warnings
warnings.filterwarnings("ignore", message=".*torchaudio.*load_with_torchcodec.*")
warnings.filterwarnings("ignore", message=".*StreamingMediaDecoder has been deprecated.*")

# ---------------------------------------------------------------------------

import argparse
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import yaml
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Step 1: Prepare Data
# ---------------------------------------------------------------------------

def prepare_data(args):
    """Download RIR and background noise datasets."""
    from huggingface_hub import hf_hub_download, list_repo_files

    ucfg = _load_user_config(args.user_config)
    data_dir = ucfg.get("data_dir", "./data")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    # --- RIR data ---
    rir_dir = Path(data_dir) / "rir"
    rir_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading RIR dataset...")
    repo_id = "davidscripka/MIT_environmental_impulse_responses"
    all_files = [
        f for f in list_repo_files(repo_id, repo_type="dataset")
        if f.endswith(".wav")
    ]

    for hf_path in tqdm(all_files, desc="RIR files"):
        filename = os.path.basename(hf_path)
        save_path = rir_dir / filename
        if save_path.exists():
            continue
        local_file = hf_hub_download(
            repo_id=repo_id,
            filename=hf_path,
            repo_type="dataset",
        )
        shutil.copy(local_file, save_path)

    # --- Background noise data ---
    noise_dir = Path(data_dir) / "background_noise"
    noise_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading background noise dataset (ESC-50)...")
    api_url = "https://api.github.com/repos/karolpiczak/ESC-50/contents/audio"
    resp = requests.get(api_url, timeout=30)
    resp.raise_for_status()
    files = [f["name"] for f in resp.json() if f["name"].endswith(".wav")]
    base_url = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/"

    def _download(fname):
        path = noise_dir / fname
        if path.exists():
            return
        r = requests.get(base_url + fname, stream=True, timeout=60)
        if r.status_code == 200:
            with open(path, "wb") as f:
                for chunk in r.iter_content(8192):
                    f.write(chunk)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(tqdm(pool.map(_download, files), total=len(files), desc="Noise files"))

    print("Data preparation complete.")


# ---------------------------------------------------------------------------
# Step 2: Create Config
# ---------------------------------------------------------------------------

USER_CONFIG_PATH = Path(__file__).parent / "default_config.yaml"


def _load_user_config(path=None):
    """Load the user-facing default_config.yaml."""
    p = Path(path) if path else USER_CONFIG_PATH
    if not p.exists():
        print(f"Error: user config not found at {p}")
        raise SystemExit(1)
    with open(p) as f:
        return yaml.safe_load(f)


def _build_config(ucfg):
    """Expand the simplified user config into the full training config."""
    data_dir = ucfg.get("data_dir", "./data")
    output_dir = ucfg.get("output_dir", "./trained_models")
    model_name = ucfg.get("model_name", "tars_A_v1")
    model_features = f"{output_dir}/{model_name}/features"

    cfg = {
        "model_name": model_name,
        "output_dir": output_dir,
        "target_phrase": ucfg.get("target_phrase", "TARS"),

        "positive_data_path": f"{data_dir}/positive",
        "negative_data_path": f"{data_dir}/negative",
        "background_paths": [f"{data_dir}/background_noise"],
        "rir_paths": [f"{data_dir}/rir"],

        "model_type": ucfg.get("model_type", "dnn"),
        "layer_size": ucfg.get("layer_size", 32),
        "n_blocks": ucfg.get("n_blocks", 3),
        "dropout_prob": ucfg.get("dropout_prob", 0.2),

        "steps": ucfg.get("steps", 20000),
        "stabilization_steps": ucfg.get("stabilization_steps", 10000),
        "optimizer_type": ucfg.get("optimizer_type", "adamw"),
        "learning_rate_max": ucfg.get("learning_rate_max", 0.001),
        "lr_scheduler_type": ucfg.get("lr_scheduler_type", "onecycle"),
        "weight_decay": ucfg.get("weight_decay", 0.01),
        "momentum": ucfg.get("momentum", 0.9),
        "num_workers": ucfg.get("num_workers", 8),

        "batch_composition": {"t": 80, "n": 100, "hn": 40, "b": 40},

        "augmentation_settings": ucfg.get("augmentation", {
            "min_snr_in_db": -10.0,
            "max_snr_in_db": 20.0,
            "rir_prob": 0,
            "pitch_prob": 0.2,
            "min_pitch_semitones": -2.0,
            "max_pitch_semitones": 2.0,
            "gain_prob": 0.9,
            "min_gain_in_db": -6.0,
            "max_gain_in_db": 6.0,
            "colored_noise_prob": 0,
            "bg_noise_prob": 0,
        }),
        "augmentation_batch_size": ucfg.get("augmentation_batch_size", 16),
        "feature_gen_cpu_ratio": ucfg.get("feature_gen_cpu_ratio", 1.0),

        "checkpoint_averaging_top_k": ucfg.get("checkpoint_averaging_top_k", 5),
        "checkpointing": ucfg.get("checkpointing", {
            "enabled": True, "interval_steps": 1000, "limit": 2,
        }),
        "early_stopping_patience": ucfg.get("early_stopping_patience", 0),
        "main_delta": ucfg.get("main_delta", 0.0001),
        "onnx_opset_version": ucfg.get("onnx_opset_version", 17),
        "show_training_summary": True,
        "debug_mode": ucfg.get("debug_mode", True),
        "ema_alpha": ucfg.get("ema_alpha", 0.01),

        "generate_clips": ucfg.get("generate_clips", True),
        "transform_clips": ucfg.get("transform_clips", True),
        "train_model": ucfg.get("train_model", True),
        "overwrite": ucfg.get("overwrite", False),
    }

    # --- Feature manifest (derived from paths) ---
    cfg["feature_manifest"] = {
        "targets": {"t": f"{model_features}/positive_features.npy"},
        "negatives": {
            "n": f"{model_features}/negative_features.npy",
            "hn": f"{model_features}/hard_negative_features.npy",
            "b": f"{model_features}/pure_noise_features.npy",
        },
        "targets_val": {"t_v": f"{model_features}/positive_features.npy"},
        "negatives_val": {
            "n_v": f"{model_features}/negative_features.npy",
            "b_v": f"{model_features}/pure_noise_features.npy",
        },
    }

    # --- Data generation tasks (driven by user config counts) ---
    custom_phrases = ucfg.get("custom_negatives", [])
    cfg["data_generation_tasks"] = [
        {
            "name": "positive_data",
            "enabled": True,
            "output_dir": f"{data_dir}/positive",
            "num_samples": ucfg.get("positive_samples", 2500),
            "file_prefix": "pos",
            "text_source": {"type": "fixed_phrase"},
        },
        {
            "name": "Adversarial Negatives",
            "enabled": True,
            "output_dir": f"{data_dir}/negative_auto",
            "num_samples": ucfg.get("adversarial_neg_samples", 5000),
            "file_prefix": "neg_auto",
            "text_source": {
                "type": "auto_adversarial",
                "include_input_words": True,
                "include_partial_phrase": True,
                "multi_word_prob": 0.5,
                "max_multi_word_len": 3,
            },
        },
        {
            "name": "Phoneme Hard Negatives",
            "enabled": True,
            "output_dir": f"{data_dir}/negative_phoneme",
            "num_samples": ucfg.get("phoneme_neg_samples", 3000),
            "file_prefix": "neg_ph",
            "text_source": {"type": "phoneme_adversarial", "min_distance": 0.3},
        },
        {
            "name": "Custom Negatives",
            "enabled": bool(custom_phrases),
            "output_dir": f"{data_dir}/negative",
            "num_samples": len(custom_phrases) * ucfg.get("custom_neg_repeat_each", 10),
            "file_prefix": "neg_custom",
            "text_source": {
                "type": "from_list",
                "phrases": custom_phrases,
                "repeat_each": ucfg.get("custom_neg_repeat_each", 10),
            },
        },
    ]

    # --- Feature generation manifest ---
    cfg["feature_generation_manifest"] = {
        "pos_features": {
            "input_audio_dirs": [f"{data_dir}/positive"],
            "output_filename": "positive_features.npy",
            "use_background_noise": False,
            "use_rir": False,
            "augmentation_rounds": 10,
        },
        "negatives_auto": {
            "input_audio_dirs": [f"{data_dir}/negative_auto"],
            "output_filename": "negative_features.npy",
            "use_background_noise": False,
            "use_rir": False,
            "augmentation_rounds": 10,
        },
        "negatives_phoneme": {
            "input_audio_dirs": [f"{data_dir}/negative_phoneme"],
            "output_filename": "hard_negative_features.npy",
            "use_background_noise": False,
            "use_rir": False,
            "augmentation_rounds": 1,
        },
        "pure_ambient_noise": {
            "input_audio_dirs": [f"{data_dir}/background_noise"],
            "output_filename": "pure_noise_features.npy",
            "use_background_noise": False,
            "augmentation_rounds": 3,
            "augmentation_settings": {
                "PitchShift": 0.6,
                "Gain": 1.0,
                "RIR": 0.5,
            },
        },
    }

    return cfg


def create_config(args):
    """Generate config.yaml from default_config.yaml."""
    ucfg = _load_user_config(args.user_config)
    cfg = _build_config(ucfg)
    config_path = Path(args.config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    print(f"Training config written to {config_path}")
    print(
        "NOTE: Set generate_clips/transform_clips to False in default_config.yaml "
        "if you don't need to regenerate data/features on subsequent runs."
    )


# ---------------------------------------------------------------------------
# Step 3: Train
# ---------------------------------------------------------------------------

def train_model(args):
    """Run NanoWakeWord training."""
    from nanowakeword.trainer import train

    config_path = args.config_path
    if not Path(config_path).exists():
        print(f"Error: config file not found at {config_path}")
        print("Run 'create-config' first.")
        raise SystemExit(1)

    print("Starting NanoWakeWord training...")
    train(["--config_path", config_path])
    print("\nTraining complete! Check the trained_models/ directory for outputs.")


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_all(args):
    """Run the full pipeline: prepare data -> create config -> train."""
    prepare_data(args)
    create_config(args)
    train_model(args)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_common_args(parser):
    parser.add_argument(
        "--user-config", default="./default_config.yaml",
        help="Path to user config (default: ./default_config.yaml)",
    )
    parser.add_argument(
        "--config-path", default="./config.yaml",
        help="Path to generated training config (default: ./config.yaml)",
    )


def main():
    parser = argparse.ArgumentParser(
        description="NanoWakeWord Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_data = subparsers.add_parser("prepare-data", help="Download RIR and noise datasets")
    _add_common_args(p_data)
    p_data.set_defaults(func=prepare_data)

    p_config = subparsers.add_parser("create-config", help="Generate config.yaml from default_config.yaml")
    _add_common_args(p_config)
    p_config.set_defaults(func=create_config)

    p_train = subparsers.add_parser("train", help="Run model training")
    _add_common_args(p_train)
    p_train.set_defaults(func=train_model)

    p_all = subparsers.add_parser("all", help="Run full pipeline (data + config + train)")
    _add_common_args(p_all)
    p_all.set_defaults(func=run_all)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
