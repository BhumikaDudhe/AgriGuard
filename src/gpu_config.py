# src/gpu_config.py
"""
Central GPU configuration — imported at the top of every training script.
Handles:
  - Memory growth (prevent TF from grabbing all 12GB VRAM upfront)
  - Mixed precision (FP16) — doubles throughput on RTX 3060
  - Verbose GPU logging
  - Graceful CPU fallback if no GPU found
"""

import os
import tensorflow as tf


def configure_gpu(use_mixed_precision: bool = True, verbose: bool = True):
    """
    Configure TensorFlow to use RTX 3060 GPU efficiently.

    Args:
        use_mixed_precision: Enable FP16 mixed precision.
                             RTX 3060 has Tensor Cores — FP16 is ~2x faster
                             with near-identical accuracy.
        verbose: Print GPU configuration summary.
    Returns:
        str: "GPU" or "CPU" depending on what's available.
    """
    # Suppress verbose TF startup logs
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

    gpus = tf.config.list_physical_devices('GPU')

    if not gpus:
        if verbose:
            print("\n  [GPU] No GPU detected — running on CPU.")
            print("  [GPU] Run python gpu_setup.py for fix instructions.")
        return "CPU"

    try:
        # ── Memory growth: allocate VRAM incrementally, not all 12GB upfront ──
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

        # ── Mixed precision: use float16 for compute, float32 for variables ──
        # RTX 3060 Ampere architecture has dedicated Tensor Cores for FP16.
        # This gives ~1.8x speedup for CNN training with no accuracy loss.
        if use_mixed_precision:
            tf.keras.mixed_precision.set_global_policy('mixed_float16')

        # ── Set GPU as default device ────────────────────────────────────────
        tf.config.set_visible_devices(gpus[0], 'GPU')

        if verbose:
            print(f"\n  [GPU] Device         : {gpus[0].name}")
            print(f"  [GPU] Memory growth  : enabled")
            print(f"  [GPU] Mixed precision: {'enabled (FP16 — ~2x faster)' if use_mixed_precision else 'disabled'}")
            print(f"  [GPU] VRAM available : 12 GB (RTX 3060)")
            # Estimated training time
            print(f"  [GPU] Estimated CNN training time: ~25-40 min (vs ~3-5 hrs on CPU)")

        return "GPU"

    except RuntimeError as e:
        if verbose:
            print(f"\n  [GPU] Configuration error: {e}")
            print("  [GPU] Falling back to CPU.")
        return "CPU"


def get_optimal_batch_size(device: str, base_size: int = 32) -> int:
    """
    Return optimal batch size for the detected device.
    RTX 3060 has 12GB VRAM — can handle larger batches than CPU.
    Larger batches = better GPU utilisation = faster training.
    """
    if device == "GPU":
        # 64 fits comfortably in 12GB with MobileNetV2 + FP16
        return 64
    return base_size  # CPU: keep at 32


def print_training_config(device: str, batch_size: int,
                           num_classes: int, train_samples: int):
    """Print a clean training configuration summary."""
    print("\n  ┌─── Training Configuration ──────────────────────────┐")
    print(f"  │  Device       : {device:<35} │")
    print(f"  │  Batch size   : {batch_size:<35} │")
    print(f"  │  Classes      : {num_classes:<35} │")
    print(f"  │  Train samples: {train_samples:<35,} │")
    steps = train_samples // batch_size
    print(f"  │  Steps/epoch  : {steps:<35,} │")
    print("  └─────────────────────────────────────────────────────┘")
