"""
TPU utilities for SaProt training with torchax/PyTorch XLA.

This module provides helper functions for:
- Detecting TPU availability
- Initializing XLA devices
- Converting models to TPU-compatible format
- Performance monitoring and debugging
"""

import os
import sys
from typing import Optional, Any
import logging

logger = logging.getLogger(__name__)


def is_tpu_available() -> bool:
    """
    Check if TPU hardware is available.

    Returns:
        bool: True if TPU is available, False otherwise
    """
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm

        # Try to get TPU device
        device = xm.xla_device()
        return True
    except ImportError:
        logger.warning("torch_xla not installed. Install with: pip install -r requirements-tpu.txt")
        return False
    except Exception as e:
        logger.debug(f"TPU not available: {e}")
        return False


def is_torchax_available() -> bool:
    """
    Check if torchax is installed.

    Returns:
        bool: True if torchax is available, False otherwise
    """
    try:
        import torchax
        return True
    except ImportError:
        logger.warning("torchax not installed. Install with: pip install -r requirements-tpu.txt")
        return False


def get_xla_device():
    """
    Get the XLA device for TPU training.

    Returns:
        torch.device: XLA device object

    Raises:
        RuntimeError: If TPU is not available
    """
    if not is_tpu_available():
        raise RuntimeError(
            "TPU is not available. Make sure you're running on a TPU-enabled environment "
            "and have installed torch_xla: pip install -r requirements-tpu.txt"
        )

    import torch_xla.core.xla_model as xm
    return xm.xla_device()


def xla_device_count() -> int:
    """
    Get the number of available XLA devices (TPU cores).

    Returns:
        int: Number of TPU cores available
    """
    if not is_tpu_available():
        return 0

    try:
        import torch_xla.core.xla_model as xm
        return xm.xrt_world_size()
    except Exception as e:
        logger.warning(f"Could not determine TPU core count: {e}")
        return 0


def print_tpu_info():
    """
    Print information about the TPU environment.
    """
    print("=" * 60)
    print("TPU Environment Information")
    print("=" * 60)

    # Check TPU availability
    tpu_available = is_tpu_available()
    print(f"TPU Available: {tpu_available}")

    if not tpu_available:
        print("TPU not detected. Running on CPU/GPU.")
        print("=" * 60)
        return

    # Get XLA info
    import torch_xla.core.xla_model as xm

    device = xm.xla_device()
    print(f"XLA Device: {device}")
    print(f"TPU Cores: {xm.xrt_world_size()}")
    print(f"Local Rank: {xm.get_ordinal()}")

    # Check torchax
    torchax_available = is_torchax_available()
    print(f"Torchax Available: {torchax_available}")

    if torchax_available:
        import torchax
        print(f"Torchax Version: {torchax.__version__ if hasattr(torchax, '__version__') else 'unknown'}")

    # Environment variables
    print("\nRelevant Environment Variables:")
    env_vars = [
        'TPU_NAME',
        'TPU_NUM_DEVICES',
        'CLOUD_TPU_TASK_ID',
        'XRT_TPU_CONFIG',
        'PJRT_DEVICE',
    ]
    for var in env_vars:
        value = os.environ.get(var, 'Not set')
        print(f"  {var}: {value}")

    print("=" * 60)


def mark_step():
    """
    Mark a step for XLA execution.

    This tells XLA to execute all pending operations. Should be called
    after each training step for optimal performance.
    """
    if is_tpu_available():
        import torch_xla.core.xla_model as xm
        xm.mark_step()


def optimizer_step(optimizer, barrier: bool = False, optimizer_args: Optional[dict] = None):
    """
    Perform an optimizer step with XLA-specific handling.

    Args:
        optimizer: PyTorch optimizer
        barrier: Whether to add a barrier before stepping
        optimizer_args: Additional arguments to pass to optimizer.step()
    """
    import torch_xla.core.xla_model as xm

    if optimizer_args is None:
        optimizer_args = {}

    xm.optimizer_step(optimizer, barrier=barrier, optimizer_args=optimizer_args)


def save_checkpoint(state_dict: dict, path: str):
    """
    Save a checkpoint with XLA synchronization.

    Args:
        state_dict: Model state dict to save
        path: Path to save checkpoint
    """
    import torch
    import torch_xla.core.xla_model as xm

    # Only save from master process
    if xm.get_ordinal() == 0:
        # Ensure all pending operations are complete
        xm.mark_step()

        # Save checkpoint
        torch.save(state_dict, path)
        logger.info(f"Checkpoint saved to {path}")


def synchronize_processes():
    """
    Synchronize all TPU processes.

    Useful for ensuring all processes reach the same point before continuing.
    """
    if is_tpu_available():
        import torch_xla.core.xla_model as xm
        xm.rendezvous("synchronize_processes")


def reduce_gradients(model):
    """
    Reduce gradients across all TPU cores.

    Args:
        model: PyTorch model with gradients
    """
    if is_tpu_available():
        import torch_xla.core.xla_model as xm
        xm.reduce_gradients(model)


def mesh_reduce(tag: str, data: Any, reduce_fn):
    """
    Perform a reduction operation across all TPU cores.

    Args:
        tag: Unique identifier for this reduction
        data: Data to reduce
        reduce_fn: Reduction function (e.g., sum, mean)

    Returns:
        Reduced data
    """
    if is_tpu_available():
        import torch_xla.core.xla_model as xm
        return xm.mesh_reduce(tag, data, reduce_fn)
    return data


def master_print(*args, **kwargs):
    """
    Print only from the master TPU process (rank 0).

    Args:
        *args: Arguments to print
        **kwargs: Keyword arguments to print
    """
    if not is_tpu_available():
        print(*args, **kwargs)
        return

    import torch_xla.core.xla_model as xm
    if xm.get_ordinal() == 0:
        print(*args, **kwargs)


class TPUProfiler:
    """
    Context manager for TPU profiling.

    Example:
        with TPUProfiler(output_dir="./tpu_profiles"):
            # Training code here
            pass
    """

    def __init__(self, output_dir: str = "./tpu_profiles"):
        self.output_dir = output_dir
        self.server = None

    def __enter__(self):
        if not is_tpu_available():
            logger.warning("TPU not available, profiling disabled")
            return self

        import torch_xla.debug.profiler as xp

        os.makedirs(self.output_dir, exist_ok=True)
        self.server = xp.start_server(9012)
        logger.info(f"TPU profiler server started. Traces will be saved to {self.output_dir}")
        logger.info("Capture traces with: capture_tpu_profile -tpu_zone=<zone> -duration_ms=10000 -num_tracing_attempts=5")

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.server:
            logger.info("Stopping TPU profiler server")


def check_nan_inf(tensor, name: str = "tensor"):
    """
    Check for NaN or Inf values in a tensor (useful for debugging TPU training).

    Args:
        tensor: Tensor to check
        name: Name of the tensor for logging

    Returns:
        bool: True if NaN/Inf detected, False otherwise
    """
    import torch

    if torch.isnan(tensor).any():
        logger.error(f"NaN detected in {name}")
        return True

    if torch.isinf(tensor).any():
        logger.error(f"Inf detected in {name}")
        return True

    return False


def get_memory_info():
    """
    Get memory usage information for TPU.

    Returns:
        dict: Memory usage statistics
    """
    if not is_tpu_available():
        return {}

    try:
        import torch_xla.core.xla_model as xm

        memory_info = xm.get_memory_info(xm.xla_device())
        return memory_info
    except Exception as e:
        logger.warning(f"Could not get TPU memory info: {e}")
        return {}


def print_memory_info():
    """
    Print memory usage information for TPU.
    """
    memory_info = get_memory_info()

    if not memory_info:
        master_print("Memory information not available")
        return

    master_print("=" * 60)
    master_print("TPU Memory Information")
    master_print("=" * 60)

    for key, value in memory_info.items():
        # Convert bytes to GB if it's a size value
        if 'bytes' in key.lower() or 'size' in key.lower():
            value_gb = value / (1024 ** 3)
            master_print(f"{key}: {value_gb:.2f} GB ({value:,} bytes)")
        else:
            master_print(f"{key}: {value}")

    master_print("=" * 60)


# Compatibility checks for model operations
def check_model_compatibility(model):
    """
    Check if a PyTorch model is compatible with TPU/XLA.

    This performs basic checks for known incompatibilities.

    Args:
        model: PyTorch model to check

    Returns:
        tuple: (is_compatible, list of warnings)
    """
    warnings = []

    # Check for in-place operations (common issue with XLA)
    for name, module in model.named_modules():
        if hasattr(module, 'inplace') and module.inplace:
            warnings.append(f"In-place operation detected in {name}. May cause issues with XLA.")

    # Check for custom CUDA operations
    for name, module in model.named_modules():
        if 'cuda' in type(module).__name__.lower():
            warnings.append(f"CUDA-specific module detected: {name}. May not work on TPU.")

    is_compatible = len(warnings) == 0

    return is_compatible, warnings
