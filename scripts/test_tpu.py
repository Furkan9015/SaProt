#!/usr/bin/env python
"""
Quick TPU compatibility test for SaProt.

This script tests:
1. TPU availability
2. XLA device initialization
3. Simple tensor operations on TPU
4. Model loading compatibility

Usage:
    python scripts/test_tpu.py
"""

import sys
sys.path.append('.')

import torch
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_tpu_availability():
    """Test if TPU is available."""
    logger.info("=" * 60)
    logger.info("TEST 1: TPU Availability")
    logger.info("=" * 60)

    try:
        from utils.tpu_utils import is_tpu_available, print_tpu_info

        if is_tpu_available():
            logger.info("✅ TPU is available!")
            print_tpu_info()
            return True
        else:
            logger.error("❌ TPU is not available")
            logger.info("Make sure you:")
            logger.info("  1. Are running on a TPU-enabled VM")
            logger.info("  2. Have installed torch-xla: pip install -r requirements-tpu.txt")
            return False

    except ImportError as e:
        logger.error(f"❌ Failed to import TPU utilities: {e}")
        logger.info("Install TPU dependencies: pip install -r requirements-tpu.txt")
        return False


def test_xla_device():
    """Test XLA device initialization."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 2: XLA Device Initialization")
    logger.info("=" * 60)

    try:
        from utils.tpu_utils import get_xla_device
        import torch_xla.core.xla_model as xm

        device = get_xla_device()
        logger.info(f"✅ XLA device obtained: {device}")

        # Test device properties
        ordinal = xm.get_ordinal()
        world_size = xm.xrt_world_size()
        logger.info(f"   Current rank: {ordinal}")
        logger.info(f"   Total TPU cores: {world_size}")

        return True

    except Exception as e:
        logger.error(f"❌ Failed to initialize XLA device: {e}")
        return False


def test_tensor_operations():
    """Test basic tensor operations on TPU."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 3: Tensor Operations on TPU")
    logger.info("=" * 60)

    try:
        from utils.tpu_utils import get_xla_device
        import torch_xla.core.xla_model as xm

        device = get_xla_device()

        # Create tensors on TPU
        logger.info("Creating tensors on TPU...")
        x = torch.randn(3, 3, device=device)
        y = torch.randn(3, 3, device=device)

        # Perform operations
        logger.info("Performing matrix multiplication...")
        z = torch.matmul(x, y)

        # Mark step to execute
        xm.mark_step()

        logger.info(f"✅ Matrix multiplication successful!")
        logger.info(f"   Result shape: {z.shape}")
        logger.info(f"   Result device: {z.device}")

        # Test more operations
        logger.info("Testing additional operations...")
        result = (x + y) * 2.0 - z
        xm.mark_step()

        logger.info("✅ All tensor operations successful!")

        return True

    except Exception as e:
        logger.error(f"❌ Tensor operations failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_loading():
    """Test loading a transformer model on TPU."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 4: Model Loading on TPU")
    logger.info("=" * 60)

    try:
        from utils.tpu_utils import get_xla_device, check_model_compatibility
        import torch_xla.core.xla_model as xm

        device = get_xla_device()

        # Create a simple transformer-like model
        logger.info("Creating test model...")
        model = torch.nn.Sequential(
            torch.nn.Linear(768, 768),
            torch.nn.GELU(),
            torch.nn.Linear(768, 768),
        ).to(device)

        logger.info(f"✅ Model created and moved to TPU!")
        logger.info(f"   Model device: {next(model.parameters()).device}")

        # Test forward pass
        logger.info("Testing forward pass...")
        x = torch.randn(2, 512, 768, device=device)  # (batch, seq, hidden)
        output = model(x)
        xm.mark_step()

        logger.info(f"✅ Forward pass successful!")
        logger.info(f"   Input shape: {x.shape}")
        logger.info(f"   Output shape: {output.shape}")

        # Check model compatibility
        logger.info("Checking model compatibility...")
        is_compatible, warnings = check_model_compatibility(model)

        if is_compatible:
            logger.info("✅ Model is compatible with TPU!")
        else:
            logger.warning("⚠️  Model has compatibility warnings:")
            for warning in warnings:
                logger.warning(f"   - {warning}")

        return True

    except Exception as e:
        logger.error(f"❌ Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_memory():
    """Test TPU memory information."""
    logger.info("\n" + "=" * 60)
    logger.info("TEST 5: TPU Memory Information")
    logger.info("=" * 60)

    try:
        from utils.tpu_utils import print_memory_info

        print_memory_info()
        logger.info("✅ Memory information retrieved!")

        return True

    except Exception as e:
        logger.error(f"❌ Failed to get memory info: {e}")
        return False


def run_all_tests():
    """Run all TPU tests."""
    logger.info("\n" + "=" * 60)
    logger.info("SaProt TPU Compatibility Test Suite")
    logger.info("=" * 60)

    results = []

    # Test 1: TPU Availability
    results.append(("TPU Availability", test_tpu_availability()))

    if not results[-1][1]:
        logger.error("\n❌ TPU is not available. Skipping remaining tests.")
        return False

    # Test 2: XLA Device
    results.append(("XLA Device Initialization", test_xla_device()))

    # Test 3: Tensor Operations
    results.append(("Tensor Operations", test_tensor_operations()))

    # Test 4: Model Loading
    results.append(("Model Loading", test_model_loading()))

    # Test 5: Memory Info
    results.append(("Memory Information", test_memory()))

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("TEST SUMMARY")
    logger.info("=" * 60)

    all_passed = True
    for test_name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        logger.info(f"{test_name}: {status}")
        all_passed = all_passed and passed

    logger.info("=" * 60)

    if all_passed:
        logger.info("\n🎉 All tests passed! Your TPU setup is ready for SaProt training.")
        logger.info("\nNext steps:")
        logger.info("  1. Review TPU training guide: docs/TPU_TRAINING.md")
        logger.info("  2. Try a simple training run:")
        logger.info("     python scripts/training.py -c config/Thermostability/saprot_tpu.yaml")
        return True
    else:
        logger.error("\n❌ Some tests failed. Please check the errors above.")
        logger.info("\nTroubleshooting:")
        logger.info("  1. Ensure you're on a TPU VM: gcloud compute tpus list")
        logger.info("  2. Reinstall dependencies: pip install -r requirements-tpu.txt")
        logger.info("  3. Check TPU status: gcloud compute tpus describe <tpu-name>")
        logger.info("  4. See full guide: docs/TPU_TRAINING.md")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
