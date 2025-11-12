import sys

sys.path.append('.')

import yaml
import argparse
import logging

from easydict import EasyDict
from utils.others import setup_seed
from utils.module_loader import *

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run(config):
    # Check if using TPU and verify compatibility
    if config.Trainer.get('accelerator') == 'tpu':
        try:
            from utils.tpu_utils import is_tpu_available, check_model_compatibility

            if not is_tpu_available():
                logger.error("TPU requested but not available. Please check your environment.")
                logger.info("For TPU support, install: pip install -r requirements-tpu.txt")
                logger.info("And ensure you're running on a TPU-enabled instance.")
                sys.exit(1)

            logger.info("TPU detected and available for training")

        except ImportError:
            logger.error("TPU utilities not found. Please ensure utils/tpu_utils.py is available.")
            sys.exit(1)

    # Initialize a model
    model = load_model(config.model)

    # Check model compatibility with TPU if using TPU
    if config.Trainer.get('accelerator') == 'tpu':
        from utils.tpu_utils import check_model_compatibility
        is_compatible, warnings = check_model_compatibility(model)

        if warnings:
            logger.warning("Model compatibility warnings for TPU:")
            for warning in warnings:
                logger.warning(f"  - {warning}")

        if is_compatible:
            logger.info("Model appears to be compatible with TPU training")
        else:
            logger.warning("Model may have compatibility issues with TPU. Proceeding anyway...")

    # for i, (name, param) in enumerate(model.named_parameters()):
    #     print(f"{i}: {name}", param.requires_grad, id(param))
    # return

    # Initialize a dataset
    data_module = load_dataset(config.dataset)

    # Initialize a trainer
    trainer = load_trainer(config)

    # Train and validate
    trainer.fit(model=model, datamodule=data_module)

    # Load best model and test performance
    if model.save_path is not None:
        if config.model.kwargs.get("use_lora", False):
            # Load LoRA model
            config.model.kwargs.lora_config_path = model.save_path
            model = load_model(config.model)

        else:
            model.load_checkpoint(model.save_path, load_prev_scheduler=model.load_prev_scheduler)

    trainer.test(model=model, datamodule=data_module)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', help="running configurations", type=str, required=True)
    return parser.parse_args()


def main(args):
    with open(args.config, 'r', encoding='utf-8') as r:
        config = EasyDict(yaml.safe_load(r))

    if config.setting.seed:
        setup_seed(config.setting.seed)

    # set os environment variables
    for k, v in config.setting.os_environ.items():
        if v is not None and k not in os.environ:
            os.environ[k] = str(v)

        elif k in os.environ:
            # override the os environment variables
            config.setting.os_environ[k] = os.environ[k]

    # Only the root node will print the log
    # Handle both GPU (NODE_RANK) and TPU (XLA rank) cases
    is_root_node = True

    if 'NODE_RANK' in config.setting.os_environ and config.setting.os_environ.NODE_RANK is not None:
        is_root_node = config.setting.os_environ.NODE_RANK == 0

    # For TPU, check XLA ordinal
    if config.Trainer.get('accelerator') == 'tpu':
        try:
            from utils.tpu_utils import is_tpu_available
            if is_tpu_available():
                import torch_xla.core.xla_model as xm
                is_root_node = xm.get_ordinal() == 0
        except Exception:
            pass  # If TPU check fails, assume root node

    if not is_root_node:
        config.Trainer.logger = False

    run(config)


if __name__ == '__main__':
    main(get_args())