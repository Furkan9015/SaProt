import os
import copy
import pytorch_lightning as pl
import datetime
import wandb
import logging

from pytorch_lightning.loggers import WandbLogger
from model.model_interface import ModelInterface
from dataset.data_interface import DataInterface
from pytorch_lightning.strategies import DDPStrategy

logger = logging.getLogger(__name__)


def load_wandb(config):
    # initialize wandb
    wandb_config = config.setting.wandb_config
    wandb_logger = WandbLogger(project=wandb_config.project, config=config,
                               name=wandb_config.name,
                               settings=wandb.Settings(start_method='fork'))
    
    return wandb_logger


def load_model(config):
    # initialize model
    model_config = copy.deepcopy(config)
    kwargs = model_config.pop('kwargs')
    model_config.update(kwargs)
    return ModelInterface.init_model(**model_config)


def load_dataset(config):
    # initialize dataset
    dataset_config = copy.deepcopy(config)
    kwargs = dataset_config.pop('kwargs')
    dataset_config.update(kwargs)
    return DataInterface.init_dataset(**dataset_config)


# def load_plugins():
#     config = get_config()
#     # initialize plugins
#     plugins = []
#
#     if "Trainer_plugin" not in config.keys():
#         return plugins
#
#     if not config.Trainer.logger:
#         if hasattr(config.Trainer_plugin, "LearningRateMonitor"):
#             config.Trainer_plugin.pop("LearningRateMonitor", None)
#
#     if not config.Trainer.enable_checkpointing:
#         if hasattr(config.Trainer_plugin, "ModelCheckpoint"):
#             config.Trainer_plugin.pop("ModelCheckpoint", None)
#
#     for plugin, kwargs in config.Trainer_plugin.items():
#         plugins.append(eval(plugin)(**kwargs))
#
#     return plugins


# Initialize strategy
def load_strategy(config, accelerator="gpu"):
    """
    Load the appropriate strategy based on the accelerator type.

    Args:
        config: Strategy configuration
        accelerator: Type of accelerator ('gpu', 'tpu', 'cpu')

    Returns:
        Training strategy instance
    """
    config = copy.deepcopy(config)

    # Handle timeout for DDP strategy
    if "timeout" in config.keys():
        timeout = int(config.pop('timeout'))
        config["timeout"] = datetime.timedelta(seconds=timeout)

    # Use XLA strategy for TPU
    if accelerator == "tpu":
        try:
            from utils.tpu_utils import is_tpu_available

            if not is_tpu_available():
                logger.warning("TPU requested but not available. Falling back to CPU/GPU.")
                return DDPStrategy(**config)

            # For PyTorch Lightning with TPU, use XLAStrategy or 'auto'
            # The 'auto' strategy will automatically detect and use XLA for TPU
            logger.info("Using XLA strategy for TPU training")

            # Remove DDP-specific parameters that don't apply to XLA
            xla_config = {k: v for k, v in config.items()
                         if k not in ['timeout', 'process_group_backend']}

            # Return 'auto' strategy which will use XLA for TPU
            # or explicitly use XLAStrategy if available
            try:
                from pytorch_lightning.strategies import XLAStrategy
                return XLAStrategy(**xla_config)
            except ImportError:
                logger.info("XLAStrategy not found, using 'auto' strategy for TPU")
                return 'auto'

        except Exception as e:
            logger.error(f"Error initializing TPU strategy: {e}")
            logger.warning("Falling back to DDP strategy")
            return DDPStrategy(**config)

    # Default to DDP for GPU/CPU
    return DDPStrategy(**config)


# Initialize a pytorch lightning trainer
def load_trainer(config):
    trainer_config = copy.deepcopy(config.Trainer)

    # Get accelerator type
    accelerator = trainer_config.get('accelerator', 'gpu')

    # Initialize wandb
    if trainer_config.logger:
        trainer_config.logger = load_wandb(config)
    else:
        trainer_config.logger = False

    # Initialize plugins
    # plugins = load_plugins()

    # Initialize strategy
    strategy = load_strategy(trainer_config.pop('strategy'), accelerator=accelerator)

    # For TPU, print TPU info
    if accelerator == 'tpu':
        try:
            from utils.tpu_utils import print_tpu_info
            print_tpu_info()
        except Exception as e:
            logger.warning(f"Could not print TPU info: {e}")

    return pl.Trainer(**trainer_config, strategy=strategy, callbacks=[])
