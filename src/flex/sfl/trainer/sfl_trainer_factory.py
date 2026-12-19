from __future__ import annotations

from .sfl_trainer_abc import AbstractSflTrainer
from .sfl_trainer_args import SflTrainerArgs


class SflTrainerFactory:
    '''
    ' SFL trainer factory, the split-learning counterpart of ModelTrainerFactory
    '''

    @staticmethod
    def create_args(config_dict: dict, is_clone_dict: bool = False) -> SflTrainerArgs:
        """
        " Static method to create SFL trainer args
        """
        return SflTrainerArgs(config_dict, is_clone_dict)

    @staticmethod
    def create(args: SflTrainerArgs) -> AbstractSflTrainer:
        match args.trainer_type:
            case "frozen_cached":
                from .methods._sfl_trainer_frozen_cached import SflTrainer_FrozenCached
                return SflTrainer_FrozenCached(args)
            case "raw_image":
                from .methods._sfl_trainer_raw_image import SflTrainer_RawImage
                return SflTrainer_RawImage(args)
            case "split_round":
                from .methods._sfl_trainer_split_round import SflTrainer_SplitRound
                return SflTrainer_SplitRound(args)
            case "split_local":
                from .methods._sfl_trainer_split_local import SflTrainer_SplitLocal
                return SflTrainer_SplitLocal(args)
            case _:
                raise ValueError(f"Undefined SFL trainer type '{args.trainer_type}'.")
