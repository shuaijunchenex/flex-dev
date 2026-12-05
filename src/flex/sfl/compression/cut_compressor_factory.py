from __future__ import annotations

from .cut_compressor_abc import AbstractCutCompressor
from .cut_compressor_args import CutCompressorArgs


class CutCompressorFactory:
    '''
    ' Cut compressor factory
    '''

    @staticmethod
    def create_args(config_dict: dict, is_clone_dict: bool = False) -> CutCompressorArgs:
        """
        " Static method to create cut compressor args
        """
        return CutCompressorArgs(config_dict, is_clone_dict)

    @staticmethod
    def create_compressor(args: CutCompressorArgs) -> AbstractCutCompressor:
        match args.method:
            case "none":
                from .methods._cut_compressor_none import CutCompressor_None
                return CutCompressor_None(args)
            case "quant":
                from .methods._cut_compressor_quant import CutCompressor_Quant
                return CutCompressor_Quant(args)
            case "rand_topk":
                from .methods._cut_compressor_rand_topk import CutCompressor_RandTopK
                return CutCompressor_RandTopK(args)
            case "channel":
                from .methods._cut_compressor_channel import CutCompressor_Channel
                return CutCompressor_Channel(args)
            case _:
                raise ValueError(f"Undefined cut compressor '{args.method}'.")
