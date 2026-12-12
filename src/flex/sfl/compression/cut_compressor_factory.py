from __future__ import annotations

from hashlib import blake2b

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

    @classmethod
    def create_for_node(cls, config: dict, node_id: str) -> AbstractCutCompressor | None:
        """Bind a private, reproducible stream without mutating shared YAML sections."""
        if "cut_compression" not in config:
            return None
        section = config["cut_compression"]
        seed = int(section["seed"] if "seed" in section else config["general"]["seed"])
        key = f"{seed}:{node_id}".encode("utf-8")
        stream_seed = int.from_bytes(blake2b(key, digest_size=8).digest(), "big")
        args = cls.create_args(dict(section, seed=stream_seed))
        return cls.create_compressor(args)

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
            case "rand_topk_eq7":
                from .methods._cut_compressor_rand_topk_eq7 import CutCompressor_RandTopKEq7
                return CutCompressor_RandTopKEq7(args)
            case "channel":
                from .methods._cut_compressor_channel import CutCompressor_Channel
                return CutCompressor_Channel(args)
            case _:
                raise ValueError(f"Undefined cut compressor '{args.method}'.")
