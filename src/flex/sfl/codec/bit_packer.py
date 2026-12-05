from __future__ import annotations

import zlib

import numpy as np


class BitPacker:
    """
    " Bit packing of low-bit codes and the raw-deflate size of a payload.

    Raw deflate has no zlib header or checksum: those are fixed per operating point and
    are not charged to a sample.
    """

    ZLIB_LEVEL = 6

    @staticmethod
    def pack(codes, bits: int) -> bytes:
        """
        " Pack uint8 codes below ``2**bits`` into bytes, ``8 // bits`` codes per byte
        """
        codes = np.asarray(codes, dtype=np.uint8).ravel()
        per = 8 // bits
        if per == 1:
            return codes.tobytes()
        padded = np.zeros(-(-len(codes) // per) * per, dtype=np.uint8)
        padded[: len(codes)] = codes
        grouped = padded.reshape(-1, per)
        out = np.zeros(len(grouped), dtype=np.uint8)
        for j in range(per):
            out |= grouped[:, j] << (bits * j)
        return out.tobytes()

    @staticmethod
    def unpack(data: bytes, bits: int, count: int) -> np.ndarray:
        raw = np.frombuffer(data, dtype=np.uint8)
        per = 8 // bits
        if per == 1:
            return raw[:count].copy()
        mask = (1 << bits) - 1
        return np.stack([(raw >> (bits * j)) & mask for j in range(per)], 1).ravel()[:count]

    @staticmethod
    def deflate_bytes(data: bytes) -> int:
        """
        " Raw deflate size; never more than sending ``data`` as is
        """
        compressor = zlib.compressobj(BitPacker.ZLIB_LEVEL, zlib.DEFLATED, -15)
        return min(len(data), len(compressor.compress(data) + compressor.flush()))
