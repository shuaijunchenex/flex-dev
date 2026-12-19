from __future__ import annotations

import io

import numpy as np
from PIL import Image


class ImageCodec:
    """
    " Compressed raw-image uplink codec.

    The device resizes the camera image to the operating resolution and encodes it as JPEG or
    WebP at the operating quality; the server decodes it and resizes back. Bytes are what a
    sender pays per image, measured on the actual payload. What the operating point fixes is
    agreed once and not charged: JPEG quantization tables and frame/scan headers, the standard
    JPEG Huffman tables, and the WebP RIFF container. JPEG is encoded with the standard and with
    optimized Huffman tables, which decode to the same pixels, and the cheaper one is charged.
    """

    CODECS = ("jpeg", "webp")
    _SOS, _DHT = 0xDA, 0xC4

    def __init__(self, codec: str, res: int, quality: int):
        if codec not in self.CODECS:
            raise ValueError(f"Unknown image codec: {codec}")
        self.codec = codec
        self.res = int(res)
        self.quality = int(quality)
        return

    @property
    def name(self) -> str:
        return f"{self.codec}-r{self.res}-q{self.quality}"

    def roundtrip(self, pixels: np.ndarray) -> tuple[np.ndarray, int]:
        """
        " Encode one uint8 HWC image; return ``(decoded uint8 HWC at the input size, bytes)``
        """
        image = Image.fromarray(pixels)
        size = image.size
        if self.res != size[0]:
            image = image.resize((self.res, self.res), Image.BICUBIC)
        if self.codec == "jpeg":
            data = self._save(image, format="JPEG", quality=self.quality)
            optimized = self._save(image, format="JPEG", quality=self.quality, optimize=True)
            nbytes = min(self.jpeg_payload(data, standard_tables=True), self.jpeg_payload(optimized, standard_tables=False))
        else:
            data = self._save(image, format="WEBP", quality=self.quality)
            nbytes = self.webp_payload(data)
        with Image.open(io.BytesIO(data)) as decoded:
            decoded = decoded.convert("RGB").resize(size, Image.BICUBIC)
            return np.asarray(decoded, dtype=np.uint8), nbytes

    @staticmethod
    def jpeg_payload(data: bytes, standard_tables: bool) -> int:
        """
        " Entropy-coded scan bytes of a baseline JPEG, plus its Huffman tables unless standard
        """
        i, tables = 2, 0
        while True:
            if data[i] != 0xFF:
                raise ValueError("not a baseline JPEG")
            marker, length = data[i + 1], int.from_bytes(data[i + 2:i + 4], "big")
            if marker == ImageCodec._SOS:
                scan = len(data) - (i + 2 + length) - 2
                return scan + (0 if standard_tables else tables)
            if marker == ImageCodec._DHT:
                tables += 2 + length
            i += 2 + length

    @staticmethod
    def webp_payload(data: bytes) -> int:
        """
        " Bytes of the VP8/VP8L bitstream (and alpha) chunks, without the RIFF container
        """
        i, total = 12, 0
        while i + 8 <= len(data):
            size = int.from_bytes(data[i + 4:i + 8], "little")
            if data[i:i + 4] in (b"VP8 ", b"VP8L", b"ALPH"):
                total += size
            i += 8 + size + (size & 1)
        return total

    @staticmethod
    def _save(image: Image.Image, **kwargs) -> bytes:
        buffer = io.BytesIO()
        image.save(buffer, **kwargs)
        return buffer.getvalue()
