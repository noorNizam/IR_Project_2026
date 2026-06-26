"""Compression codecs for posting-list gap encoding.

Provides three integer-compression schemes commonly used in
information retrieval:

- **Variable Byte** (VB): each integer is split into 7-bit chunks;
  the highest-order bit of the last byte is set to 1.
- **Gamma code**: unary-encoded length prefix followed by a binary
  offset.
- **Delta code**: gamma-encoded length prefix followed by a binary
  offset.

All codecs operate on **positive** gap values (≥ 1).  Utility
functions :func:`gaps_from_postings` and
:func:`postings_from_gaps` convert between posting lists and gap
sequences.

For bit-level codecs (Gamma, Delta), the encoded byte stream is
prefixed with a Variable-Byte encoded count of values so that the
decoder knows exactly how many integers to read (avoiding ambiguity
with trailing padding bits).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


# ---------------------------------------------------------------------------
# Gap conversion utilities
# ---------------------------------------------------------------------------


def gaps_from_postings(postings: List[int]) -> List[int]:
    """Convert a sorted posting list to a gap sequence.

    The first doc ID is kept as-is; subsequent entries store the
    difference from the previous ID.

    Parameters
    ----------
    postings : list of int
        Sorted list of internal document IDs (≥ 0).

    Returns
    -------
    list of int
        Gap-encoded values (all ≥ 1).
    """
    if not postings:
        return []
    gaps: List[int] = [postings[0] + 1]  # +1 so the smallest gap is ≥ 1
    for i in range(1, len(postings)):
        gaps.append(postings[i] - postings[i - 1])
    return gaps


def postings_from_gaps(gaps: List[int]) -> List[int]:
    """Convert a gap sequence back to a sorted posting list.

    Parameters
    ----------
    gaps : list of int
        Gap-encoded sequence (all ≥ 1).

    Returns
    -------
    list of int
        Reconstructed sorted posting list.
    """
    if not gaps:
        return []
    postings: List[int] = [gaps[0] - 1]
    for i in range(1, len(gaps)):
        postings.append(postings[-1] + gaps[i])
    return postings


# ---------------------------------------------------------------------------
# Protocol / abstract base
# ---------------------------------------------------------------------------


class CompressionCodec(ABC):
    """Abstract base for a compression codec.

    Subclasses must implement :meth:`encode` and :meth:`decode`.
    """

    @abstractmethod
    def encode(self, gaps: List[int]) -> bytes:
        """Encode a list of gaps into bytes.

        Parameters
        ----------
        gaps : list of int
            Positive integer gaps (≥ 1).

        Returns
        -------
        bytes
            Compressed byte representation.
        """

    @abstractmethod
    def decode(self, data: bytes) -> List[int]:
        """Decode bytes back into a list of gaps.

        Parameters
        ----------
        data : bytes
            Compressed byte representation.

        Returns
        -------
        list of int
            Decoded gap values (≥ 1).
        """


# ---------------------------------------------------------------------------
# Variable Byte
# ---------------------------------------------------------------------------


def _vb_encode_single(value: int, out: bytearray) -> None:
    """Encode a single positive integer into *out* using Variable Byte.

    Bytes are emitted most-significant-7-bit-group first.  The MSB of
    the last (least significant) byte is set to 1.
    """
    # Collect 7-bit chunks, LSB first
    chunks: List[int] = []
    while True:
        chunks.append(value & 0x7F)
        if value <= 0x7F:
            break
        value >>= 7
    # Emit in reverse order (MSB-first); last byte gets MSB=1
    for i, chunk in enumerate(reversed(chunks)):
        if i == len(chunks) - 1:
            out.append(chunk | 0x80)
        else:
            out.append(chunk)


def _vb_decode_single(data: bytes, pos: int) -> tuple:
    """Decode a single Variable Byte integer from *data* starting at *pos*.

    Returns ``(value, new_pos)``.
    """
    value = 0
    i = pos
    n = len(data)
    while i < n:
        byte = data[i]
        i += 1
        value = (value << 7) | (byte & 0x7F)
        if byte & 0x80:
            break
    return value, i


class VariableByteCodec(CompressionCodec):
    """Variable Byte (VB) compression codec.

    Each integer is encoded in one or more bytes.  The lower 7 bits
    of each byte carry the data; the most significant bit (MSB) is
    set to 1 on the **last** byte of the encoding and 0 on preceding
    bytes.  Bytes are emitted in most-significant-group-first order.
    """

    def encode(self, gaps: List[int]) -> bytes:
        if not gaps:
            return b""
        out = bytearray()
        for g in gaps:
            _vb_encode_single(g, out)
        return bytes(out)

    def decode(self, data: bytes) -> List[int]:
        if not data:
            return []
        gaps: List[int] = []
        i = 0
        n = len(data)
        while i < n:
            value, i = _vb_decode_single(data, i)
            gaps.append(value)
        return gaps


# ---------------------------------------------------------------------------
# Bit-level I/O helpers
# ---------------------------------------------------------------------------


def _bits_to_bytes(bits: List[int]) -> bytes:
    """Pack a list of 0/1 bits into bytes (MSB first, zero-padded)."""
    out = bytearray()
    byte = 0
    bit_count = 0
    for b in bits:
        byte = (byte << 1) | b
        bit_count += 1
        if bit_count == 8:
            out.append(byte)
            byte = 0
            bit_count = 0
    if bit_count > 0:
        byte <<= (8 - bit_count)
        out.append(byte)
    return bytes(out)


def _bytes_to_bits(data: bytes) -> List[int]:
    """Unpack bytes into a list of 0/1 bits (MSB first)."""
    bits: List[int] = []
    for byte in data:
        for j in range(7, -1, -1):
            bits.append((byte >> j) & 1)
    return bits


# ---------------------------------------------------------------------------
# Gamma code
# ---------------------------------------------------------------------------


class GammaCodec(CompressionCodec):
    """Gamma compression codec.

    For a positive integer *x*:

    1. Compute *N* = floor(log₂(x)) + 1  (number of bits needed).
    2. Unary-encode *N*: *N* - 1 ones followed by a zero.
    3. Binary-encode (*x* - 2^(N-1)) in *N* - 1 bits.

    Concatenate unary(N) + binary(offset).

    The byte stream is prefixed with a Variable-Byte encoded count of
    values so that decoding is unambiguous.
    """

    def encode(self, gaps: List[int]) -> bytes:
        if not gaps:
            return b""
        bits: List[int] = []
        for g in gaps:
            if g < 1:
                raise ValueError(f"Gamma code requires positive gaps, got {g}")
            n = g.bit_length()  # floor(log2(g)) + 1
            # Unary: n-1 ones + 0
            bits.extend([1] * (n - 1))
            bits.append(0)
            # Offset = g - 2^(n-1) in n-1 bits
            if n > 1:
                offset = g - (1 << (n - 1))
                for j in range(n - 2, -1, -1):
                    bits.append((offset >> j) & 1)

        # Prefix with VB-encoded count
        count_bytes = _encode_count_prefix(len(gaps))
        return count_bytes + _bits_to_bytes(bits)

    def decode(self, data: bytes) -> List[int]:
        if not data:
            return []

        # Read count prefix
        count, byte_pos = _decode_count_prefix(data)

        bits = _bytes_to_bits(data[byte_pos:])
        return self._decode_bits(bits, count)

    @staticmethod
    def _decode_bits(bits: List[int], expected_count: int) -> List[int]:
        """Decode exactly *expected_count* values from a bit list."""
        gaps: List[int] = []
        i = 0
        nbits = len(bits)

        while len(gaps) < expected_count and i < nbits:
            # Read unary: count consecutive ones until a zero
            n = 0
            while i < nbits and bits[i] == 1:
                n += 1
                i += 1
            n += 1  # account for the zero we are about to consume
            if i >= nbits:
                break
            i += 1  # skip the zero

            if n == 1:
                gaps.append(1)
            else:
                # Read n-1 bits for offset
                offset = 0
                for _ in range(n - 1):
                    if i >= nbits:
                        break
                    offset = (offset << 1) | bits[i]
                    i += 1
                value = (1 << (n - 1)) + offset
                gaps.append(value)

        return gaps


# ---------------------------------------------------------------------------
# Delta code
# ---------------------------------------------------------------------------


class DeltaCodec(CompressionCodec):
    """Delta compression codec (Elias Delta).

    For a positive integer *x*:

    1. Compute *N* = floor(log₂(x)) + 1.
    2. Gamma-encode *N* (unary of L + binary of N's offset, where
       *L* = floor(log₂(N)) + 1).
    3. Binary-encode (*x* - 2^(N-1)) in *N* - 1 bits.

    Concatenate gamma(N) + binary(offset).

    The byte stream is prefixed with a Variable-Byte encoded count of
    values so that decoding is unambiguous.
    """

    def encode(self, gaps: List[int]) -> bytes:
        if not gaps:
            return b""
        bits: List[int] = []
        for g in gaps:
            if g < 1:
                raise ValueError(f"Delta code requires positive gaps, got {g}")
            n = g.bit_length()
            # Gamma-encode n: unary(L) + binary(n - 2^(L-1))
            ln = n.bit_length()
            bits.extend([1] * (ln - 1))
            bits.append(0)
            if ln > 1:
                n_offset = n - (1 << (ln - 1))
                for j in range(ln - 2, -1, -1):
                    bits.append((n_offset >> j) & 1)
            # Then offset = g - 2^(n-1) in n-1 bits binary
            if n > 1:
                offset = g - (1 << (n - 1))
                for j in range(n - 2, -1, -1):
                    bits.append((offset >> j) & 1)

        # Prefix with VB-encoded count
        count_bytes = _encode_count_prefix(len(gaps))
        return count_bytes + _bits_to_bytes(bits)

    def decode(self, data: bytes) -> List[int]:
        if not data:
            return []

        # Read count prefix
        count, byte_pos = _decode_count_prefix(data)

        bits = _bytes_to_bits(data[byte_pos:])
        return self._decode_bits(bits, count)

    @staticmethod
    def _decode_bits(bits: List[int], expected_count: int) -> List[int]:
        """Decode exactly *expected_count* values from a bit list."""
        gaps: List[int] = []
        i = 0
        nbits = len(bits)

        while len(gaps) < expected_count and i < nbits:
            # --- Step 1: read gamma-encoded N ---
            # Unary: count consecutive ones until zero
            ln = 0
            while i < nbits and bits[i] == 1:
                ln += 1
                i += 1
            ln += 1
            if i >= nbits:
                break
            i += 1  # skip the zero

            if ln == 1:
                n = 1
            else:
                n_offset = 0
                for _ in range(ln - 1):
                    if i >= nbits:
                        break
                    n_offset = (n_offset << 1) | bits[i]
                    i += 1
                n = (1 << (ln - 1)) + n_offset

            # --- Step 2: read binary offset for g ---
            if n == 1:
                gaps.append(1)
            else:
                offset = 0
                for _ in range(n - 1):
                    if i >= nbits:
                        break
                    offset = (offset << 1) | bits[i]
                    i += 1
                value = (1 << (n - 1)) + offset
                gaps.append(value)

        return gaps


# ---------------------------------------------------------------------------
# Count prefix helpers (Variable Byte encoded)
# ---------------------------------------------------------------------------


def _encode_count_prefix(count: int) -> bytes:
    """Encode *count* as a Variable Byte prefix."""
    if count == 0:
        return b"\x00"  # special case: zero
    out = bytearray()
    _vb_encode_single(count, out)
    return bytes(out)


def _decode_count_prefix(data: bytes) -> tuple:
    """Decode a VB-encoded count from the start of *data*.

    Returns ``(count, byte_pos)`` where *byte_pos* is the offset
    after the count bytes.
    """
    count, pos = _vb_decode_single(data, 0)
    return count, pos
