"""Serialisation of inverted indices to and from disk.

The binary format (magic ``IRI2``) is::

    [4B magic "IRI2"][1B codec_id][4B doc_count][4B avgdl (float32)]
    [4B vocab_size]
    [for each term:
        2B name_len + name_bytes + 8B gaps_offset + 4B df
        + 4B gaps_comp_size + 4B tfs_comp_size]
    [gaps_data: concatenation of compressed gap lists]
    [tfs_data: concatenation of compressed TF lists]
    [doc_lengths: 4B num_docs + num_docs * 4B float32]

Codec IDs:

- ``0`` → no compression (stored as raw bytes of 4-byte ints)
- ``1`` → Variable Byte
- ``2`` → Gamma
- ``3`` → Delta

The :class:`DocIdMapping` is saved alongside at ``<path>.docmap``.
"""

from __future__ import annotations

import json
import logging
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from .compression import (
    CompressionCodec,
    DeltaCodec,
    GammaCodec,
    VariableByteCodec,
    gaps_from_postings,
    postings_from_gaps,
)
from .inverted_index import InvertedIndex
from .postings import DocIdMapping

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Magic bytes and codec IDs
# ---------------------------------------------------------------------------

_MAGIC = b"IRI2"
_MAGIC_OLD = b"IRIX"
_CODEC_IDS: Dict[Optional[type], int] = {
    type(None): 0,
    VariableByteCodec: 1,
    GammaCodec: 2,
    DeltaCodec: 3,
}
_ID_TO_CODEC: Dict[int, type] = {v: k for k, v in _CODEC_IDS.items()}


def _codec_id(codec: Optional[CompressionCodec]) -> int:
    return _CODEC_IDS.get(type(codec), 0)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def save_index(
    index: InvertedIndex,
    path: Union[str, Path],
    codec: Optional[CompressionCodec] = None,
    pipeline_name: Optional[str] = None,
) -> None:
    """Save an :class:`InvertedIndex` to disk.

    Parameters
    ----------
    index : InvertedIndex
        The fitted index to save.
    path : str or Path
        Destination file path.
    codec : CompressionCodec or None, optional
        Compression codec to use.  ``None`` means no compression
        (raw 4-byte ints).
    pipeline_name : str or None, optional
        Identifier of the preprocessing pipeline used to build the
        index (e.g. ``"nltk_pipeline"``).  Written to a sidecar
        ``<path>.meta.json`` file so that query-time code can verify
        it uses the *same* preprocessing and warn on a mismatch.  The
        binary index format is unchanged, so this is fully
        backward-compatible.
    """
    path = Path(path)
    cid = _codec_id(codec)

    with open(path, "wb") as fh:
        # ---- Header ----
        fh.write(_MAGIC)
        fh.write(struct.pack("<B", cid))
        fh.write(struct.pack("<I", index.doc_count))
        fh.write(struct.pack("<f", index.avgdl))
        vocab_size = len(index.vocabulary)
        fh.write(struct.pack("<I", vocab_size))

        # ---- Build term directory + posting data in memory ----
        # Format: interleaved per term — [gaps_1][tfs_1][gaps_2][tfs_2]...
        term_entries: List[Tuple[str, int, int, int, int]] = []
        posting_data = bytearray()

        for term in index.vocabulary:
            plist = index.get_postings(term)
            gaps = gaps_from_postings(plist)

            # Collect TFs in same doc order as plist
            tfs = [index.term_frequency(term, doc_id) for doc_id in plist]

            term_bytes = term.encode("utf-8")
            if len(term_bytes) > 0xFFFF:
                raise ValueError(f"Term too long for serialisation: {term!r}")

            df = len(plist)

            if codec is not None:
                comp_gaps = codec.encode(gaps)
                comp_tfs = codec.encode(tfs)
            else:
                comp_gaps = struct.pack(f"<{len(gaps)}I", *gaps) if gaps else b""
                comp_tfs = struct.pack(f"<{len(tfs)}I", *tfs) if tfs else b""

            term_entries.append(
                (term, term_bytes, df, len(comp_gaps), len(comp_tfs))
            )
            posting_data.extend(comp_gaps)
            posting_data.extend(comp_tfs)

        # ---- Compute offsets ----
        # Header = 4 + 1 + 4 + 4 + 4 = 17
        header_size = 17
        directory_size = sum(
            2 + len(tb) + 8 + 4 + 4 + 4 for _, tb, _, _, _ in term_entries
        )
        posting_start = header_size + directory_size

        # ---- Write term directory ----
        running_offset = posting_start
        for term_str, term_bytes, df, gsz, tsz in term_entries:
            fh.write(struct.pack("<H", len(term_bytes)))
            fh.write(term_bytes)
            fh.write(struct.pack("<Q", running_offset))
            fh.write(struct.pack("<I", df))
            fh.write(struct.pack("<I", gsz))
            fh.write(struct.pack("<I", tsz))
            running_offset += gsz + tsz

        # ---- Write posting data (interleaved gaps + TFs) ----
        fh.write(posting_data)

        # ---- Write doc lengths ----
        doc_lens = index.doc_lengths
        fh.write(struct.pack("<I", len(doc_lens)))
        for dl in doc_lens:
            fh.write(struct.pack("<f", dl))

    # ---- Save DocIdMapping alongside ----
    index.doc_id_mapping.save(str(path) + ".docmap")

    # ---- Save preprocessing metadata sidecar (backward-compatible) ----
    meta = {
        "pipeline_name": pipeline_name,
        "doc_count": index.doc_count,
        "vocab_size": vocab_size,
        "codec_id": cid,
    }
    with open(str(path) + ".meta.json", "w", encoding="utf-8") as mfh:
        json.dump(meta, mfh, indent=2)

    logger.info(
        "Index saved to %s (%d terms, codec=%d, total=%d bytes, "
        "posting_data=%d bytes)",
        path,
        vocab_size,
        cid,
        path.stat().st_size,
        len(posting_data),
    )


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def load_index(path: Union[str, Path]) -> InvertedIndex:
    """Load an :class:`InvertedIndex` from disk.

    Parameters
    ----------
    path : str or Path
        Path to the saved index file.

    Returns
    -------
    InvertedIndex
        The loaded index, ready for querying.
    """
    path = Path(path)

    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic not in (_MAGIC, _MAGIC_OLD):
            raise ValueError(
                f"Invalid magic bytes: {magic!r}, expected {_MAGIC!r} or {_MAGIC_OLD!r}"
            )

        old_format = magic == _MAGIC_OLD

        codec_id: int = struct.unpack("<B", fh.read(1))[0]
        doc_count: int = struct.unpack("<I", fh.read(4))[0]
        avgdl: float = struct.unpack("<f", fh.read(4))[0]
        vocab_size: int = struct.unpack("<I", fh.read(4))[0]

        # ---- Read term directory ----
        if old_format:
            term_entries: List[Tuple] = []
            for _ in range(vocab_size):
                name_len: int = struct.unpack("<H", fh.read(2))[0]
                name_bytes = fh.read(name_len)
                term_name = name_bytes.decode("utf-8")
                offset: int = struct.unpack("<Q", fh.read(8))[0]
                df: int = struct.unpack("<I", fh.read(4))[0]
                comp_size: int = struct.unpack("<I", fh.read(4))[0]
                term_entries.append((term_name, df, comp_size, offset))
            # No TFs or doc lengths in old format
            has_tfs = False
            has_doc_lengths = False
        else:
            term_entries = []
            for _ in range(vocab_size):
                name_len = struct.unpack("<H", fh.read(2))[0]
                name_bytes = fh.read(name_len)
                term_name = name_bytes.decode("utf-8")
                gaps_offset = struct.unpack("<Q", fh.read(8))[0]
                df = struct.unpack("<I", fh.read(4))[0]
                gsz = struct.unpack("<I", fh.read(4))[0]
                tsz = struct.unpack("<I", fh.read(4))[0]
                term_entries.append((term_name, df, gsz, tsz, gaps_offset))
            has_tfs = True
            has_doc_lengths = True

        # ---- Read data sections ----
        posting_data_start = fh.tell()
        fh.seek(0, 2)
        file_size = fh.tell()
        fh.seek(posting_data_start)

        remaining = file_size - posting_data_start
        all_data = fh.read(remaining)

    # Resolve codec
    codec: Optional[CompressionCodec] = None
    if codec_id == 1:
        codec = VariableByteCodec()
    elif codec_id == 2:
        codec = GammaCodec()
    elif codec_id == 3:
        codec = DeltaCodec()
    elif codec_id != 0:
        raise ValueError(f"Unknown codec ID: {codec_id}")

    # Build the index in memory
    index = InvertedIndex(pipeline=None)

    postings: Dict[str, List[int]] = {}
    term_doc_freq: Dict[str, int] = {}
    term_frequencies: Dict[str, Dict[int, int]] = {}
    doc_lengths: List[float] = []

    if old_format:
        # Old format (IRIX): just gaps, no TFs or doc lengths
        for term_name, df, comp_size, offset in term_entries:
            rel_start = offset - posting_data_start
            chunk = all_data[rel_start: rel_start + comp_size]
            if codec is not None:
                gaps = codec.decode(chunk)
            else:
                if len(chunk) == 0:
                    gaps = []
                else:
                    num_ints = len(chunk) // 4
                    gaps = list(struct.unpack(f"<{num_ints}I", chunk))

            plist = postings_from_gaps(gaps)
            postings[term_name] = plist
            term_doc_freq[term_name] = df
            term_frequencies[term_name] = {doc_id: 1 for doc_id in plist}

        # No doc lengths — set all to avgdl
        doc_lengths = [avgdl] * doc_count if doc_count > 0 else []
    else:
        # New format (IRI2): interleaved gaps+TFs per term + doc lengths at end
        for term_name, df, gsz, tsz, gaps_offset in term_entries:
            term_rel = gaps_offset - posting_data_start
            gaps_chunk = all_data[term_rel: term_rel + gsz]
            tfs_chunk = all_data[term_rel + gsz: term_rel + gsz + tsz]

            if codec is not None:
                gaps = codec.decode(gaps_chunk)
                tfs = codec.decode(tfs_chunk)
            else:
                gaps = (
                    []
                    if len(gaps_chunk) == 0
                    else list(struct.unpack(f"<{len(gaps_chunk)//4}I", gaps_chunk))
                )
                tfs = (
                    []
                    if len(tfs_chunk) == 0
                    else list(struct.unpack(f"<{len(tfs_chunk)//4}I", tfs_chunk))
                )

            plist = postings_from_gaps(gaps)
            postings[term_name] = plist
            term_doc_freq[term_name] = df
            term_frequencies[term_name] = dict(zip(plist, tfs))

        # Read doc lengths from end
        dl_data = all_data[-4 - doc_count * 4:]
        if len(dl_data) >= 4:
            num_docs = struct.unpack("<I", dl_data[:4])[0]
            doc_lengths = [
                struct.unpack("<f", dl_data[4 + i * 4: 8 + i * 4])[0]
                for i in range(num_docs)
            ]

    # Set internal state
    index._postings = postings
    index._term_doc_freq = term_doc_freq
    index._term_frequencies = term_frequencies
    index._doc_count = doc_count
    index._doc_lengths = doc_lengths
    index._avgdl = avgdl
    index._fitted = True

    # Load DocIdMapping
    docmap_path = str(path) + ".docmap"
    try:
        mapping = DocIdMapping.load(docmap_path)
        index._doc_id_mapping = mapping
    except FileNotFoundError:
        logger.warning("DocIdMapping file not found: %s", docmap_path)

    # Load preprocessing metadata sidecar, if present (legacy indexes have none)
    index._pipeline_name = None  # type: ignore[attr-defined]
    meta_path = str(path) + ".meta.json"
    try:
        with open(meta_path, "r", encoding="utf-8") as mfh:
            meta = json.load(mfh)
        index._pipeline_name = meta.get("pipeline_name")  # type: ignore[attr-defined]
        logger.info(
            "Index preprocessing pipeline: %s",
            index._pipeline_name or "<unspecified>",
        )
    except FileNotFoundError:
        logger.info(
            "No preprocessing metadata sidecar (%s) — legacy index; "
            "query-time pipeline consistency cannot be verified.",
            meta_path,
        )

    logger.info(
        "Index loaded from %s (%d docs, %d terms, %s format)",
        path,
        doc_count,
        vocab_size,
        "old (IRIX)" if old_format else "new (IRI2)",
    )
    return index
