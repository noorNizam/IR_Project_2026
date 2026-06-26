"""Posting data types and document-ID mapping.

Provides type aliases for posting lists and a :class:`DocIdMapping`
class that translates between external string document identifiers
and internal sequential integer IDs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Union

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

Posting = int
"""A single internal document ID (sequential integer)."""

PostingList = List[Posting]
"""A sorted list of internal document IDs for a term."""


# ---------------------------------------------------------------------------
# DocIdMapping
# ---------------------------------------------------------------------------

class DocIdMapping:
    """Mapping between external string doc IDs and internal sequential IDs.

    Parameters
    ----------
    string_ids : list of str, optional
        External document ID strings.  If provided, a sequential
        internal ID is assigned to each unique string in the order
        they appear.

    Attributes
    ----------
    _to_internal : dict of str → int
        External → internal mapping.
    _to_external : dict of int → str
        Internal → external mapping.
    """

    def __init__(self, string_ids: Union[Sequence[str], None] = None) -> None:
        self._to_internal: Dict[str, int] = {}
        self._to_external: Dict[int, str] = {}

        if string_ids is not None:
            for sid in string_ids:
                self._add(sid)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _add(self, sid: str) -> int:
        """Register a new external ID and return its internal ID."""
        iid = len(self._to_internal)
        self._to_internal[sid] = iid
        self._to_external[iid] = sid
        return iid

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def to_internal(self, string_id: str) -> int:
        """Return the internal ID for a given external string ID.

        Parameters
        ----------
        string_id : str
            The external document identifier.

        Returns
        -------
        int
            The sequential internal ID.

        Raises
        ------
        KeyError
            If the string ID is unknown.
        """
        try:
            return self._to_internal[string_id]
        except KeyError:
            raise KeyError(
                f"Unknown document ID: {string_id!r}"
            ) from None

    def to_external(self, internal_id: int) -> str:
        """Return the external string ID for a given internal ID.

        Parameters
        ----------
        internal_id : int
            The sequential internal document identifier.

        Returns
        -------
        str
            The external document ID string.

        Raises
        ------
        KeyError
            If the internal ID is unknown.
        """
        try:
            return self._to_external[internal_id]
        except KeyError:
            raise KeyError(
                f"Unknown internal document ID: {internal_id}"
            ) from None

    def get_or_create(self, string_id: str) -> int:
        """Return the internal ID for *string_id*, creating it if needed.

        Parameters
        ----------
        string_id : str
            The external document identifier.

        Returns
        -------
        int
            The (possibly new) sequential internal ID.
        """
        if string_id in self._to_internal:
            return self._to_internal[string_id]
        return self._add(string_id)

    def __len__(self) -> int:
        """Return the number of mapped documents."""
        return len(self._to_internal)

    def __contains__(self, string_id: object) -> bool:
        """Check whether *string_id* is known."""
        return string_id in self._to_internal

    def __repr__(self) -> str:
        return f"<DocIdMapping {len(self)} entries>"

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> None:
        """Save the mapping to disk as JSON lines.

        Each line is ``{"external": "...", "internal": N}``.

        Parameters
        ----------
        path : str or Path
            Destination file path.
        """
        path = Path(path)
        with open(path, "w", encoding="utf-8") as fh:
            for sid in sorted(self._to_internal, key=self._to_internal.get):
                iid = self._to_internal[sid]
                fh.write(
                    json.dumps({"external": sid, "internal": iid}, ensure_ascii=False)
                )
                fh.write("\n")
        logger.info("Saved DocIdMapping (%d entries) to %s", len(self), path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> DocIdMapping:
        """Load a mapping from a JSON-lines file saved by :meth:`save`.

        Parameters
        ----------
        path : str or Path
            Source file path.

        Returns
        -------
        DocIdMapping
            The loaded mapping.
        """
        path = Path(path)
        mapping = cls()
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                external: str = record["external"]
                internal: int = record["internal"]
                mapping._to_internal[external] = internal
                mapping._to_external[internal] = external
        logger.info("Loaded DocIdMapping (%d entries) from %s", len(mapping), path)
        return mapping

    # ------------------------------------------------------------------
    # Iterator support
    # ------------------------------------------------------------------

    def iter_external(self) -> Iterator[str]:
        """Yield external IDs in order of their internal ID."""
        for iid in sorted(self._to_external):
            yield self._to_external[iid]

    def iter_internal(self) -> Iterator[int]:
        """Yield internal IDs in order."""
        return iter(sorted(self._to_external))
