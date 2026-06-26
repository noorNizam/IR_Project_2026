"""Dataloader module for the IR system.

Provides dataset reading and qrels parsing for the argsme_touche2022
collection.
"""

from .argsme_reader import ArgsMeDataset
from .qrels_parser import QrelsParser

__all__ = [
    "ArgsMeDataset",
    "QrelsParser",
]
