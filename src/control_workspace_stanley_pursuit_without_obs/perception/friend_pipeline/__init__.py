"""Isolated wrapper package for the friend's vision/perception pipeline."""

from .adapter import FriendPipelineAdapter, PerceptionOutput

__all__ = [
    "FriendPipelineAdapter",
    "PerceptionOutput",
]
