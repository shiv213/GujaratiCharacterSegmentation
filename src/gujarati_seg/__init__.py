"""Word-gap segmentation for handwritten Gujarati pages.

The public entry point is :func:`segment_words`. It returns word boxes.
It does not classify characters.
"""

from gujarati_seg.segment import Box, SegmentConfig, segment_words

__all__ = ["Box", "SegmentConfig", "segment_words"]
