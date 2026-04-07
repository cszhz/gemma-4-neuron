#!/usr/bin/env python3
"""
Video understanding sample for Gemma-4 on AWS Neuron.

Extracts frames, encodes each through vision encoder, runs text decoder.

Usage:
    python video_understanding.py --video /path/to/video.mp4
    python video_understanding.py  # uses default ForBiggerBlazes.mp4
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.expanduser("~/work/gemma-4"))

# Re-export the full pipeline from verify_video
from verify_video import main

if __name__ == "__main__":
    main()
