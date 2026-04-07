#!/usr/bin/env python3
"""
Audio understanding (speech transcription) sample for Gemma-4 on AWS Neuron.

Processes audio through Conformer encoder (Neuron) and text decoder (Neuron).

Usage:
    python audio_understanding.py --audio /path/to/audio.wav
    python audio_understanding.py  # uses default journal1.wav
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.expanduser("~/work/gemma-4"))

# Re-export the full pipeline from verify_audio
from verify_audio import main

if __name__ == "__main__":
    main()
