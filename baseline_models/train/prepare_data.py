"""Build the resized uint8 cache from the raw Kaggle PNG dataset.
Usage: python train/prepare_data.py RAW_ROOT
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from baseline_models.data import build_cache
build_cache(sys.argv[1])
