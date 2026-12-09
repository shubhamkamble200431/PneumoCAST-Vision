"""Train + evaluate one (model, seed). Usage: python train/run_one.py MODEL SEED [--device cuda]"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import yaml
from baseline_models import engine

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("seed", type=int)
a = ap.parse_args()
exp = yaml.safe_load(open(os.path.join(HERE, "experiment.yaml")))
engine.run(a.model, a.seed, exp)
