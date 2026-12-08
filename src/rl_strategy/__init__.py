"""KITE/LAMP strategy-selection pilot.

Modules:
    config      frozen experimental constants (model, seeds, hyperparameters, gates)
    task        prompt format, affine transform, answer parsing
    data        deterministic dataset construction (agree / conflict / mirrored SFT mixtures / filtered set)
    screening   boundary screening of the RL pool under both warm starts
    metrics     pure-Python summaries (parse/classifiable rates, order-conditional strategy rates)
    adapters    LoRA effective-weight displacement between checkpoints
    evaluation  GPU sampling + teacher-forced log-probabilities with one base model and swapped adapters
    training    SFT warm-start, agree-only SFT control and GRPO entry points
    provenance  hashes, git state, run metadata
"""

import os

# transformers >= 5 swaps layers for Hugging Face Hub "kernels" by default when a model is loaded onto
# (or switched to train mode on) a GPU. That downloads code at run time (fails with HF_HUB_OFFLINE=1) and
# would make training numerics differ from evaluation, which loads on CPU first. Every path here uses
# the stock PyTorch layers. Read by transformers at call time, so setting it on import is enough.
os.environ["USE_HUB_KERNELS"] = "NO"
