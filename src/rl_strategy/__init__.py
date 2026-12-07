"""KITE/LAMP strategy-selection pilot.

Modules:
    config      frozen experimental constants (model, seeds, hyperparameters, gates)
    task        prompt format, modular transform, answer parsing
    data        deterministic dataset construction (agree / conflict / mirrored SFT mixtures)
    metrics     pure-Python summaries (parse/classifiable rates, order-conditional strategy rates)
    adapters    LoRA effective-weight displacement between checkpoints
    evaluation  GPU sampling + teacher-forced log-probabilities with one base model and swapped adapters
    training    SFT warm-start, agree-only SFT control and GRPO entry points
    provenance  hashes, git state, run metadata
"""
