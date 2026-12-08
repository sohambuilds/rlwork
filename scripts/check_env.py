"""Environment check. Run from the repo root on the server before anything else.

    uv run python scripts/check_env.py               # versions, CUDA, GPUs, config construction, tokenizer
    uv run python scripts/check_env.py --load-model  # also load Qwen on cuda:0 and run one forward pass
"""

import argparse
import sys

EXPECTED = {
    "torch": "2.14.1",
    "transformers": "5.26.0",
    "trl": "1.19.0",
    "peft": "0.22.0",
    "accelerate": "1.16.0",
    "datasets": "5.2.0",
    "safetensors": "0.8.0",
    "numpy": "2.5.5",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-model", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="skip GPU checks (local dev box)")
    args = parser.parse_args()
    ok = True

    from rl_strategy import config
    from rl_strategy.provenance import package_versions

    print("python", sys.version.split()[0])
    versions = package_versions()
    for name, want in EXPECTED.items():
        got = versions.get(name)
        match = got is not None and got.split("+")[0] == want
        ok &= match
        print(f"  {name:<13} {got!s:<16} {'ok' if match else 'EXPECTED ' + want}")

    import torch

    print("torch CUDA build:", torch.version.cuda)
    if not args.cpu:
        n = torch.cuda.device_count()
        print("CUDA available:", torch.cuda.is_available(), " GPU count:", n)
        for i in range(n):
            p = torch.cuda.get_device_properties(i)
            print(f"  {i} {p.name} {p.total_memory / 2**30:.1f} GiB")
        if n != config.NUM_GPUS:
            print(f"EXPECTED {config.NUM_GPUS} GPUs")
            ok = False

    from rl_strategy.training import grpo_config, sft_control_config, sft_warm_config

    cpu = args.cpu
    g = grpo_config("runs/_check", cpu=cpu)
    sft_warm_config("runs/_check", cpu=cpu)
    sft_control_config("runs/_check", cpu=cpu)
    print(f"configs build: GRPO generation_batch_size (this process alone) = {g.generation_batch_size}, "
          f"steps_per_generation = {g.steps_per_generation}; with {config.NUM_GPUS} processes: "
          f"{config.COMPLETIONS_PER_STEP} completions = {config.PROMPTS_PER_STEP} prompt groups / step")

    from rl_strategy.data import build_calibration
    from rl_strategy.evaluation import completion_token_ids, load_tokenizer, prompt_token_ids
    from rl_strategy.task import answer_string

    tok = load_tokenizer()
    row = build_calibration("L3")[0]
    ids = prompt_token_ids(tok, [row["prompt"]])[0]
    print("rendered prompt tail:", repr(tok.decode(ids[-12:])))
    print("answer tokens:", [tok.decode([t]) for t in completion_token_ids(tok, answer_string(row["target"]))])

    if args.load_model:
        from rl_strategy.evaluation import ModelHost, effective_sampling, sample_completions, truncation_in

        host = ModelHost(device="cpu" if cpu else "cuda:0", dtype=torch.float32 if cpu else torch.bfloat16)
        texts = sample_completions(host.model, tok, [row["prompt"]], 4, device=host.device,
                                   batch_prompts=1, seed=0)[0]
        print("4 samples:", texts, " target:", row["target"])
        # generate() fills every value we leave unset from the model's own generation_config; make sure
        # nothing truncates the distribution (GRPO rollouts go through the same merge).
        eff = effective_sampling(host.model, tok)
        trunc = truncation_in(eff)
        temp_ok = eff["temperature"] == config.TEMPERATURE
        print("effective sampling:", eff)
        if trunc or not temp_ok:
            print(f"SAMPLING NOT AS CONFIGURED: truncation {trunc}, temperature {eff['temperature']}")
            ok = False
        else:
            print(f"sampling: full support at T={config.TEMPERATURE} (no top-k / top-p / min-p truncation)")

        # Hub kernels must stay off on every path. TRL's SFTTrainer loads straight onto the GPU
        # (device_map), which is where transformers would kernelize; train() can kernelize again.
        import os

        from transformers import AutoModelForCausalLM

        from rl_strategy.training import sft_warm_config

        init = dict(sft_warm_config("runs/_check", cpu=cpu).model_init_kwargs)
        sft_model = AutoModelForCausalLM.from_pretrained(config.MODEL_ID, device_map=host.device, **init)
        sft_model.train()
        kernels_off = not host.model.use_kernels and not sft_model.use_kernels
        print(f"hub kernels: USE_HUB_KERNELS={os.environ.get('USE_HUB_KERNELS')}, "
              f"eval load use_kernels={host.model.use_kernels}, SFT-style GPU load use_kernels={sft_model.use_kernels}")
        if not kernels_off:
            print("HUB KERNELS ACTIVE: training would run different layers than evaluation")
            ok = False
        del sft_model

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
