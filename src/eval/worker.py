import json
import sys

import torch

from src.data import read_samples, resolve_model
from src.eval.benchmark import evaluate_prompt, summarize
from src.modeling import build_draft_model
from src.trainer.target import Target


def emit(kind, **fields):
    print(json.dumps(dict(type=kind, **fields), ensure_ascii=False), flush=True)


def run(cfg):
    torch.manual_seed(cfg["seed"])
    state = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=True, mmap=True)
    training = state["config"]
    name = training["target"]
    path = resolve_model(name, lambda event: emit("progress", **event))
    device = torch.device("cuda:0" if cfg["gpus"] else "cpu")
    target = Target(str(path), device, layer_ids=state["architecture"]["layer_ids"],
                    device_map="auto" if len(cfg["gpus"]) > 1 else None)
    draft = build_draft_model(name, state["architecture"])
    draft.load_state_dict(state["model"])
    draft.to(device).eval()
    del state
    length = training["draft_length"]
    eos = target.tokenizer.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    results = []
    for index, (dataset, path) in enumerate(zip(cfg["datasets"], cfg["dataset_paths"])):
        prompts = read_samples(path, target.tokenizer, cfg["max_length"], evaluation=True)
        counts = dict(rounds=0, offered=[0] * length, accepted=[0] * length)
        for i, prompt in enumerate(prompts, 1):
            evaluate_prompt(target, draft, prompt, cfg, device, eos_ids, counts)
            emit("progress", message=f"{dataset} · {i}/{len(prompts)}",
                 step=index + i / len(prompts), total=len(cfg["datasets"]))
        results.append(summarize(dataset, counts))
    emit("result", target=name, draft=training["draft"], datasets=results)


if __name__ == "__main__":
    with open(sys.argv[1]) as stream:
        run(json.load(stream))
