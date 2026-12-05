"""Select a draft architecture by frozen target and draft model name."""
import json
from importlib import import_module
from pathlib import Path


# Each preset has its own package. The HF signature also identifies renamed local copies.
# (package, text model type, hidden width, decoder layers)
_TARGETS = {
    "Qwen3-4B": ("qwen3_4b", "qwen3", 2560, 36),
    "Qwen3-8B": ("qwen3_8b", "qwen3", 4096, 36),
    "Qwen3-14B": ("qwen3_14b", "qwen3", 5120, 40),
    "Qwen3.8-27B": ("qwen3_8_27b", "qwen3_5", 5120, 64),
    "Qwen3.6-35B-A3B": ("qwen3_6_35b_a3b", "qwen3_5_moe", 2048, 40),
}
_DRAFTS = {
    "EAGLE3": ("eagle3", "Eagle3Draft"),
    "EAGLE3.1": ("eagle3_1", "Eagle31Draft"),
    "DFlash": ("dflash", "DFlashDraft"),
    "DFlash2": ("dflash2", "DFlash2Draft"),
    "DSpark": ("dspark", "DSparkDraft"),
}
TARGETS = list(_TARGETS)
DRAFTS = list(_DRAFTS)


def _target_package(target):
    if target in _TARGETS:
        return _TARGETS[target][0]
    path = Path(target).expanduser()
    config_path = path / "config.json"
    if not config_path.is_file():
        raise ValueError(f"未知目标模型或模型目录缺少 config.json：{target}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    signature = (config.get("model_type"), text.get("hidden_size"), text.get("num_hidden_layers"))
    for package, model_type, width, layers in _TARGETS.values():
        if signature == (model_type, width, layers):
            return package
    # Custom local targets use the original dimension-driven draft architectures.
    # Their vocabulary and feature sizes come from the target or saved checkpoint.
    return _TARGETS["Qwen3-4B"][0]


def build_draft_model(target, architecture):
    """Construct the registered draft using the training or checkpoint dimensions."""
    kind = architecture["kind"]
    if kind not in _DRAFTS:
        raise ValueError(f"未知草稿架构：{kind}")
    package = _target_package(target)
    module_name, class_name = _DRAFTS[kind]
    module = import_module(f".{package}.{module_name}", __name__)
    return getattr(module, class_name)(architecture)
