"""Normalize local JSONL, JSON and Parquet corpora and cache their tokenized rows."""
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from src.config import ROOT

_FORMATS = {".json", ".jsonl", ".parquet"}
_METADATA = {"config.json", "configuration.json", "dataset_info.json", "dataset_infos.json",
             "dataset_dict.json", "state.json", "tokenizer.json", "tokenizer_config.json"}


def data_files(path):
    path = Path(path)
    if path.is_file():
        return [path] if path.suffix.lower() in _FORMATS and path.name not in _METADATA else []
    files = []
    if path.is_dir():
        for directory, subdirs, names in os.walk(path):
            subdirs[:] = [d for d in subdirs if not d.startswith(".")]
            for name in names:
                if not name.startswith(".") and name not in _METADATA and Path(name).suffix.lower() in _FORMATS:
                    files.append(Path(directory) / name)
    return sorted(files)


def _files_for_split(path, evaluation):
    files = data_files(path)
    if not files:
        raise ValueError(f"数据集没有可读取的文件：{path}")
    # Repository snapshots often contain a split per subdirectory or shard prefix.
    splits = (("test",), ("validation", "valid", "dev", "val"), ("train",)) if evaluation else (("train",),)
    for names in splits:
        match = re.compile(r"(?:^|[/_.-])(?:" + "|".join(names) + r")(?:[/_.-]|$)", re.I)
        selected = [f for f in files if match.search(f.relative_to(path).as_posix())] if path.is_dir() else files
        if selected:
            return selected
    return files


def _rows(path):
    if path.suffix.lower() == ".parquet":
        from pyarrow.parquet import ParquetFile
        for batch in ParquetFile(path).iter_batches(batch_size=1024):
            yield from batch.to_pylist()
    elif path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{line_no} 不是合法 JSON：{exc.msg}") from exc
    else:
        with path.open(encoding="utf-8-sig") as handle:
            document = json.load(handle)
        if isinstance(document, dict) and isinstance(document.get("data"), list):
            document = document["data"]
        yield from document if isinstance(document, list) else [document]


def _messages(row, evaluation):
    roles = {"human": "user", "gpt": "assistant", "bot": "assistant"}
    conversation = row.get("messages", row.get("conversations"))
    if conversation is not None:
        if not isinstance(conversation, list):
            raise ValueError("messages/conversations 需要是消息列表")
        messages = []
        for message in conversation:
            if not isinstance(message, dict):
                raise ValueError("每条消息需要包含 role 和 content")
            role = message.get("role", message.get("from"))
            text = message.get("content", message.get("value"))
            if not isinstance(role, str) or not isinstance(text, str):
                raise ValueError("每条消息的角色和文本需要是字符串")
            messages.append(dict(role=roles.get(role, role), content=text))
        # Benchmark the continuation from the last user turn, without its answer.
        if evaluation:
            turns = [i for i, msg in enumerate(messages) if msg["role"] == "user"]
            if not turns:
                raise ValueError("评测对话需要包含 user 消息")
            messages = messages[:turns[-1] + 1]
        return messages
    prompt = row.get("prompt", row.get("instruction", row.get("question")))
    if not isinstance(prompt, str):
        raise ValueError("缺少 text、prompt、messages 或 input_ids")
    if row.get("instruction") and row.get("input"):
        prompt += "\n" + str(row["input"])
    messages = [dict(role="user", content=prompt)]
    response = row.get("response", row.get("output", row.get("completion", row.get("answer"))))
    if not evaluation and isinstance(response, str):
        messages.append(dict(role="assistant", content=response))
    return messages


def _encode(row, tokenizer, max_length, evaluation):
    if isinstance(row, str):
        row = {"text": row}
    if not isinstance(row, dict):
        raise ValueError("每条样本需要是 JSON 对象或文本")
    if "input_ids" in row:
        ids = row["input_ids"]
        if not isinstance(ids, list) or any(type(n) is not int or not 0 <= n < len(tokenizer) for n in ids):
            raise ValueError("input_ids 包含不合法的词表编号")
    elif isinstance(row.get("text"), str):
        ids = tokenizer.encode(row["text"])
    else:
        messages = _messages(row, evaluation)
        if getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=evaluation)
            ids = tokenizer.encode(text, add_special_tokens=False)
        else:
            ids = tokenizer.encode("\n".join(m["content"] for m in messages))
    return ids[-max_length:] if evaluation else ids[:max_length]


def read_samples(path, tokenizer, max_length, *, evaluation=False):
    """Return unpadded token sequences; cache by source files, tokenizer and settings."""
    path = Path(path).resolve()
    files = _files_for_split(path, evaluation)
    model_path = Path(tokenizer.name_or_path)
    sources = files + [p for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                                      "chat_template.jinja", "vocab.json", "merges.txt")
                       if (p := model_path / name).is_file()]
    signature = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sources]
    key = [1, signature, str(model_path), len(tokenizer), str(getattr(tokenizer, "chat_template", "")),
           max_length, evaluation]
    digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    cache = ROOT / ".cache" / "preprocessed" / f"{digest}.jsonl"
    if cache.is_file():
        with cache.open() as handle:
            return [json.loads(line) for line in handle]
    cache.parent.mkdir(parents=True, exist_ok=True)
    # Atomic publication lets all local ranks safely reuse the same token stream.
    samples = []
    with tempfile.NamedTemporaryFile(mode="w", dir=cache.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            for file in files:
                for index, row in enumerate(_rows(file), 1):
                    try:
                        ids = _encode(row, tokenizer, max_length, evaluation)
                    except (TypeError, ValueError, KeyError) as exc:
                        raise ValueError(f"{file} 样本 {index}：{exc}") from exc
                    if len(ids) >= (1 if evaluation else 3):
                        samples.append(ids)
                        handle.write(json.dumps(ids, separators=(",", ":")) + "\n")
            if not samples:
                raise ValueError(f"{path} 缺少足够长的有效样本")
            handle.flush()
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
    return samples
