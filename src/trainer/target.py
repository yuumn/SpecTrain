"""Frozen Transformers teacher with feature capture on selected decoder layers."""
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


class Target:
    def __init__(self, model_path, device, layer_ids=None, tp=False, device_map=None):
        self.device = torch.device(device)
        config = AutoConfig.from_pretrained(model_path)
        multimodal = hasattr(config, "text_config")
        cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
        options = {"dtype": torch.bfloat16 if self.device.type == "cuda" else torch.float32}
        if tp:
            options["tp_plan"] = "auto"
            text_config = config.text_config if multimodal else config
            if text_config.num_key_value_heads % torch.distributed.get_world_size():
                # Some Qwen variants have only two KV heads. Gather projected heads before
                # attention when one full KV head cannot be assigned to every rank.
                plan = dict(text_config.base_model_tp_plan)
                for proj in ("q_proj", "k_proj", "v_proj"):
                    plan[f"layers.*.self_attn.{proj}"] = "colwise_gather_output"
                plan["layers.*.self_attn.o_proj"] = "rowwise_split_input"
                text_config.base_model_tp_plan = plan
        elif device_map is not None:
            options["device_map"] = device_map
        else:
            options["device_map"] = {"": self.device}
        self.model = cls.from_pretrained(model_path, config=config, **options).eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        decoder = self.model.base_model
        if multimodal:
            decoder = decoder.language_model
        config = decoder.config
        layers = decoder.layers
        self.hidden_size, self.vocab_size = config.hidden_size, config.vocab_size
        self.layer_ids = list(layer_ids) if layer_ids is not None else sorted(
            {min(len(layers) - 1, int(p * (len(layers) - 1))) for p in (0.05, 0.3, 0.5, 0.7, 0.95)}
        )
        if not self.layer_ids or any(i < 0 or i >= len(layers) for i in self.layer_ids):
            raise ValueError(f"无效目标模型层 {self.layer_ids}，模型共有 {len(layers)} 层")
        self._states = {}

        def capture(key):
            def hook(module, args, output):
                hidden = output[0] if isinstance(output, tuple) else output
                self._states[key] = self._local(hidden)
            return hook

        for index in self.layer_ids:
            layers[index].register_forward_hook(capture(index))
        decoder.norm.register_forward_hook(capture("final"))

    def _local(self, tensor):
        if hasattr(tensor, "full_tensor"):  # Gather an activation if the TP plan shards it.
            tensor = tensor.full_tensor()
        return tensor.to(self.device)

    @torch.no_grad()
    def __call__(self, input_ids, attention_mask=None):
        self._states.clear()
        try:
            output = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            features = torch.cat([self._states[index] for index in self.layer_ids], dim=-1)
            return features, self._local(output.logits), self._states["final"]
        finally:
            self._states.clear()
