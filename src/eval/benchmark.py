"""Block verification for greedy and temperature/top-p speculative sampling."""
import torch


def probabilities(logits, temperature, top_p):
    logits = logits.float()
    if temperature == 0:
        return torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1.)
    probs = (logits / temperature).softmax(-1)
    if top_p < 1:
        ranked, indices = probs.sort(descending=True)
        ranked.masked_fill_(ranked.cumsum(-1) - ranked >= top_p, 0)
        probs = torch.zeros_like(probs).scatter_(-1, indices, ranked / ranked.sum(-1, keepdim=True))
    return probs


@torch.inference_mode()
def evaluate_prompt(target, draft, prompt, cfg, device, eos_ids, counts):
    ids = torch.tensor([prompt], device=device)
    limit = cfg["max_new_tokens"]
    k = len(counts["offered"])
    start = ids.size(1)
    temp, top_p = cfg["temperature"], cfg["top_p"]

    def sample(logits):
        if temp == 0:
            return logits.argmax(-1)
        return torch.multinomial(probabilities(logits, temp, top_p), 1).squeeze(-1)

    # The target supplies the first anchor. Every following round verifies a
    # draft block in one target pass and appends a correction or bonus token.
    features, logits, _ = target(ids)
    anchor = sample(logits[:, -1])
    ids = torch.cat((ids, anchor[:, None]), dim=1)
    while ids.size(1) - start < limit and anchor.item() not in eos_ids:
        length = min(k, limit - (ids.size(1) - start))
        tokens, draft_logits = draft.propose(features, anchor, length, sample)
        verified = torch.cat((ids, tokens), dim=1)
        full_features, target_logits, _ = target(verified)
        check = target_logits[:, ids.size(1) - 1:]
        accepted = 0
        counts["rounds"] += 1
        for pos in range(length):
            counts["offered"][pos] += 1
        for pos in range(length):
            token = tokens[0, pos].item()
            if temp == 0:
                correction = check[:, pos].argmax(-1)
                matches = token == correction.item()
            else:
                p = probabilities(check[:, pos], temp, top_p)
                q = probabilities(draft_logits[:, pos], temp, top_p)
                matches = torch.rand((), device=device).item() < min(1., (p[0, token] / q[0, token]).item())
                if not matches:
                    correction = torch.multinomial((p - q).clamp_min(0), 1).flatten()
            if not matches:
                break
            accepted += 1
            counts["accepted"][pos] += 1
            if token in eos_ids:
                return
        ids = verified[:, :ids.size(1) + accepted]
        if ids.size(1) - start >= limit:
            return
        anchor = sample(check[:, length]) if accepted == length else correction
        features = full_features[:, :ids.size(1)]
        ids = torch.cat((ids, anchor[:, None]), dim=1)


def summarize(name, counts):
    offered, accepted = counts["offered"], counts["accepted"]
    return dict(dataset=name, rounds=counts["rounds"], proposed=sum(offered), accepted=sum(accepted),
                average_accept_length=sum(accepted) / max(1, counts["rounds"]),
                accept_rate=sum(accepted) / max(1, sum(offered)),
                position_accept_rates=[a / b if b else None for a, b in zip(accepted, offered)],
                offered_by_position=offered, accepted_by_position=accepted)
