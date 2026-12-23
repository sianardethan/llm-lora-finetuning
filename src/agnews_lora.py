"""Fine-tuning a small LLM for news classification: zero-shot vs LoRA vs full fine-tuning.

The model reads a news headline and description and must answer one of four labels.
Prediction is done by scoring each label (sum of its token log-probabilities) and taking the best,
so the model can never answer something outside the four classes.
"""
import math
import time

import torch

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
SYSTEM = "Classify the news article into one of: World, Sports, Business, Sci/Tech. Answer with the label only."


def build_prompt(tokenizer, text):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_example(tokenizer, text, label, max_len=256):
    """Prompt + answer, with the prompt tokens masked (-100) so the loss only covers the answer."""
    prompt_ids = tokenizer(build_prompt(tokenizer, text), add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(LABELS[label] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    prompt_ids = prompt_ids[: max_len - len(answer_ids)]
    return {"input_ids": prompt_ids + answer_ids,
            "labels": [-100] * len(prompt_ids) + answer_ids}


def collate(batch, pad_id):
    width = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), width), pad_id)
    labels = torch.full((len(batch), width), -100)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        mask[i, :n] = 1
    return ids, mask, labels


@torch.no_grad()
def predict(model, tokenizer, text, device):
    """Return the index of the label with the highest total log-probability."""
    prompt_ids = tokenizer(build_prompt(tokenizer, text), add_special_tokens=False)["input_ids"]
    scores = []
    for label in LABELS:
        ans = tokenizer(label, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([prompt_ids + ans], device=device)
        logprobs = torch.log_softmax(model(ids).logits[0, :-1].float(), dim=-1)
        targets = ids[0, 1:]
        start = len(prompt_ids) - 1
        scores.append(logprobs[start:, :].gather(1, targets[start:, None]).sum().item())
    return int(max(range(len(LABELS)), key=lambda k: scores[k]))


def accuracy(model, tokenizer, texts, labels, device):
    model.eval()
    correct = sum(predict(model, tokenizer, t, device) == y for t, y in zip(texts, labels))
    acc = correct / len(labels)
    half_width = 1.96 * math.sqrt(acc * (1 - acc) / len(labels))   # 95% confidence interval
    return acc, half_width


def train(model, tokenizer, examples, device, lr, epochs=1, batch_size=8, log_every=50):
    """Plain PyTorch training loop with AdamW. Returns training time and peak GPU memory (GB)."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    start, step = time.time(), 0
    for _ in range(epochs):
        for i in range(0, len(examples), batch_size):
            ids, mask, labels = collate(examples[i:i + batch_size], tokenizer.pad_token_id)
            loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            step += 1
            if step % log_every == 0:
                print(f"step {step}: loss {loss.item():.3f}")
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else float("nan")
    return time.time() - start, peak


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
