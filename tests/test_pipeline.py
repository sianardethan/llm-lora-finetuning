"""Checks the data pipeline and training loop on a tiny randomly initialised model (no download, CPU only)."""
import sys
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import agnews_lora as A


def tiny_tokenizer():
    words = ["[PAD]", "<eos>", "World", "Sports", "Business", "Sci", "/", "Tech", "system", "user",
             "assistant", ":", "Classify", "news", "the", "game", "market", "phone", "[UNK]"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace()])
    t = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", eos_token="<eos>", unk_token="[UNK]")
    t.chat_template = "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} {% endfor %}assistant :"
    return t


def tiny_model(vocab):
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64,
                                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4))


def test_prompt_is_masked():
    tok = tiny_tokenizer()
    ex = A.encode_example(tok, "the game", 1)
    answer = [i for i, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
    assert tok.decode(answer).split()[0] == "Sports"


def test_predict_returns_a_valid_label():
    tok = tiny_tokenizer()
    model = tiny_model(len(tok))
    assert A.predict(model, tok, "the market", "cpu") in range(4)


def test_training_learns_a_trivial_task():
    tok = tiny_tokenizer()
    model = tiny_model(len(tok))
    texts, labels = ["the game", "the market", "the phone", "news"] * 8, [1, 2, 3, 0] * 8
    examples = [A.encode_example(tok, t, y) for t, y in zip(texts, labels)]
    for _ in range(15):
        A.train(model, tok, examples, "cpu", lr=3e-3, batch_size=8, log_every=10**9)
    acc, _ = A.accuracy(model, tok, texts[:4], labels[:4], "cpu")
    assert acc == 1.0


def test_lora_trains_only_adapters():
    from peft import LoraConfig, get_peft_model
    tok = tiny_tokenizer()
    model = get_peft_model(tiny_model(len(tok)), LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                                            lora_dropout=0.05, task_type="CAUSAL_LM"))
    total = sum(p.numel() for p in model.parameters())
    assert 0 < A.count_trainable(model) < 0.2 * total
    ex = [A.encode_example(tok, "the game", 1)] * 4
    A.train(model, tok, ex, "cpu", lr=1e-3, batch_size=4, log_every=10**9)
