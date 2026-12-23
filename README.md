# Fine-tuning a Small LLM: Zero-shot vs LoRA vs Full Fine-tuning

Compares three ways of using **Qwen2.5-0.5B-Instruct** to classify news articles from AG News into four classes (World, Sports, Business, Sci/Tech), on accuracy and on cost (trainable parameters, GPU memory, saved model size, training time).

> Personal reimplementation of an NLP practical from my AI & Data Science master's at ESIEA.

## Methods

| Method | What is trained | Learning rate |
|---|---|---|
| Zero-shot | Nothing: the model only reads an instruction | – |
| LoRA | Small rank-8 matrices added to the attention query and value projections; the original weights stay frozen | 2e-4 |
| Full fine-tuning | All ~494M weights | 2e-5 |

**Prediction:** the model scores each of the four labels (sum of the log-probabilities of its tokens) and the best one is chosen, so it can never answer outside the four classes.

**Training:** only the answer tokens count in the loss; the prompt tokens are masked.

## Results

Run [`lora_vs_full_finetuning.ipynb`](lora_vs_full_finetuning.ipynb) on a free Kaggle or Colab T4 GPU (about 30–45 minutes). It writes `results.md` and `results.json`.

<!-- RESULTS: paste the table from results.md here after the run -->

## Run the tests (CPU, no download)

```bash
pip install -r requirements.txt
pytest
```

The tests use a tiny randomly initialised model to check that the prompt is masked, that predictions are valid labels, that training can learn a trivial task, and that LoRA trains only its adapters.

## Project structure

```
src/agnews_lora.py               prompts, label masking, scoring, training loop
lora_vs_full_finetuning.ipynb    full experiment on GPU
tests/test_pipeline.py           offline tests
```
