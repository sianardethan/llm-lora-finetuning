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

Qwen2.5-0.5B-Instruct, 4,000 training and 1,000 test examples, 1 epoch, Kaggle T4 GPU (95% confidence intervals):

| Method | Accuracy | Trainable parameters | Peak GPU memory | Saved size | Training time |
|---|---|---|---|---|---|
| Zero-shot | 70.1% ± 2.8% | 0 | – | – | – |
| LoRA (r=8) | **89.5% ± 1.9%** | 0.5 M | 10.2 GB | 2 MB | 6 min |
| Full fine-tuning | 80.7% ± 2.4% | 494 M | 10.5 GB | 1,976 MB | 11 min |

**What this shows:**
- Training helps a lot: LoRA gains about 19 points over the zero-shot model.
- LoRA trains **0.1% of the parameters** and saves a **2 MB** adapter instead of a 2 GB model, while scoring higher than full fine-tuning in this setup.
- Full fine-tuning was not tuned (one learning rate, one epoch), so its lower score should not be read as a general rule.
- Peak memory is similar because LoRA used batches of 8 and full fine-tuning batches of 4: on a model this small, activations dominate memory. Comparing memory fairly would need the same batch size.

Run the notebook again to reproduce: results can vary slightly between runs.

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
