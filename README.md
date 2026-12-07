# From-ScratchLLM
LLM components built from scratch, one numbered folder per stage. Each file explains the method and runs a self-checking demo.

- `01-tokenization/` — char, whitespace, BPE, WordPiece, SentencePiece, Unigram, byte-level BPE, tiktoken-style, and more
- `02-embeddings/` — token embeddings, positional encoding
- `03-attention/` — scaled dot-product, causal mask, multi-head, RoPE, ALiBi, GQA, sliding window
- `04-transformer-block/` — LayerNorm, RMSNorm, MLP/SwiGLU, MoE, full pre-norm block
- `05-gpt/` — mini-GPT model, sampling strategies, KV cache generation
- `06-training/` — hand-written backprop (gradient-checked), AdamW, LR schedule, clipping, checkpointing, training loop
- `07-architectures/` — general (cross) attention, BERT masked LM, encoder-decoder seq2seq
- `08-post-training/` — LoRA, SFT, DPO, simplified RLHF (reward model + PPO)

Setup: `pip install -r requirements.txt` (numpy; tokenization is stdlib-only). Run any file directly: `python3 03-attention/01_scaled_dot_product.py`.

Roadmap: efficiency, eval. See [PLAN.md](PLAN.md).

Practical twin: [Hands-OnLLM](https://github.com/debanjanm/Hands-OnLLM) does each stage with the libraries used in practice (transformers, PEFT, TRL, llama.cpp, vLLM), and each of its files names the file here that it mirrors:

| Stage here | Hands-OnLLM |
| --- | --- |
| `01-tokenization/` | `01-tokenizers/` |
| `02-embeddings/`, `03-attention/`, `04-transformer-block/`, `05-gpt/` | `02-hf-basics/`, `08-serving/01` |
| `06-training/` | `03-pretraining/` |
| `07-architectures/` | `04-fine-tuning/04` (encoder classification) |
| `08-post-training/` | `04-fine-tuning/`, `05-instruction-tuning/`, `06-preference-tuning/` |
| planned `09-efficiency/` | `07-quantization/` |
| planned `10-eval/` | `09-eval/` |
