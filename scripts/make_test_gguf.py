#!/usr/bin/env python3
"""Write a tiny llama-architecture GGUF with random weights.

It is only a test fixture: it lets the LLM benchmark path (wllama load,
completion, timings) run offline in CI or a sandbox without Hugging Face.
The text it generates is noise.

    pip install gguf numpy
    python3 scripts/make_test_gguf.py test/fixtures/tiny-random-llama.gguf
"""
import sys

import numpy as np
from gguf import GGUFWriter, TokenType

out = sys.argv[1] if len(sys.argv) > 1 else "tiny-random-llama.gguf"
rng = np.random.default_rng(0)

n_embd, n_ff, n_layer, n_head, ctx = 64, 128, 2, 4, 2048


# SentencePiece-style vocabulary: printable ASCII pieces, plus byte tokens
# <0x00> to <0x7F> so any ASCII input (newlines included) can be tokenized by
# byte fallback. Only ASCII bytes: whatever random token the model writes is
# still valid UTF-8.
SPACE = "\u2581"
pieces = [SPACE] + [chr(c) for c in range(33, 127)] + [SPACE + chr(c) for c in range(ord("a"), ord("z") + 1)]
byte_tokens = [f"<0x{b:02X}>" for b in range(128)]
tokens = ["<unk>", "<s>", "</s>"] + byte_tokens + pieces
types = [TokenType.UNKNOWN, TokenType.CONTROL, TokenType.CONTROL] + [TokenType.BYTE] * len(byte_tokens) + [TokenType.NORMAL] * len(pieces)
scores = [0.0, 0.0, 0.0] + [0.0] * len(byte_tokens) + [-float(i) for i in range(len(pieces))]
n_vocab = len(tokens)

w = GGUFWriter(out, "llama")
w.add_name("tiny-random-llama (test fixture)")
w.add_context_length(ctx)
w.add_embedding_length(n_embd)
w.add_block_count(n_layer)
w.add_feed_forward_length(n_ff)
w.add_head_count(n_head)
w.add_head_count_kv(n_head)
w.add_rope_dimension_count(n_embd // n_head)
w.add_layer_norm_rms_eps(1e-5)
w.add_file_type(0)  # all F32
w.add_tokenizer_model("llama")
w.add_token_list(tokens)
w.add_token_scores(scores)
w.add_token_types(types)
w.add_unk_token_id(0)
w.add_bos_token_id(1)
w.add_eos_token_id(2)
w.add_add_bos_token(True)


def t(*shape):
    return (rng.standard_normal(shape) * 0.05).astype(np.float32)


w.add_tensor("token_embd.weight", t(n_vocab, n_embd))
for i in range(n_layer):
    w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(n_embd, np.float32))
    w.add_tensor(f"blk.{i}.attn_q.weight", t(n_embd, n_embd))
    w.add_tensor(f"blk.{i}.attn_k.weight", t(n_embd, n_embd))
    w.add_tensor(f"blk.{i}.attn_v.weight", t(n_embd, n_embd))
    w.add_tensor(f"blk.{i}.attn_output.weight", t(n_embd, n_embd))
    w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones(n_embd, np.float32))
    w.add_tensor(f"blk.{i}.ffn_gate.weight", t(n_ff, n_embd))
    w.add_tensor(f"blk.{i}.ffn_up.weight", t(n_ff, n_embd))
    w.add_tensor(f"blk.{i}.ffn_down.weight", t(n_embd, n_ff))
w.add_tensor("output_norm.weight", np.ones(n_embd, np.float32))
w.add_tensor("output.weight", t(n_vocab, n_embd))

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", out)
