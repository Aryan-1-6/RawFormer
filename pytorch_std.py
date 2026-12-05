# gpt_ptb_train.py
# GPT-style Transformer training on Penn Treebank dataset
#
# DATASET FORMAT:
#
# data/
#   train.txt
#   valid.txt
#   test.txt
#
# Each file contains raw text.
#
# INSTALL
# pip install torch tqdm tiktoken
#
# RUN
# python gpt_ptb_train.py

import math
import torch
import torch.nn as nn
from tqdm import tqdm
import time
import tiktoken
from time import perf_counter
from torch.profiler import profile, ProfilerActivity

# CONFIG
TRAIN_PATH = "data\\ptbdataset\\ptb.train.txt"
VALID_PATH = "data\\ptbdataset\\ptb.valid.txt"
TEST_PATH = "data\\ptbdataset\\ptb.test.txt"

SEQ_LEN = 128
BATCH_SIZE = 64

EMBED_DIM = 512
NUM_HEADS = 4
NUM_LAYERS = 4
FF_DIM = 2048
DROPOUT = 0.1

LR = 3e-4
EPOCHS = 10

DEBUG = False

# Using Byte-Pair Encoder for tokenization: tiktoken
# Which tiktoken encoding to use. "gpt2" is the classic GPT-2/GPT-3 BPE
# vocab (~50257 tokens). You could also use "cl100k_base" (GPT-3.5/4)
# if you want larger and modern vocab.
TIKTOKEN_ENCODING = "gpt2"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

START = 0

# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(42)


# LOAD DATA
with open(TRAIN_PATH, "r", encoding="utf-8") as f:
    train_text = f.read()

with open(VALID_PATH, "r", encoding="utf-8") as f:
    valid_text = f.read()

with open(TEST_PATH, "r", encoding="utf-8") as f:
    test_text = f.read()

print("Train chars:", len(train_text))
print("Valid chars:", len(valid_text))
print("Test chars:", len(test_text))


# TOKENIZER
# Subword tokenizer via tiktoken (same family of BPE tokenizers used
# by real GPT models), instead of a character-level tokenizer.

tokenizer = tiktoken.get_encoding(TIKTOKEN_ENCODING)

VOCAB_SIZE = tokenizer.n_vocab

print("Vocabulary Size:", VOCAB_SIZE)

def encode(text):
    return tokenizer.encode(text, allowed_special="all")

def decode(tokens):
    return tokenizer.decode(tokens)


train_ids = torch.tensor(encode(train_text), dtype=torch.long)[:64000]
valid_ids = torch.tensor(encode(train_text), dtype=torch.long)[64000:82000]
test_ids = torch.tensor(encode(test_text), dtype=torch.long)[82000:100000]

print("Train tokens:", len(train_ids))
print("Valid tokens:", len(valid_ids))
print("Test tokens:", len(test_ids))


# BATCH SAMPLING
def get_batch(data, batch_size, seq_len):

    ix = torch.randint(
        len(data) - seq_len - 1,
        (batch_size,)
    )

    x = torch.stack([
        data[i : i + seq_len]
        for i in ix
    ])

    y = torch.stack([
        data[i + 1 : i + seq_len + 1]
        for i in ix
    ])

    return x.to(DEVICE), y.to(DEVICE)


# POSITIONAL ENCODING
class PositionalEncoding(nn.Module):

    def __init__(self, embed_dim, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, embed_dim)

        position = torch.arange(
            0,
            max_len
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, embed_dim, 2)
            * (-math.log(10000.0) / embed_dim)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):

        return x + self.pe[:, :x.size(1)]

# MHA/MHSA: Multi-Head Self-Attention (custom implementation, does not use flashattention variants or flex attention)
class MultiHeadAttention(nn.Module):

    def __init__(self, embed_dim, num_heads, dropout):
        super().__init__()

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Combined projection for Q, K, V (more efficient than 3 separate Linears)
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)

        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.scale = self.head_dim ** -0.5

    def forward(self, x, mask=None):
        # x: (B, T, C)
        B, T, C = x.shape

        qkv = self.qkv_proj(x)  # (B, T, 3C)
        q, k, v = qkv.chunk(3, dim=-1)  # each (B, T, C)

        # split into heads: (B, T, C) -> (B, num_heads, T, head_dim)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # scaled dot-product attention scores: (B, num_heads, T, T)
        attn_scores = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            # mask is (T, T) additive (-inf above diagonal); broadcasts over B and heads
            attn_scores = attn_scores + mask

        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        out = attn_probs @ v  # (B, num_heads, T, head_dim)

        # merge heads back: (B, num_heads, T, head_dim) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        out = self.out_proj(out)
        out = self.resid_dropout(out)

        return out


# TRANSFORMER BLOCK
class TransformerBlock(nn.Module):

    def __init__(
        self,
        embed_dim,
        num_heads,
        ff_dim,
        dropout,
        num_block
    ):
        super().__init__()

        self.num_block = num_block

        self.ln1 = nn.LayerNorm(embed_dim)

        self.attn = MultiHeadAttention(
            embed_dim,
            num_heads,
            dropout=dropout
        )

        self.ln2 = nn.LayerNorm(embed_dim)

        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask):
        if DEBUG : start = perf_counter() 

        h = self.ln1(x)

        attn_out = self.attn(h, mask=mask)

        if DEBUG : print(f"PYTORCH: ATTN Forward time - {perf_counter() - start}")

        x = x + attn_out

        h = self.ln2(x)
 
        if DEBUG : start2 = perf_counter() 

        x = x + self.ff(h)

        if DEBUG : print(f"PYTORCH: FFN Forward time - {perf_counter() - start2}")

        if DEBUG : print(f"PYTORCH: Block {self.num_block} Forward time - {perf_counter() - start}")

        return x


# GPT MODEL
class GPTModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim,
        num_heads,
        num_layers,
        ff_dim,
        max_seq_len,
        dropout
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embed_dim
        )

        self.pos_encoding = PositionalEncoding(
            embed_dim,
            max_seq_len
        )

        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim,
                num_heads,
                ff_dim,
                dropout,
                num_block
            )
            for num_block in range(num_layers)
        ])

        self.ln_final = nn.LayerNorm(embed_dim)

        self.head = nn.Linear(
            embed_dim,
            vocab_size
        )

    def causal_mask(self, seq_len, device):

        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device),
            diagonal=1
        )

        mask = mask.masked_fill(
            mask == 1,
            float("-inf")
        )

        return mask

    def forward(self, x):
        if DEBUG : start = perf_counter()

        B, T = x.shape

        x = self.token_embedding(x)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        mask = self.causal_mask(T, x.device)

        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_final(x)
        logits = self.head(x)

        if DEBUG : print(f"PYTORCH: Total forward time : {perf_counter() - start}")

        return logits


# MODEL
model = GPTModel(
    vocab_size=VOCAB_SIZE,
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS,
    ff_dim=FF_DIM,
    max_seq_len=SEQ_LEN,
    dropout=DROPOUT
).to(DEVICE)

# print(model)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR
)

criterion = nn.CrossEntropyLoss()


# EVALUATION
@torch.no_grad()
def evaluate(data, steps=100):

    model.eval()

    losses = []

    for _ in range(steps):

        x, y = get_batch(
            data,
            BATCH_SIZE,
            SEQ_LEN
        )

        logits = model(x)

        loss = criterion(
            logits.reshape(-1, VOCAB_SIZE),
            y.reshape(-1)
        )

        losses.append(loss.item())

    model.train()

    return sum(losses) / len(losses)

# TRAINING LOOP
STEPS_PER_EPOCH = 1000
torch.cuda.reset_peak_memory_stats()
for epoch in range(EPOCHS):

    start = time.time()
    pbar = tqdm(range(STEPS_PER_EPOCH))

    total_loss = 0

    scaler = torch.cuda.amp.GradScaler()

    for step in pbar:
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True
            ) as prof:
            if DEBUG : new = perf_counter()

            # torch.cuda.synchronize()
            # new = perf_counter()
            x, y = get_batch(
                train_ids,
                BATCH_SIZE,
                SEQ_LEN
            )

            optimizer.zero_grad()

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = criterion(
                    logits.reshape(-1, VOCAB_SIZE),
                    y.reshape(-1)
                )

            if DEBUG : START = perf_counter()
            
            loss.backward()
            if DEBUG : print(f"PYTORCH : Full backward time - {perf_counter() - START}" )
            # torch.nn.utils.clip_grad_norm_(
            #     model.parameters(),
            #     1.0
            # )

            optimizer.step()
            total_loss += loss.item()

            if DEBUG : print(f"PYTORCH : Single Batch latency : {perf_counter() - new}" )

            pbar.set_description(
                f"Epoch {epoch+1} Loss {loss.item():.4f}"
            )

            # torch.cuda.synchronize()
            # print(f"batch time {perf_counter() - new}")
        # print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))


    train_loss = total_loss / STEPS_PER_EPOCH

    valid_loss = evaluate(valid_ids)

    end = time.time()


    print("\n===================================")
    print(f"Epoch {epoch+1}")
    if DEBUG: print(f"Time: {end - start:.4f}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Valid Loss: {valid_loss:.4f}")
    print(
        f"Valid Perplexity: {math.exp(valid_loss):.2f}"
    )
    print("===================================\n")


# TEST EVALUATION
test_loss = evaluate(test_ids)

print("Final Test Loss:", test_loss)
print(
    "Final Test Perplexity:",
    math.exp(test_loss)
)

# SAVE MODEL
torch.save({
    "model_state_dict": model.state_dict(),
    "tiktoken_encoding": TIKTOKEN_ENCODING
}, "gpt_ptb.pth")

print("Model saved!")

# TEXT GENERATION
@torch.no_grad()
def generate(
    model,
    prompt,
    max_new_tokens=200,
    temperature=1.0
):

    model.eval()

    tokens = encode(prompt)

    x = torch.tensor(
        tokens,
        dtype=torch.long
    ).unsqueeze(0).to(DEVICE)

    for _ in range(max_new_tokens):

        x_cond = x[:, -SEQ_LEN:]

        logits = model(x_cond)

        logits = logits[:, -1, :] / temperature

        probs = torch.softmax(
            logits,
            dim=-1
        )

        next_token = torch.multinomial(
            probs,
            num_samples=1
        )

        x = torch.cat(
            [x, next_token],
            dim=1
        )

    return decode(x[0].tolist())


# SAMPLE GENERATION
prompt = "the stock market "

generated = generate(
    model,
    prompt,
    max_new_tokens=300,
    temperature=0.8
)

print("\nGenerated Text:\n")
print(generated)