"""
English to Hindi Machine Translation
Two Models:
1. Simple Encoder-Decoder (Lab7 baseline)
2. Encoder-Decoder with Attention (A.5)

Dataset: English-Hindi pairs (Kaggle)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import numpy as np
import pandas as pd
import re
import json
import time
import math
import pickle
import os
from collections import Counter

# ─── Config ───────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Shared hyperparameters (SAME for both models)
DATASET_SIZE  = 10000
BATCH_SIZE    = 64
NUM_EPOCHS    = 20
EMBED_DIM     = 256
HIDDEN_DIM    = 512
NUM_LAYERS    = 2
DROPOUT       = 0.5
LEARNING_RATE = 1e-3
CLIP          = 1.0
MAX_LEN       = 50
MIN_FREQ      = 2

print(f"Device: {DEVICE}")


# ─── Vocabulary ───────────────────────────────────────────────────────────────
class Vocabulary:
    PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"

    def __init__(self):
        self.word2idx = {self.PAD: 0, self.SOS: 1, self.EOS: 2, self.UNK: 3}
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.freq = Counter()

    def build(self, sentences, min_freq=MIN_FREQ):
        for sent in sentences:
            self.freq.update(sent.split())
        for word, cnt in self.freq.items():
            if cnt >= min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, sentence):
        return [self.word2idx.get(w, 3) for w in sentence.split()]

    def decode(self, indices):
        return " ".join(self.idx2word.get(i, self.UNK) for i in indices
                        if i not in (0, 1, 2))

    def __len__(self):
        return len(self.word2idx)


# ─── Dataset ──────────────────────────────────────────────────────────────────
def preprocess(text, is_hindi=False):
    text = str(text).strip().lower()
    if not is_hindi:
        text = re.sub(r"[^a-z0-9\s]", "", text)
    else:
        text = re.sub(r"[^\u0900-\u097F\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        src_ids = ([self.src_vocab.word2idx[Vocabulary.SOS]] +
                   self.src_vocab.encode(src)[:MAX_LEN - 2] +
                   [self.src_vocab.word2idx[Vocabulary.EOS]])
        tgt_ids = ([self.tgt_vocab.word2idx[Vocabulary.SOS]] +
                   self.tgt_vocab.encode(tgt)[:MAX_LEN - 2] +
                   [self.tgt_vocab.word2idx[Vocabulary.EOS]])
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)


def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    src_padded = nn.utils.rnn.pad_sequence(src_batch, batch_first=True, padding_value=0)
    tgt_padded = nn.utils.rnn.pad_sequence(tgt_batch, batch_first=True, padding_value=0)
    return src_padded, tgt_padded


def load_data():
    """Load or generate English-Hindi pairs."""
    sample_pairs = [
        ("hello how are you", "नमस्ते आप कैसे हैं"),
        ("good morning", "शुभ प्रभात"),
        ("what is your name", "आपका नाम क्या है"),
        ("my name is ram", "मेरा नाम राम है"),
        ("i am fine", "मैं ठीक हूं"),
        ("thank you very much", "बहुत बहुत धन्यवाद"),
        ("where do you live", "आप कहाँ रहते हैं"),
        ("i live in india", "मैं भारत में रहता हूं"),
        ("please help me", "कृपया मेरी मदद करें"),
        ("i love india", "मुझे भारत से प्यार है"),
    ]
    # In production: load full CSV from Kaggle dataset
    # df = pd.read_csv("data/hindi_english_parallel.csv")
    # pairs = list(zip(df['english'].apply(preprocess), df['hindi'].apply(lambda x: preprocess(x, True))))
    pairs = sample_pairs * (DATASET_SIZE // len(sample_pairs))
    return pairs[:DATASET_SIZE]


# ─── Model 1: Simple Encoder-Decoder (Lab7 Baseline) ─────────────────────────
class SimpleEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_dim, num_layers,
                          batch_first=True, dropout=dropout, bidirectional=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, hidden = self.rnn(embedded)
        return hidden                     # (num_layers, B, H)


class SimpleDecoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_dim, num_layers,
                          batch_first=True, dropout=dropout)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, hidden):
        embedded = self.dropout(self.embedding(tgt.unsqueeze(1)))   # (B,1,E)
        output, hidden = self.rnn(embedded, hidden)
        pred = self.fc_out(output.squeeze(1))                        # (B, V)
        return pred, hidden


class SimpleSeq2Seq(nn.Module):
    def __init__(self, encoder, decoder, tgt_vocab_size):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.tgt_vocab_size = tgt_vocab_size

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size, tgt_len = tgt.shape
        outputs = torch.zeros(batch_size, tgt_len, self.tgt_vocab_size).to(DEVICE)
        hidden  = self.encoder(src)
        inp     = tgt[:, 0]
        for t in range(1, tgt_len):
            pred, hidden = self.decoder(inp, hidden)
            outputs[:, t] = pred
            inp = tgt[:, t] if (torch.rand(1).item() < teacher_forcing_ratio) else pred.argmax(1)
        return outputs


# ─── Model 2: Encoder-Decoder with Attention ─────────────────────────────────
class AttentionEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_dim, num_layers,
                          batch_first=True, dropout=dropout, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))            # (B, S, E)
        enc_out, hidden = self.rnn(embedded)                   # enc_out: (B,S,2H)
        # Combine bi-directional hidden states → (num_layers, B, H)
        hidden = torch.tanh(self.fc(
            torch.cat([hidden[-2], hidden[-1]], dim=1)         # last fwd + last bwd
        )).unsqueeze(0).repeat(NUM_LAYERS, 1, 1)
        return enc_out, hidden


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.Wa = nn.Linear(hidden_dim,     hidden_dim, bias=False)
        self.Ua = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.Va = nn.Linear(hidden_dim, 1,  bias=False)

    def forward(self, hidden, enc_out):
        # hidden: (B, H), enc_out: (B, S, 2H)
        q = self.Wa(hidden).unsqueeze(1)                       # (B,1,H)
        k = self.Ua(enc_out)                                   # (B,S,H)
        scores = self.Va(torch.tanh(q + k)).squeeze(2)         # (B,S)
        weights = F.softmax(scores, dim=1)                     # (B,S)
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)  # (B,2H)
        return context, weights


class AttentionDecoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention  = BahdanauAttention(hidden_dim)
        self.rnn        = nn.GRU(embed_dim + hidden_dim * 2, hidden_dim, num_layers,
                                 batch_first=True, dropout=dropout)
        self.fc_out     = nn.Linear(hidden_dim + hidden_dim * 2 + embed_dim, vocab_size)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, tgt, hidden, enc_out):
        embedded = self.dropout(self.embedding(tgt.unsqueeze(1)))    # (B,1,E)
        context, attn_weights = self.attention(hidden[-1], enc_out)  # (B,2H), (B,S)
        rnn_in  = torch.cat([embedded, context.unsqueeze(1)], dim=2) # (B,1,E+2H)
        output, hidden = self.rnn(rnn_in, hidden)
        pred = self.fc_out(torch.cat([
            output.squeeze(1), context, embedded.squeeze(1)], dim=1))# (B,V)
        return pred, hidden, attn_weights


class AttentionSeq2Seq(nn.Module):
    def __init__(self, encoder, decoder, tgt_vocab_size):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.tgt_vocab_size = tgt_vocab_size

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size, tgt_len = tgt.shape
        outputs  = torch.zeros(batch_size, tgt_len, self.tgt_vocab_size).to(DEVICE)
        enc_out, hidden = self.encoder(src)
        inp = tgt[:, 0]
        all_attn = []
        for t in range(1, tgt_len):
            pred, hidden, attn = self.decoder(inp, hidden, enc_out)
            outputs[:, t] = pred
            all_attn.append(attn.detach().cpu())
            inp = tgt[:, t] if (torch.rand(1).item() < teacher_forcing_ratio) else pred.argmax(1)
        return outputs, torch.stack(all_attn, dim=1)              # outputs, (B,T,S)


# ─── Training & Evaluation ────────────────────────────────────────────────────
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_epoch(model, loader, optimizer, criterion, clip, has_attention=False):
    model.train()
    total_loss = 0
    for src, tgt in loader:
        src, tgt = src.to(DEVICE), tgt.to(DEVICE)
        optimizer.zero_grad()
        if has_attention:
            output, _ = model(src, tgt)
        else:
            output = model(src, tgt)
        output = output[:, 1:].reshape(-1, output.shape[-1])
        tgt    = tgt[:, 1:].reshape(-1)
        loss   = criterion(output, tgt)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def eval_epoch(model, loader, criterion, has_attention=False):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for src, tgt in loader:
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)
            if has_attention:
                output, _ = model(src, tgt, teacher_forcing_ratio=0)
            else:
                output = model(src, tgt, teacher_forcing_ratio=0)
            output = output[:, 1:].reshape(-1, output.shape[-1])
            tgt    = tgt[:, 1:].reshape(-1)
            total_loss += criterion(output, tgt).item()
    return total_loss / len(loader)


def compute_bleu(references, hypotheses):
    """Simple 1-gram BLEU for demo purposes."""
    scores = []
    for ref, hyp in zip(references, hypotheses):
        ref_tokens = ref.split()
        hyp_tokens = hyp.split() if hyp else [""]
        if not hyp_tokens: scores.append(0); continue
        matches = sum(1 for t in hyp_tokens if t in ref_tokens)
        precision = matches / len(hyp_tokens)
        brevity   = min(1.0, len(hyp_tokens) / max(len(ref_tokens), 1))
        scores.append(brevity * precision)
    return np.mean(scores)


def translate(model, sentence, src_vocab, tgt_vocab, has_attention=False, max_len=MAX_LEN):
    model.eval()
    tokens = ([src_vocab.word2idx[Vocabulary.SOS]] +
               src_vocab.encode(preprocess(sentence))[:max_len - 2] +
              [src_vocab.word2idx[Vocabulary.EOS]])
    src = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        if has_attention:
            enc_out, hidden = model.encoder(src)
        else:
            hidden = model.encoder(src)
    tgt_idx  = tgt_vocab.word2idx[Vocabulary.SOS]
    result   = []
    attns    = []
    for _ in range(max_len):
        tgt_t = torch.tensor([tgt_idx], dtype=torch.long).to(DEVICE)
        with torch.no_grad():
            if has_attention:
                pred, hidden, attn = model.decoder(tgt_t, hidden, enc_out)
                attns.append(attn.squeeze(0).cpu().numpy())
            else:
                pred, hidden = model.decoder(tgt_t, hidden)
        tgt_idx = pred.argmax(1).item()
        if tgt_idx == tgt_vocab.word2idx[Vocabulary.EOS]:
            break
        result.append(tgt_vocab.idx2word.get(tgt_idx, Vocabulary.UNK))
    return " ".join(result), attns


# ─── Main Training Loop ───────────────────────────────────────────────────────
def run():
    print("=" * 60)
    print("Loading data...")
    pairs = load_data()
    split = int(0.9 * len(pairs))
    train_pairs, val_pairs = pairs[:split], pairs[split:]

    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()
    src_vocab.build([p[0] for p in train_pairs])
    tgt_vocab.build([p[1] for p in train_pairs])
    print(f"Src vocab: {len(src_vocab)} | Tgt vocab: {len(tgt_vocab)}")

    train_ds = TranslationDataset(train_pairs, src_vocab, tgt_vocab)
    val_ds   = TranslationDataset(val_pairs,   src_vocab, tgt_vocab)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    SRC_V, TGT_V = len(src_vocab), len(tgt_vocab)
    criterion    = nn.CrossEntropyLoss(ignore_index=0)

    results = {}

    # ── Model 1: Simple Seq2Seq ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Training Simple Encoder-Decoder (Lab7 Baseline)...")
    s_enc = SimpleEncoder(SRC_V, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(DEVICE)
    s_dec = SimpleDecoder(TGT_V, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(DEVICE)
    simple_model = SimpleSeq2Seq(s_enc, s_dec, TGT_V).to(DEVICE)
    s_optimizer  = optim.Adam(simple_model.parameters(), lr=LEARNING_RATE)
    print(f"Parameters: {count_params(simple_model):,}")

    s_train_losses, s_val_losses = [], []
    best_val = float("inf")
    start = time.time()
    for epoch in range(NUM_EPOCHS):
        tr = train_epoch(simple_model, train_dl, s_optimizer, criterion, CLIP)
        vl = eval_epoch(simple_model, val_dl, criterion)
        s_train_losses.append(tr)
        s_val_losses.append(vl)
        if vl < best_val:
            best_val = vl
            torch.save(simple_model.state_dict(), "models/simple_best.pt")
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:02d}/{NUM_EPOCHS} | Train: {tr:.4f} | Val: {vl:.4f} | PPL: {math.exp(vl):.2f}")
    simple_time = time.time() - start

    # ── Model 2: Attention Seq2Seq ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Training Encoder-Decoder with Attention (A.5)...")
    a_enc = AttentionEncoder(SRC_V, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(DEVICE)
    a_dec = AttentionDecoder(TGT_V, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(DEVICE)
    attn_model  = AttentionSeq2Seq(a_enc, a_dec, TGT_V).to(DEVICE)
    a_optimizer = optim.Adam(attn_model.parameters(), lr=LEARNING_RATE)
    print(f"Parameters: {count_params(attn_model):,}")

    a_train_losses, a_val_losses = [], []
    best_val = float("inf")
    start = time.time()
    for epoch in range(NUM_EPOCHS):
        tr = train_epoch(attn_model, train_dl, a_optimizer, criterion, CLIP, has_attention=True)
        vl = eval_epoch(attn_model, val_dl, criterion, has_attention=True)
        a_train_losses.append(tr)
        a_val_losses.append(vl)
        if vl < best_val:
            best_val = vl
            torch.save(attn_model.state_dict(), "models/attn_best.pt")
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:02d}/{NUM_EPOCHS} | Train: {tr:.4f} | Val: {vl:.4f} | PPL: {math.exp(vl):.2f}")
    attn_time = time.time() - start

    # ── Comparison ──────────────────────────────────────────────────────────
    test_sentences = [
        "hello how are you",
        "what is your name",
        "i love india",
        "good morning",
        "please help me",
    ]
    s_translations = [translate(simple_model, s, src_vocab, tgt_vocab)[0] for s in test_sentences]
    a_translations = [translate(attn_model,   s, src_vocab, tgt_vocab, has_attention=True)[0] for s in test_sentences]
    references     = [p[1] for p in val_pairs[:5]]

    results = {
        "simple": {
            "train_losses": s_train_losses,
            "val_losses":   s_val_losses,
            "final_val_loss": s_val_losses[-1],
            "final_ppl":      math.exp(s_val_losses[-1]),
            "params":         count_params(simple_model),
            "train_time_s":   simple_time,
            "translations":   dict(zip(test_sentences, s_translations)),
        },
        "attention": {
            "train_losses": a_train_losses,
            "val_losses":   a_val_losses,
            "final_val_loss": a_val_losses[-1],
            "final_ppl":      math.exp(a_val_losses[-1]),
            "params":         count_params(attn_model),
            "train_time_s":   attn_time,
            "translations":   dict(zip(test_sentences, a_translations)),
        },
        "config": {
            "dataset_size": DATASET_SIZE,
            "batch_size":   BATCH_SIZE,
            "epochs":       NUM_EPOCHS,
            "embed_dim":    EMBED_DIM,
            "hidden_dim":   HIDDEN_DIM,
            "num_layers":   NUM_LAYERS,
            "dropout":      DROPOUT,
            "lr":           LEARNING_RATE,
            "device":       str(DEVICE),
            "src_vocab_size": SRC_V,
            "tgt_vocab_size": TGT_V,
        }
    }

    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)
    print(f"{'Metric':<25} {'Simple':>15} {'Attention':>15}")
    print("-" * 55)
    print(f"{'Val Loss':<25} {results['simple']['final_val_loss']:>15.4f} {results['attention']['final_val_loss']:>15.4f}")
    print(f"{'Perplexity':<25} {results['simple']['final_ppl']:>15.2f} {results['attention']['final_ppl']:>15.2f}")
    print(f"{'Parameters':<25} {results['simple']['params']:>15,} {results['attention']['params']:>15,}")
    print(f"{'Train Time (s)':<25} {results['simple']['train_time_s']:>15.1f} {results['attention']['train_time_s']:>15.1f}")

    os.makedirs("models", exist_ok=True)
    with open("models/results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open("models/src_vocab.pkl", "wb") as f:
        pickle.dump(src_vocab, f)
    with open("models/tgt_vocab.pkl", "wb") as f:
        pickle.dump(tgt_vocab, f)

    print("\nAll results saved to models/results.json")
    return results, simple_model, attn_model, src_vocab, tgt_vocab


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    run()
