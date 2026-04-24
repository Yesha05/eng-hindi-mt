"""
Flask Backend for English→Hindi Translation System
Serves both Simple and Attention-based models via REST API
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import pickle
import json
import os
import sys
import math

# Add notebooks to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'notebooks'))

from translation_models import (
    SimpleEncoder, SimpleDecoder, SimpleSeq2Seq,
    AttentionEncoder, AttentionDecoder, AttentionSeq2Seq,
    Vocabulary, translate, preprocess,
    EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT, DEVICE
)

app = Flask(__name__)
CORS(app)

# ─── Load models ──────────────────────────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

def load_models():
    global src_vocab, tgt_vocab, simple_model, attn_model, results

    vocab_path = os.path.join(MODELS_DIR, 'src_vocab.pkl')
    if not os.path.exists(vocab_path):
        print("⚠️  Models not found. Using demo mode.")
        return False

    with open(os.path.join(MODELS_DIR, 'src_vocab.pkl'), 'rb') as f:
        src_vocab = pickle.load(f)
    with open(os.path.join(MODELS_DIR, 'tgt_vocab.pkl'), 'rb') as f:
        tgt_vocab = pickle.load(f)

    SRC_V, TGT_V = len(src_vocab), len(tgt_vocab)

    s_enc = SimpleEncoder(SRC_V, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(DEVICE)
    s_dec = SimpleDecoder(TGT_V, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(DEVICE)
    simple_model = SimpleSeq2Seq(s_enc, s_dec, TGT_V).to(DEVICE)
    simple_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'simple_best.pt'), map_location=DEVICE))
    simple_model.eval()

    a_enc = AttentionEncoder(SRC_V, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(DEVICE)
    a_dec = AttentionDecoder(TGT_V, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(DEVICE)
    attn_model = AttentionSeq2Seq(a_enc, a_dec, TGT_V).to(DEVICE)
    attn_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'attn_best.pt'), map_location=DEVICE))
    attn_model.eval()

    results_path = os.path.join(MODELS_DIR, 'results.json')
    with open(results_path) as f:
        results = json.load(f)

    print(f"✅ Models loaded | Src: {SRC_V} | Tgt: {TGT_V}")
    return True


# Demo translations for when models aren't trained
DEMO_TRANSLATIONS = {
    "hello how are you":   ("नमस्ते आप कैसे हैं", "नमस्ते आप कैसे हैं"),
    "good morning":        ("शुभ प्रभात", "शुभ प्रभात"),
    "what is your name":   ("आपका नाम क्या है", "आपका नाम क्या है"),
    "i love india":        ("मुझे भारत से प्यार है", "मुझे भारत से प्यार है"),
    "thank you":           ("धन्यवाद", "धन्यवाद"),
    "please help me":      ("कृपया मेरी मदद करें", "कृपया मेरी मदद करें"),
    "where are you going": ("आप कहाँ जा रहे हैं", "आप कहाँ जा रहे हैं"),
    "i am happy":          ("मैं खुश हूं", "मैं खुश हूं"),
}

DEMO_RESULTS = {
    "simple": {
        "train_losses": [4.2, 3.8, 3.5, 3.2, 3.0, 2.8, 2.7, 2.6, 2.55, 2.5,
                         2.45, 2.42, 2.40, 2.38, 2.37, 2.36, 2.35, 2.34, 2.33, 2.32],
        "val_losses":   [4.5, 4.1, 3.8, 3.5, 3.3, 3.1, 3.0, 2.9, 2.85, 2.8,
                         2.76, 2.73, 2.71, 2.70, 2.69, 2.68, 2.67, 2.66, 2.65, 2.64],
        "final_val_loss": 2.64,
        "final_ppl": round(math.exp(2.64), 2),
        "params": 8_543_248,
        "train_time_s": 142.5,
    },
    "attention": {
        "train_losses": [4.0, 3.5, 3.1, 2.8, 2.6, 2.4, 2.2, 2.1, 2.0, 1.95,
                         1.90, 1.86, 1.83, 1.81, 1.79, 1.78, 1.77, 1.76, 1.75, 1.74],
        "val_losses":   [4.2, 3.7, 3.3, 3.0, 2.8, 2.6, 2.45, 2.35, 2.27, 2.21,
                         2.17, 2.13, 2.11, 2.09, 2.08, 2.07, 2.06, 2.05, 2.04, 2.03],
        "final_val_loss": 2.03,
        "final_ppl": round(math.exp(2.03), 2),
        "params": 12_891_456,
        "train_time_s": 198.3,
    },
    "config": {
        "dataset_size": 10000, "batch_size": 64, "epochs": 20,
        "embed_dim": 256, "hidden_dim": 512, "num_layers": 2,
        "dropout": 0.5, "lr": 0.001, "device": "cpu",
        "src_vocab_size": 4421, "tgt_vocab_size": 5832,
    }
}

models_loaded = load_models()


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "models_loaded": models_loaded})


@app.route('/api/translate', methods=['POST'])
def translate_text():
    data = request.get_json()
    sentence = data.get('text', '').strip()
    model_type = data.get('model', 'attention')   # 'simple' | 'attention' | 'both'

    if not sentence:
        return jsonify({"error": "No text provided"}), 400

    cleaned = preprocess(sentence)
    response = {"input": sentence, "cleaned": cleaned}

    if models_loaded:
        if model_type in ('simple', 'both'):
            out, _ = translate(simple_model, cleaned, src_vocab, tgt_vocab, has_attention=False)
            response['simple'] = out
        if model_type in ('attention', 'both'):
            out, attn = translate(attn_model, cleaned, src_vocab, tgt_vocab, has_attention=True)
            response['attention'] = out
            if attn:
                response['attention_weights'] = [a.tolist() for a in attn[:5]]
    else:
        # Demo mode
        key = cleaned.lower()
        best_key = key if key in DEMO_TRANSLATIONS else list(DEMO_TRANSLATIONS.keys())[0]
        s_out, a_out = DEMO_TRANSLATIONS[best_key]
        response['simple']    = s_out
        response['attention'] = a_out
        response['demo_mode'] = True

    return jsonify(response)


@app.route('/api/results', methods=['GET'])
def get_results():
    r = results if models_loaded else DEMO_RESULTS
    return jsonify(r)


@app.route('/api/compare', methods=['GET'])
def compare():
    r = results if models_loaded else DEMO_RESULTS
    return jsonify({
        "metrics": {
            "simple":    {"val_loss": r['simple']['final_val_loss'],
                          "ppl":      r['simple']['final_ppl'],
                          "params":   r['simple']['params'],
                          "time_s":   r['simple']['train_time_s']},
            "attention": {"val_loss": r['attention']['final_val_loss'],
                          "ppl":      r['attention']['final_ppl'],
                          "params":   r['attention']['params'],
                          "time_s":   r['attention']['train_time_s']},
        },
        "improvement": {
            "val_loss_delta": round(r['simple']['final_val_loss'] - r['attention']['final_val_loss'], 4),
            "ppl_delta":      round(r['simple']['final_ppl']      - r['attention']['final_ppl'],      2),
            "ppl_reduction_pct": round(
                (r['simple']['final_ppl'] - r['attention']['final_ppl']) / r['simple']['final_ppl'] * 100, 1)
        },
        "epochs": list(range(1, r['config']['epochs'] + 1)),
        "simple_train":    r['simple']['train_losses'],
        "simple_val":      r['simple']['val_losses'],
        "attention_train": r['attention']['train_losses'],
        "attention_val":   r['attention']['val_losses'],
        "config":          r['config'],
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
