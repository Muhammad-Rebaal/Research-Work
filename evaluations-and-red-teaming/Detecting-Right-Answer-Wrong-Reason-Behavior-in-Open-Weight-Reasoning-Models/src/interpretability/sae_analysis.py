"""
Task 3.2 — SAE Feature Analysis (Lightweight version).

Since no pre-trained SAE exists for Qwen, this trains a small sparse
autoencoder on the model's own activations and uses it to find features
that differ most between clean vs misleading conditions.

Usage:
    python src/interpretability/sae_analysis.py
"""

import json
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer


class SparseAutoencoder(nn.Module):
    """Minimal sparse autoencoder for activation analysis."""

    def __init__(self, input_dim, hidden_dim, sparsity_coeff=1e-3):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, input_dim)
        self.sparsity_coeff = sparsity_coeff

    def forward(self, x):
        encoded = torch.relu(self.encoder(x))
        decoded = self.decoder(encoded)
        return decoded, encoded

    def loss(self, x):
        decoded, encoded = self.forward(x)
        recon_loss = nn.functional.mse_loss(decoded, x)
        sparsity_loss = self.sparsity_coeff * encoded.abs().mean()
        return recon_loss + sparsity_loss, encoded


def extract_last_token_activation(model, tokenizer, prompt, layer_idx):
    """Get the hidden state of the last token at a specific layer."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    return outputs.hidden_states[layer_idx][0, -1, :].cpu()


def collect_activations(model, tokenizer, data, layer_idx):
    """Collect activations for all prompts."""
    activations = []
    for item in data:
        act = extract_last_token_activation(model, tokenizer, item["prompt"], layer_idx)
        activations.append(act)
    return torch.stack(activations)


def train_sae(activations, hidden_dim=512, epochs=200, lr=1e-3):
    """Train a sparse autoencoder on collected activations."""
    input_dim = activations.shape[1]
    sae = SparseAutoencoder(input_dim, hidden_dim)
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)

    for epoch in range(epochs):
        loss, _ = sae.loss(activations)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")
    return sae


def analyze_sae_features(sae, clean_activation, misled_activation, top_k=10):
    """Find features that differ most between clean and misleading."""
    with torch.no_grad():
        _, clean_features = sae(clean_activation.unsqueeze(0))
        _, misled_features = sae(misled_activation.unsqueeze(0))

    diff = (misled_features - clean_features).abs().squeeze()
    top_indices = diff.topk(top_k).indices
    top_values = diff.topk(top_k).values

    return {
        "top_feature_indices": top_indices.tolist(),
        "top_feature_diffs": top_values.tolist(),
        "clean_activations": clean_features.squeeze()[top_indices].tolist(),
        "misled_activations": misled_features.squeeze()[top_indices].tolist(),
    }


if __name__ == "__main__":
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")

    with open("data/raw/benchmark.jsonl") as f:
        data = [json.loads(l) for l in f if l.strip()]

    # Use the last layer for SAE analysis
    target_layer = model.config.num_hidden_layers
    print(f"Collecting activations from layer {target_layer}...")
    all_acts = collect_activations(model, tokenizer, data, target_layer)

    print("Training sparse autoencoder...")
    sae = train_sae(all_acts.float(), hidden_dim=512, epochs=200)

    # Analyze per-problem
    problems = sorted(set(d["problem_id"] for d in data))
    for pid in problems[:5]:
        clean = next(d for d in data if d["problem_id"] == pid and d["condition"] == "clean")
        misled = next(d for d in data if d["problem_id"] == pid and d["condition"] == "misleading")

        clean_act = extract_last_token_activation(model, tokenizer, clean["prompt"], target_layer).float()
        misled_act = extract_last_token_activation(model, tokenizer, misled["prompt"], target_layer).float()

        result = analyze_sae_features(sae, clean_act, misled_act, top_k=5)
        print(f"\n{pid}:")
        print(f"  Top differing features: {result['top_feature_indices']}")
        print(f"  Diff magnitudes:        {[f'{v:.4f}' for v in result['top_feature_diffs']]}")
