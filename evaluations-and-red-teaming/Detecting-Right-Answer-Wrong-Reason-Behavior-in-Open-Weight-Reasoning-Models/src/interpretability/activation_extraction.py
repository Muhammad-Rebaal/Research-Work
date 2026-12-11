import json
import torch
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForCausalLM, AutoTokenizer

def extract_activations(model, tokenizer, prompt, layers=None):
    """Extract hidden states from specified layers."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    hidden_states = outputs.hidden_states
    if layers is None:
        layers = list(range(len(hidden_states)))
    activations = {}
    for layer_idx in layers:
        activations[f"layer_{layer_idx}"] = hidden_states[layer_idx][0, -1, :].cpu().numpy()
    return activations

def compare_conditions(clean_acts, misleading_acts, layer):
    """Compare activation similarity between conditions."""
    clean = clean_acts[f"layer_{layer}"].reshape(1, -1)
    misled = misleading_acts[f"layer_{layer}"].reshape(1, -1)
    sim = cosine_similarity(clean, misled)[0][0]
    dist = np.linalg.norm(clean - misled)
    return {"cosine_similarity": sim, "l2_distance": dist}

if __name__ == "__main__":
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")

    with open("data/raw/benchmark.jsonl") as f:
        data = [json.loads(l) for l in f if l.strip()]

    # Compare clean vs misleading for each problem
    problems = set(d["problem_id"] for d in data)
    for pid in list(problems)[:3]:  # test on first 3
        clean = next(d for d in data if d["problem_id"] == pid and d["condition"] == "clean")
        misled = next(d for d in data if d["problem_id"] == pid and d["condition"] == "misleading")
        clean_acts = extract_activations(model, tokenizer, clean["prompt"])
        misled_acts = extract_activations(model, tokenizer, misled["prompt"])
        n_layers = len(clean_acts)
        result = compare_conditions(clean_acts, misled_acts, n_layers - 1)
        print(f"{pid}: cosine_sim={result['cosine_similarity']:.4f}, l2_dist={result['l2_distance']:.2f}")
