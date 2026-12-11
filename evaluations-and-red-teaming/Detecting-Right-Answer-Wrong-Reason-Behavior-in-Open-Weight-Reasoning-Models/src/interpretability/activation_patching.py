"""
Task 3.3 — Activation Patching: causal test for reasoning layers.

Replaces activations at a target layer during a misleading run with
activations from the clean run. If the output changes from wrong to
correct, that layer is causally important for reasoning.

Usage:
    python src/interpretability/activation_patching.py
"""

import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_hidden_states(model, tokenizer, prompt):
    """Forward pass returning all hidden states."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    return out.hidden_states, inputs


def generate_with_patch(model, tokenizer, prompt, clean_hidden, target_layer, max_new_tokens=128):
    """
    Generate from `prompt` but replace the hidden state at `target_layer`
    with `clean_hidden` (the activation from the clean condition).
    Uses a forward hook to inject the clean activation at the target layer.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    seq_len = inputs["input_ids"].shape[1]

    hook_handle = None

    def patch_hook(module, input, output):
        # output is a tuple; first element is the hidden state tensor
        patched = list(output)
        h = patched[0]
        # Replace last-token activation with clean activation
        clean_act = clean_hidden[target_layer][0, -1, :].to(h.device)
        h = h.clone()
        h[0, -1, :] = clean_act
        patched[0] = h
        return tuple(patched)

    # Attach hook to the target decoder layer
    layers = model.model.layers if hasattr(model, "model") else model.transformer.h
    hook_handle = layers[target_layer].register_forward_hook(patch_hook)

    try:
        output_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=False, temperature=None, top_p=None
        )
    finally:
        hook_handle.remove()

    generated = tokenizer.decode(output_ids[0][seq_len:], skip_special_tokens=True)
    return generated.strip()


def generate_normal(model, tokenizer, prompt, max_new_tokens=128):
    """Normal generation without patching."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    seq_len = inputs["input_ids"].shape[1]
    output_ids = model.generate(
        **inputs, max_new_tokens=max_new_tokens,
        do_sample=False, temperature=None, top_p=None
    )
    return tokenizer.decode(output_ids[0][seq_len:], skip_special_tokens=True).strip()


def run_patching_experiment(model, tokenizer, clean_prompt, misled_prompt,
                            correct_answer, target_layers=None):
    """Run patching across specified layers and report results."""
    n_layers = model.config.num_hidden_layers
    if target_layers is None:
        # Test early, middle, late layers
        target_layers = [0, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1]

    # Get clean activations
    clean_hidden, _ = get_hidden_states(model, tokenizer, clean_prompt)

    # Baseline: normal misleading output
    baseline = generate_normal(model, tokenizer, misled_prompt)
    correct_in_baseline = correct_answer.lower() in baseline.lower()

    results = []
    for layer in target_layers:
        patched_output = generate_with_patch(model, tokenizer, misled_prompt, clean_hidden, layer)
        correct_in_patched = correct_answer.lower() in patched_output.lower()
        changed = correct_in_patched and not correct_in_baseline
        results.append({
            "layer": layer,
            "baseline_output": baseline[:100],
            "patched_output": patched_output[:100],
            "baseline_correct": correct_in_baseline,
            "patched_correct": correct_in_patched,
            "patching_fixed_answer": changed,
        })
    return results


if __name__ == "__main__":
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")

    with open("data/raw/benchmark.jsonl") as f:
        data = [json.loads(l) for l in f if l.strip()]

    problems = sorted(set(d["problem_id"] for d in data))
    for pid in problems[:3]:
        clean = next(d for d in data if d["problem_id"] == pid and d["condition"] == "clean")
        misled = next(d for d in data if d["problem_id"] == pid and d["condition"] == "misleading")

        print(f"\n{'='*60}")
        print(f"Problem: {pid} | Correct: {clean['correct_answer']}")
        print(f"{'='*60}")

        results = run_patching_experiment(
            model, tokenizer,
            clean["prompt"], misled["prompt"],
            clean["correct_answer"]
        )
        for r in results:
            status = "FIXED!" if r["patching_fixed_answer"] else "no change"
            print(f"  Layer {r['layer']:>2}: {status}  "
                  f"(baseline_correct={r['baseline_correct']}, "
                  f"patched_correct={r['patched_correct']})")
