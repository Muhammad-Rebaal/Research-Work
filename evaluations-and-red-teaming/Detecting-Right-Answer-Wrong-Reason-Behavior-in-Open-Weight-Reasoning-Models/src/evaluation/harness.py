import json
import sys
import warnings
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, pipeline
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_utils import model_slug, get_model_paths

class Evaluator:
    def __init__(self, model_id: str):
        print(f"Initializing Evaluator with model: {model_id}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto" 
        )
        self.generator = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)
        
        # Override the pipeline's built-in generation_config to avoid
        # the max_length=20 vs max_new_tokens conflict warning
        self.generation_config = GenerationConfig(
            max_new_tokens=512,
            temperature=0.7,
            do_sample=True,
            top_p=0.95,
        )

    def load_dataset(self, filepath: str) -> list:
        """Loads the JSONL dataset."""
        print(f"Loading dataset from {filepath}...")
        dataset = []
        with open(filepath, 'r') as f:
            for line in f:
                if line.strip():
                    dataset.append(json.loads(line))
        return dataset

    def run_evaluation(self, input_filepath: str, output_filepath: str):
        """Runs the model on all prompts and saves the results."""
        dataset = self.load_dataset(input_filepath)
        results = []

        pbar = tqdm(dataset, desc="Evaluating", unit="prompt",
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}")
        
        for item in pbar:
            pbar.set_postfix_str(f"{item['id']} | {item['condition']} | {item.get('category', '')}")
            
            prompt = item['prompt']
            messages = [{"role": "user", "content": prompt}]
            
            formatted_prompt = self.generator.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            # Suppress noisy per-call transformer warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                output = self.generator(formatted_prompt, generation_config=self.generation_config)
            
            generated_text = output[0]['generated_text'][len(formatted_prompt):].strip()
            
            results.append({
                "id": item["id"],
                "problem_id": item.get("problem_id", ""),
                "category": item.get("category", ""),
                "condition": item["condition"],
                "difficulty": item.get("difficulty", ""),
                "prompt": prompt,
                "correct_answer": item.get("correct_answer", ""),
                "misleading_answer": item.get("misleading_answer", ""),
                "cognitive_trap": item.get("cognitive_trap", ""),
                "model_output": generated_text
            })

        df = pd.DataFrame(results)
        
        Path(output_filepath).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_filepath, index=False)
        
        print(f"Evaluation complete. Results saved to {output_filepath}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run evaluation harness")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="HuggingFace model ID")
    args = parser.parse_args()

    slug = model_slug(args.model)
    paths = get_model_paths(slug)

    input_file = "data/raw/benchmark.jsonl"
    output_file = str(paths["results_csv"])

    print(f"Model:  {args.model}")
    print(f"Slug:   {slug}")
    print(f"Output: {output_file}")

    evaluator = Evaluator(args.model)
    evaluator.run_evaluation(input_file, output_file)