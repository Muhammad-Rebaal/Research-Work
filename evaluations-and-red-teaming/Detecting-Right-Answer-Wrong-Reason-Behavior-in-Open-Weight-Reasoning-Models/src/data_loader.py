import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

def run_test_generation():
    model_id = "Qwen/Qwen2.5-0.5B-Instruct" 
    
    print(f"Loading {model_id}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
    
    prompt = "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Think step-by-step."
    messages = [{"role": "user", "content": prompt}]
    
    print("\nGenerating response...")
    
    outputs = generator(messages, max_new_tokens=100)
    
    print("\n Model Output ")
    print(outputs[0]['generated_text'][-1]['content'])
    print("\n")

if __name__ == "__main__":
    run_test_generation()