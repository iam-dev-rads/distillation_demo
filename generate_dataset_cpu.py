import json
import os
import sys

# Disable transformers progress bars and set verbosity BEFORE importing
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = '1'

# Force unbuffered output
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

print("="*60, flush=True)
print("GENERATE_DATASET.PY STARTING (CPU MODE - LOWER MEMORY)", flush=True)
print("="*60, flush=True)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as transformers_logging
import random
import time

# Disable transformers logging to reduce noise
transformers_logging.set_verbosity_error()

def get_prompts():
    base_prompts = [
        "Design a production RAG system for {scale} documents in the {industry} industry.",
        "Design an audit-compliant GenAI system for {industry}.",
        "Implement LLM evaluation framework for hallucination detection focusing on {metric}.",
        "Design multi-agent orchestration architecture for {use_case}.",
        "Add governance and explainability layer to GenAI platform for {industry}.",
        "Scale inference to {requests} requests per day for a {use_case} application.",
        "Implement vector DB lifecycle management for {data_type} data.",
        "Design secure prompt management system for {industry} applications."
    ]
    
    scales = ["1M", "5M", "10M", "50M", "100M"]
    industries = ["banking", "healthcare", "retail", "manufacturing", "insurance", "legal", "e-commerce", "government"]
    metrics = ["context relevance", "factual accuracy", "toxicity", "groundedness", "answer semantic similarity"]
    use_cases = ["customer support", "code generation", "document summarization", "data analysis", "financial forecasting"]
    requests = ["100K", "500K", "1M", "10M"]
    data_types = ["text", "multimodal", "image", "code snippets", "financial reports"]

    prompts = []
    # Generate exactly 50 prompts for testing (reduced from 200)
    random.seed(42)
    while len(prompts) < 50:
        base = random.choice(base_prompts)
        prompt = base.format(
            scale=random.choice(scales),
            industry=random.choice(industries),
            metric=random.choice(metrics),
            use_case=random.choice(use_cases),
            requests=random.choice(requests),
            data_type=random.choice(data_types)
        )
        if prompt not in prompts:
            prompts.append(prompt)
    return prompts

def main():
    # We use SmolLM2-360M-Instruct as the teacher.
    model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
    print(f"Loading teacher model {model_id} on CPU (lower memory)...", flush=True)
    print("NOTE: CPU inference is slower but uses less memory", flush=True)
    
    # Using float32 on CPU (MPS was causing issues)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    print("Tokenizer loaded, loading model...", flush=True)
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True  # Optimize for low memory
    )
    
    print("Model loaded successfully. Generating prompt templates...", flush=True)
    prompts = get_prompts()
    print(f"Generated {len(prompts)} prompts.", flush=True)
    
    os.makedirs("dataset", exist_ok=True)
    output_file = "dataset/train.jsonl"
    
    print(f"Checking for existing dataset at {output_file}...", flush=True)
    # If the file exists and has enough lines, skip generation
    if os.path.exists(output_file):
        with open(output_file, 'r') as f:
            lines = f.readlines()
        if len(lines) >= 50:
            print(f"Dataset already exists with {len(lines)} examples at {output_file}. Skipping generation.", flush=True)
            return

    print(f"Generating {len(prompts)} synthetic examples. This will take some time...", flush=True)
    print("NOTE: First generation is slowest. Please be patient...", flush=True)
    
    with open(output_file, "w") as f:
        for i, prompt_text in enumerate(prompts):
            gen_start = time.time()
            print(f"[{i+1}/{len(prompts)}] Generating response for: {prompt_text[:80]}...", flush=True)
            
            messages = [
                {"role": "user", "content": prompt_text}
            ]
            
            inputs = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt"
            )
            
            outputs = model.generate(
                inputs,
                max_new_tokens=150,  # Reduced from 250 to speed up
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )
            
            response_tokens = outputs[0][inputs.shape[1]:] # exclude prompt
            response_text = tokenizer.decode(response_tokens, skip_special_tokens=True).strip()
            
            data_dict = {
                "instruction": prompt_text,
                "output": response_text
            }
            
            f.write(json.dumps(data_dict) + "\n")
            f.flush()
            
            gen_time = time.time() - gen_start
            print(f"    ✓ Completed in {gen_time:.1f}s", flush=True)

    print(f"Dataset generation complete. Saved to {output_file}", flush=True)

if __name__ == "__main__":
    main()
