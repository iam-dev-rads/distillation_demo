#!/usr/bin/env python3
"""Minimal test to see where the script gets stuck."""

import sys
import os
import time

print("="*60, flush=True)
print("TEST SCRIPT STARTED", flush=True)
print("="*60, flush=True)

print("Step 1: Basic imports...", flush=True)
import torch
print("  ✓ torch imported", flush=True)

print("Step 2: Checking MPS...", flush=True)
print(f"  MPS available: {torch.backends.mps.is_available()}", flush=True)
print(f"  MPS built: {torch.backends.mps.is_built()}", flush=True)

print("Step 3: Importing transformers (this may take a moment)...", flush=True)
from transformers import AutoTokenizer, AutoModelForCausalLM
print("  ✓ transformers imported", flush=True)

print("Step 4: Loading tokenizer...", flush=True)
start = time.time()
model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
print(f"  ✓ Tokenizer loaded in {time.time()-start:.1f}s", flush=True)

print("Step 5: Loading model to MPS (THIS MAY TAKE SEVERAL MINUTES)...", flush=True)
print("  Please be patient, watching for progress...", flush=True)
start = time.time()

try:
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="mps",
        torch_dtype=torch.float16,
    )
    print(f"  ✓ Model loaded in {time.time()-start:.1f}s", flush=True)
except Exception as e:
    print(f"  ✗ Model loading FAILED: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nStep 6: Testing simple generation...", flush=True)
test_text = "Hello"
inputs = tokenizer(test_text, return_tensors="pt").to("mps")
print("  Input prepared, generating...", flush=True)

start = time.time()
outputs = model.generate(**inputs, max_new_tokens=10)
print(f"  ✓ Generation completed in {time.time()-start:.1f}s", flush=True)

result = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"  Result: {result}", flush=True)

print("\n" + "="*60, flush=True)
print("✅ ALL TESTS PASSED!", flush=True)
print("="*60, flush=True)
