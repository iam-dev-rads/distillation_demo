#!/usr/bin/env python3
"""Quick test to verify MPS (Metal Performance Shaders) is working correctly."""

import torch
import sys

print("Testing PyTorch MPS support...", flush=True)
print(f"PyTorch version: {torch.__version__}", flush=True)
print(f"MPS available: {torch.backends.mps.is_available()}", flush=True)
print(f"MPS built: {torch.backends.mps.is_built()}", flush=True)

if not torch.backends.mps.is_available():
    print("\n❌ MPS is not available on this system!", flush=True)
    sys.exit(1)

print("\nTesting basic MPS operations...", flush=True)

try:
    # Create a simple tensor on MPS
    x = torch.randn(100, 100).to("mps")
    print("✓ Created tensor on MPS", flush=True)
    
    # Test matrix multiplication
    y = torch.matmul(x, x)
    print("✓ Matrix multiplication works", flush=True)
    
    # Move back to CPU
    z = y.cpu()
    print("✓ Moved tensor back to CPU", flush=True)
    
    print("\n✅ MPS is working correctly!", flush=True)
    
except Exception as e:
    print(f"\n❌ MPS test failed: {e}", flush=True)
    sys.exit(1)

print("\nTesting model loading (this may take a moment)...", flush=True)

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
    print(f"Loading {model_id}...", flush=True)
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    print("✓ Tokenizer loaded", flush=True)
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="mps",
        torch_dtype=torch.float16,
    )
    print("✓ Model loaded on MPS", flush=True)
    
    # Test a simple generation
    print("\nTesting inference...", flush=True)
    test_input = tokenizer("Hello, how are you?", return_tensors="pt").to("mps")
    print("✓ Input prepared", flush=True)
    
    with torch.no_grad():
        output = model.generate(**test_input, max_new_tokens=10)
    print("✓ Generation completed", flush=True)
    
    result = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"\nGenerated text: {result}", flush=True)
    
    print("\n✅ Full model test passed! MPS is working correctly.", flush=True)
    
except Exception as e:
    print(f"\n❌ Model test failed: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)
