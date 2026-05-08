"""
download_model.py — Downloads Qwen2.5-3B-Instruct for SalesIQ Pro
==================================================================
Run this once. The model (~6GB) is saved to ./ai_model/
After download, restart app.py — the AI chatbot upgrades automatically.

Install deps first:
    pip install torch transformers accelerate sentencepiece
"""
import sys
from pathlib import Path

print("\n" + "="*60)
print("  SalesIQ Pro — AI Model Downloader")
print("  Model: Qwen/Qwen2.5-3B-Instruct")
print("="*60)

# Check dependencies
missing = []
for pkg, imp in [("torch","torch"), ("transformers","transformers"),
                 ("accelerate","accelerate"), ("sentencepiece","sentencepiece")]:
    try:
        __import__(imp)
        print(f"✅ {pkg}")
    except ImportError:
        missing.append(pkg)
        print(f"❌ {pkg}")

if missing:
    print(f"\n⚠️  Install missing packages:")
    print(f"   pip install {' '.join(missing)}")
    print(f"\n   For CPU-only PyTorch (smaller download ~200MB):")
    print(f"   pip install torch --index-url https://download.pytorch.org/whl/cpu")
    sys.exit(1)

import torch
cuda = torch.cuda.is_available()
print(f"\n{'🎮 GPU detected: ' + torch.cuda.get_device_name(0) if cuda else '💻 Running on CPU'}")
print(f"   Model will load in {'float16 (fast)' if cuda else 'float32 (slower but works)'}")

SAVE_PATH = Path(__file__).parent / "ai_model"
MODEL_ID  = "Qwen/Qwen2.5-3B-Instruct"
print(f"\n📥 Downloading {MODEL_ID} (~6GB) to ./{SAVE_PATH.name}/")
print("   This runs once — future starts load from disk instantly.\n")

from transformers import AutoTokenizer, AutoModelForCausalLM

print("→ Downloading tokenizer...")
tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

print("→ Downloading model weights...")
dtype = torch.float16 if cuda else torch.float32
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=dtype,
    device_map="auto" if cuda else None,
    low_cpu_mem_usage=True,
    trust_remote_code=True
)

print(f"→ Saving to {SAVE_PATH}...")
SAVE_PATH.mkdir(exist_ok=True)
tok.save_pretrained(SAVE_PATH)
model.save_pretrained(SAVE_PATH)

# Quick test
print("\n🧪 Running test inference...")
inputs = tok("What is e-commerce?", return_tensors="pt")
if cuda:
    inputs = {k: v.cuda() for k, v in inputs.items()}
out = model.generate(**inputs, max_new_tokens=30, do_sample=False)
test = tok.decode(out[0], skip_special_tokens=True)
print(f"   Test: {test[:80]}...")

print(f"\n✅ Done! Model saved to: {SAVE_PATH}")
print("🚀 Restart app.py — the AI chatbot will use Qwen2-1.5B automatically!")
print("="*60 + "\n")
