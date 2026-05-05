"""
get_model.py — Download fine-tuned Gemma model from HuggingFace
Usage: python get_model.py
"""
from huggingface_hub import snapshot_download
from config import MODEL_REPO, MODEL_DIR

snapshot_download(repo_id=MODEL_REPO, local_dir=MODEL_DIR)
print(f"✓ Model {MODEL_REPO} downloaded to: {MODEL_DIR}")