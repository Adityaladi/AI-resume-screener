#!/usr/bin/env python3
"""
GPU-Accelerated Embedding Generation
=====================================

Generates embeddings with automatic GPU detection and optimization.

Supports:
- NVIDIA CUDA (RTX/GTX series)
- AMD ROCm (Radeon series)
- Apple MPS (M1/M2/M3 Macs)
- CPU fallback (slow but works)

Expected speeds:
- CPU: ~2 hours (14,656 resumes)
- GPU: ~5-10 minutes

Author: AI Resume Screener Team
Date: 2025
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from datetime import datetime, timedelta
import time

from sentence_transformers import SentenceTransformer

# ============================================================================
# Configuration
# ============================================================================

DATA_PATH = Path("../data/resumes_final.csv")
EMBEDDINGS_CACHE = Path("../models/cache/embeddings_mpnet.npz")
MODEL_NAME = "all-mpnet-base-v2"

# Batch sizes optimized for different hardware
BATCH_SIZE_GPU = 128   # CUDA/ROCm
BATCH_SIZE_MPS = 64    # Apple Silicon
BATCH_SIZE_CPU = 16    # CPU fallback

# ============================================================================
# GPU Detection
# ============================================================================

def detect_device():
    """Detect best available device with detailed info."""
    print("\n" + "="*70)
    print("GPU DETECTION")
    print("="*70)
    
    # Check CUDA (NVIDIA)
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        batch_size = BATCH_SIZE_GPU
        print(f"[OK] NVIDIA CUDA detected")
        print(f"     GPU: {gpu_name}")
        print(f"     Memory: {gpu_memory:.1f} GB")
        print(f"     Batch size: {batch_size}")
        print(f"     Expected time: ~5-10 minutes")
        return device, batch_size
    
    # Check MPS (Apple Silicon)
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = "mps"
        batch_size = BATCH_SIZE_MPS
        print(f"[OK] Apple MPS (Metal) detected")
        print(f"     Batch size: {batch_size}")
        print(f"     Expected time: ~10-15 minutes")
        return device, batch_size
    
    # Fallback to CPU
    device = "cpu"
    batch_size = BATCH_SIZE_CPU
    print(f"[WARNING] No GPU detected - using CPU")
    print(f"          This will take ~2 hours!")
    print(f"          Batch size: {batch_size}")
    print()
    print("To enable GPU acceleration:")
    print("  NVIDIA GPU: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
    print("  AMD GPU:    pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm5.7")
    print("  Apple M1+:  pip install torch torchvision (MPS enabled by default)")
    
    return device, batch_size

# ============================================================================
# Main Generation
# ============================================================================

def main():
    print("\n" + "="*70)
    print("AI RESUME SCREENER - GPU-ACCELERATED EMBEDDING GENERATION")
    print("="*70)
    
    start_time = time.time()
    
    # Detect device
    device, batch_size = detect_device()
    
    # Load data
    print("\n[1/3] Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"[OK] Loaded {len(df)} resumes")
    
    # Check if cache exists
    if EMBEDDINGS_CACHE.exists():
        print(f"\n[WARNING] Cache already exists: {EMBEDDINGS_CACHE}")
        response = input("Delete and regenerate? (y/n): ")
        if response.lower() != 'y':
            print("[ABORT] Keeping existing cache")
            return
        EMBEDDINGS_CACHE.unlink()
        print("[OK] Deleted stale cache")
    
    # Load model
    print(f"\n[2/3] Loading SentenceTransformer model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device=device)
    print(f"[OK] Model loaded on device: {device}")
    
    # Generate embeddings
    print(f"\n[3/3] Generating embeddings...")
    print(f"     Device: {device.upper()}")
    print(f"     Batch size: {batch_size}")
    print(f"     Normalize: True")
    print()
    
    gen_start = time.time()
    
    embeddings = model.encode(
        df['resume_text'].tolist(),
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        device=device
    )
    
    gen_time = time.time() - gen_start
    
    print(f"\n[OK] Embeddings generated in {gen_time:.1f}s ({gen_time/60:.1f} min)")
    print(f"[OK] Shape: {embeddings.shape}")
    print(f"[OK] First embedding norm: {np.linalg.norm(embeddings[0]):.6f} (should be 1.0)")
    
    # Save cache
    print(f"\n[SAVE] Caching to {EMBEDDINGS_CACHE}...")
    EMBEDDINGS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        EMBEDDINGS_CACHE,
        embeddings=embeddings,
        n_texts=len(df),
        model_name=MODEL_NAME,
        device=device,
        batch_size=batch_size,
        generation_time=gen_time,
        timestamp=datetime.now().isoformat()
    )
    
    cache_size = EMBEDDINGS_CACHE.stat().st_size / 1e6
    print(f"[OK] Cache saved ({cache_size:.1f} MB)")
    
    # Verify cache
    print(f"\n[VERIFY] Testing cache integrity...")
    cached = np.load(EMBEDDINGS_CACHE)
    assert cached['embeddings'].shape == embeddings.shape
    assert int(cached['n_texts']) == len(df)
    print(f"[OK] Cache verified")
    
    total_time = time.time() - start_time
    print("\n" + "="*70)
    print("COMPLETE")
    print("="*70)
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Device: {device.upper()}")
    print(f"Speedup vs CPU: ~{120*60/gen_time:.1f}x faster" if device != "cpu" else "N/A")
    print()
    print("Next steps:")
    print("  1. Run: python simple_fast_baseline.py")
    print("  2. Verify baseline accuracy: 75-80%")
    print("  3. Run: python fast_ensemble.py")
    print("  4. Target: 85%+ accuracy")
    print("="*70)

if __name__ == "__main__":
    main()
