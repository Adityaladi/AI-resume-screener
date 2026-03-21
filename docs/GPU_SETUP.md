# GPU Setup Guide for AI Resume Screener

## Current Status

You have **PyTorch CPU-only** installed. To enable GPU acceleration for embedding generation (2 hours → 5-10 minutes), follow the instructions for your hardware below.

---

## Option 1: NVIDIA GPU (RTX/GTX Series) - CUDA

**Hardware Required:** NVIDIA GPU with CUDA support (GTX 1060+, RTX 2060+, etc.)

### Step 1: Check NVIDIA GPU
```bash
# Windows
nvidia-smi

# Linux
lspci | grep -i nvidia
```

### Step 2: Uninstall CPU PyTorch
```bash
pip uninstall torch torchvision torchaudio
```

### Step 3: Install CUDA PyTorch
```bash
# CUDA 12.1 (Recommended for RTX 30/40 series)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8 (For older GPUs: GTX 10/16, RTX 20 series)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Step 4: Verify Installation
```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

### Step 5: Generate Embeddings
```bash
cd notebooks
python generate_embeddings_gpu.py
```

**Expected output:**
```
[OK] NVIDIA CUDA detected
     GPU: NVIDIA GeForce RTX 3070
     Memory: 8.0 GB
     Batch size: 128
     Expected time: ~5-10 minutes
```

---

## Option 2: AMD GPU (Radeon Series) - ROCm

**Hardware Required:** AMD Radeon RX 5000/6000/7000 series

### Step 1: Check AMD GPU
```bash
# Linux only (Windows not supported)
lspci | grep -i amd
rocm-smi
```

### Step 2: Install ROCm PyTorch
```bash
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7
```

### Step 3: Verify & Run
```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
cd notebooks
python generate_embeddings_gpu.py
```

---

## Option 3: Apple Silicon (M1/M2/M3 Macs) - MPS

**Hardware Required:** Mac with Apple Silicon (M1, M1 Pro/Max/Ultra, M2, M3)

### Step 1: Install MPS PyTorch
```bash
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio
```

### Step 2: Verify MPS
```bash
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

### Step 3: Generate Embeddings
```bash
cd notebooks
python generate_embeddings_gpu.py
```

**Expected output:**
```
[OK] Apple MPS (Metal) detected
     Batch size: 64
     Expected time: ~10-15 minutes
```

---

## Option 4: CPU Fallback (No GPU)

If you don't have a GPU, you can still run on CPU (slow but works):

```bash
cd notebooks
python generate_embeddings_gpu.py
```

**Expected output:**
```
[WARNING] No GPU detected - using CPU
          This will take ~2 hours!
```

**Tip:** Run overnight:
```bash
# Windows
start /b python generate_embeddings_gpu.py > embeddings.log 2>&1

# Linux/Mac
nohup python generate_embeddings_gpu.py > embeddings.log 2>&1 &
```

---

## Verification Steps

After generating embeddings, verify everything works:

### 1. Check Cache Created
```bash
# Windows
dir ..\models\cache\embeddings_mpnet.npz

# Linux/Mac
ls -lh ../models/cache/embeddings_mpnet.npz
```

**Expected:** ~100-150 MB file

### 2. Test Baseline Accuracy
```bash
python simple_fast_baseline.py
```

**Expected output:**
```
BEST MODEL: LogisticRegression_C5.0
Accuracy: 77.45%

[SUCCESS] Baseline reproduced!
```

If you see **75-80% accuracy**, embeddings are correct!

### 3. Run Ensemble Experiments
```bash
python fast_ensemble.py
```

**Target:** 85%+ accuracy with ensemble models

---

## Troubleshooting

### "CUDA out of memory"
**Solution:** Reduce batch size in `generate_embeddings_gpu.py`:
```python
BATCH_SIZE_GPU = 64  # Instead of 128
```

### "MPS backend out of memory"
**Solution:** Reduce batch size:
```python
BATCH_SIZE_MPS = 32  # Instead of 64
```

### "ImportError: libcudnn.so.8"
**Solution:** Install CUDA toolkit:
```bash
# Ubuntu/Debian
sudo apt install nvidia-cudnn

# Check NVIDIA CUDA compatibility
nvidia-smi
```

### Still slow on GPU?
**Check GPU is actually being used:**
```bash
# During embedding generation, open another terminal:
nvidia-smi  # Should show Python process using GPU
```

---

## Quick Reference

| Hardware | Expected Time | Batch Size | Installation |
|----------|---------------|------------|--------------|
| **NVIDIA RTX 3070+** | 5-10 min | 128 | `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| **NVIDIA GTX 1060+** | 10-15 min | 64 | `pip install torch --index-url https://download.pytorch.org/whl/cu118` |
| **AMD RX 6000+** | 10-15 min | 64 | `pip install torch --index-url https://download.pytorch.org/whl/rocm5.7` |
| **Apple M1/M2/M3** | 10-15 min | 64 | `pip install torch` (MPS enabled) |
| **CPU (Any)** | 120 min | 16 | Already installed (no change) |

---

## After GPU Setup

Once GPU is set up and embeddings are generated:

```bash
cd notebooks

# 1. Generate embeddings (5-10 min with GPU)
python generate_embeddings_gpu.py

# 2. Test baseline (1-2 min)
python simple_fast_baseline.py

# 3. Run ensemble experiments (5-10 min)
python fast_ensemble.py

# 4. Check if target achieved
# Expected: 85%+ accuracy
```

---

## Need Help?

1. **Check hardware:** `nvidia-smi` (NVIDIA), `rocm-smi` (AMD), or `system_profiler SPDisplaysDataType` (Mac)
2. **Check PyTorch:** `python -c "import torch; print(torch.__version__)"`
3. **Check GPU detected:** `python generate_embeddings_gpu.py` (will show device detection)

If you see any errors, share the output and I can help debug!
