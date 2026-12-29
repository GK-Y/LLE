# LLE (Low Level Engine)
--- 

An inference engine to run model locally on a 3050 RTX card with 6gb vram.
Purpose is to learn: 
How an inference engine works ? 
How to do performance engineering and gpu systems ? 
Understand the model and the model architecture ?

Model: LFM3-1.7B (tri-hybrid: short conv + sliding/full attention)
GPU(laptop): RTX 3050 6GB
Stack: CUDA,Cpp,Python

Progress:
- [x] Breifly understanding model architecture
- [x] GGUF parser and loading weights to GPU
- [x] Token embedding kernel
- [x] Verification helper by comparing against HF code
- [x] RMSNorm kernel
- [ ] Convolution kernel 
- [ ] Makefile system
