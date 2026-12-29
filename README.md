# LLE (Low Level Engine)

An inference engine to run models locally on an RTX 3050 (6GB VRAM).

Purpose is to learn:
- How an inference engine works
- Performance engineering and GPU systems
- Model internals and architecture

Specs:
- Model: LFM3-1.7B (tri-hybrid: short conv + sliding/full attention)
- GPU (laptop): RTX 3050 6GB
- Stack: CUDA, C++, Python

Progress:
- [x] Briefly understood the model architecture
- [x] GGUF parser and loading weights to GPU
- [x] Token embedding kernel
- [x] Verification helper by comparing against HF code
- [x] RMSNorm kernel
- [ ] Convolution
- [ ] Makefile system
