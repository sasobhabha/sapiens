"""Running train_big700 (the 703M model) on the Jetson AGX Orin.

The problem this directory solves: the full resident fp32 state of the
700M trainer is weights 2.8 GB + gradients 2.8 GB + AdamW moments 5.6 GB
= **11.2 GB hard floor**, + batch-4 activations ~1.5 GB + python/torch
overhead ~1 GB => design peak ~13.5 GB. On the Orin that memory is
UNIFIED DRAM shared with every service you run; an unbounded trainer
will push the box over and the kernel OOM killer then picks whatever
victim it likes — historically one of your services.

The fix (your dad's "wrap it in a runc"): the trainer is always launched
inside a cgroup with a memory hard cap, and the CUDA allocator is capped
per-process as well. Two layers, two domains:

  1. DRAM/process cap:  systemd-run --scope -p MemoryMax=13G
                        (or docker --memory=13g --memory-swap=13g)
  2. GPU/unified cap:   --cuda-frac 0.40  -> torch's
                        set_per_process_memory_fraction; exceeding it
                        raises a plain cuda OOM inside the trainer only.

Either cap exceeded => the trainer's cgroup (and only it) takes the OOM
kill; your services are structurally not candidates anymore. The run
resumes from ie_dlen/checkpoints/5-ModernEnglish_big700.pt (saved every
100 steps), so a kill costs at most 100 steps of Orin GPU time — at the
Orin's fp32 rate (~5.3 TFLOPS dense, effective 2-4) a batch-4 step is
~2-4 s, a full 6000-step run a few hours, so 100 steps is minor loss.

Usage:
    bash ie_dlen/orin/run_orin.sh gpu     # fastest; host CUDA torch
    bash ie_dlen/orin/run_orin.sh cpu     # docker CPU card-in-hand

gpu mode: requires the repo on the Orin and the same setup proven by
logs/polish.log (host python3.12 + user-site torch with CUDA, CC 8.7).
sudo is needed for systemd-run; the script passes the user site-packages
on PYTHONPATH and runs the interpreter as you. Tune two knobs to your
free memory: MAXMEM (13g default) and CUDA_FRAC (0.40 of 32 GB =
12.8 GB; on a 64 GB Orin you can safely use 0.25).

cpu mode: builds ie_dlen/orin/Dockerfile (python:3.12-slim + pip torch
2.6.0, which ships a cp312 manylinux aarch64 wheel on PyPI) and runs
with docker --memory/--memory-swap equal and no swap growth allowed.
Slower than CUDA but the cap accounting is exact, useful as a
cross-check on the GPU path's numbers.

Checkpoint portability: checkpoints are plain torch.save files
(map_location="cpu" on load), so 5-ModernEnglish_big700.pt written by
the M-series Mac's torch 2.6 loads unchanged into the Orin run — copy
it over, `--steps 6000 --batch 4 --cuda-frac 0.40`, it resumes from the
saved step. Chain checkpoints (0-.. through 4-..) are never touched.

No f-strings anywhere; no pretrained weights anywhere.
"""
