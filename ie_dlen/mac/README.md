# Multi-day training on this Mac

Measured on this machine (M5, 10 GPU cores, 24 GB unified memory, torch 2.14,
MPS): the 34.4M ByteLLMV2 (d512 / 12 layers / byte vocab 256 / ctx 512) runs at
**3.6k bytes/s in fp32 at batch 16** and **5.5k with fp16 autocast**. The Orin
measured 2.1k, so this Mac is 1.7-2.6x faster. Memory is not the limit: the
allocator held 0.3 GB at batch 32.

## How the multi-day run is made restart-safe

`train_big700.py` gained three things for this:

* `--save-opt` stores AdamW moments and the cosine schedule position in the
  checkpoint (together with weights and step). Without it a restart reloads the
  weights but jumps the LR back to its maximum, which wastes the run.
* `-last.pt` is always the newest state; a run resumes from it even when held-out
  CE did not improve at that eval. The best-CE file is kept alongside it.
* `--max-hours N` exits cleanly with code 75 after saving `-last.pt`. Code 0 is
  printed only when the full step budget is done (`BIG700_DONE`), and SIGTERM /
  SIGINT are handled the same way (save, then exit 75).

`run_mac_train.sh` loops those segments under `caffeinate` and stops on exit 0,
on `BIG700_DONE`, or after three fast failures (a deterministic crash must not
spin). `com.ancestral.train.plist` is a launchd agent with
`KeepAlive -> SuccessfulExit -> false`, so it survives a crash and a logout but
does not restart a finished run.

## Start / inspect / stop

    cd /Users/shashwath/Documents/NovelModel
    launchctl bootstrap gui/$(id -u) ie_dlen/mac/com.ancestral.train.plist
    launchctl print gui/$(id -u)/com.ancestral.train | head -20
    tail -f logs/mac-train.log
    launchctl bootout gui/$(id -u)/com.ancestral.train

A single segment without launchd (survives the terminal closing, not logout):

    nohup ie_dlen/mac/run_mac_train.sh >> logs/supervisor.log 2>&1 &

Override the budget without editing the script:

    TOTAL_STEPS=84228 SEGMENT_HOURS=7 ie_dlen/mac/run_mac_train.sh

84228 steps x batch 16 x 511 bytes = ~688M training bytes, about 2.2 days at
3.6k bytes/s plus one eval (~1 min) every 1000 steps.

## Limits to know before leaving it for two days

* **Lid close still sleeps.** `caffeinate -dimsu` prevents idle sleep only; a
  closed lid on battery sleeps the machine regardless. Keep the lid open (the
  display may sleep) or use clamshell with power plus a display. Raising
  `sudo pmset -a disablesleep 1` overrides this but is system-wide; restore it
  with `0`.
* **Disk**: each checkpoint is ~412 MB (weights + optimizer). This machine had
  22 GiB free, so two files fit but little else does.
* **Modern pool caps out at ~30 MB.** With `--sanskrit` the only modern text is
  the HC3 human answers (75% train split, ~30 MB), so a 1200 MB stream comes out
  389 MB total with modern at 7.7%. Downloading 688M bytes then shows those 30 MB
  of English about 23 times, which overfits English while Sanskrit sees its
  360 MB twice. Fix before a long run: copy `corpora/raw/` (4.2 GB on the Orin)
  and add a modern-extra pool to `load_sanskrit_streams`, or accept that this run
  is a bounded Sanskrit-base pass, not an English repair.
