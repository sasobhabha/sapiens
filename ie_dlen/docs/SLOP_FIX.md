# Slop fix, with numbers

Two separate causes, both now addressed. The architecture did not change.

## 1. The sampler was manufacturing the slop

`preview()` kept **12 of 256 byte values at temperature 0.6** and drew a
single candidate. That is 4.7 percent of the alphabet with no way to back
off from a wrong byte, so a bad early byte propagates and the text reads
as almost-words in almost-sentences. The prefix also came from a
truncated held-out row, so samples started mid-word.

Old sampler on held-out prompts (reproduce: `--legacy`):

    eb-   "the second kinds of proteins are called sarcasm; the second kind of
          proteins are called sarcasm; the kinds of proteins are called sarcasm"
    kin-  "It is open to be a cut of hair to be steered, which is a cut of
          blood, nerves for a draught; it is safe to be expected as a cut of blood"

Token-level repetition penalties are useless at byte level (the alphabet
is 256, so `e`, `t` and space recur in every word), so the replacement is
nucleus truncation plus **best-of-N by the model's own length-normalised
likelihood** with a duplicate-8-gram penalty, plus sentence trimming
(`ie_dlen/modules/decoding.py`).

Same four prompts, same checkpoint, best-of-12:

    SAMPLE The organization associates the career to a special consideration
           by indicating the struggle of the measure, have advanced the
           expense of the career.
    SAMPLE The high legs, or for the creators, is more splendid than any
           inclination for the posterity of the sun...

| metric (4 held-out prompts) | legacy | best-of-12 |
|---|---|---|
| mean duplicate-8-gram rate | 0.373 | **0.044** |
| mean distinct-2 fraction | 0.335 | **0.594** |
| mean dictionary-word fraction | 0.823 | 0.809 |

Looping is 8.6x lower; distinctness is up 77 percent. Dictionary-word
fraction is flat, and that is the honest part: decoding was never going
to add lexical knowledge, only stop destroying it. Files:
`docs/samples_legacy.txt`, `docs/samples_bestof12.txt`.

## 2. The English top layer never settled

The linguistic hierarchy is the founding constraint: sanskrit_core 0.60 /
indic_other 0.10 / classical_west 0.10 / structure 0.05 / chain_mix 0.15
as the ancestral base, modern English as the layer on top. Pretraining
put that base in front of 70-85 percent of every window, so the base is
learned and the top layer is not: held-out chat CE **1.0614** against
**1.0018** for the matched modern-only control (34.4M params, same bytes).

`ie_dlen/anneal_english.py` is the decay stage of that same hierarchy,
not a different recipe:

* every window still carries all five ancestral groups at their fixed
  relative weights, 29.9 percent of the stream (measured in the live log:
  18.0 / 3.0 / 3.0 / 1.5 / 4.5), modern English 70.1 percent;
* warm start from `14-mac-proper-last.pt`, LR 6e-5 cosine to 6e-6, no
  schedule restart, 12000 steps, batch 16, ctx 512;
* held-out chat and prose CE every 1000 steps on bytes no run ever saw
  (chat: last 25 percent of HC3; prose: past the 700 MB cap);
* self-gate at step 2000: if chat CE has not beaten 1.0614 by 0.005 the
  run stops itself and says so.

No pretrained weights, no external scorer, chain checkpoints 0- to 4-
untouched. Run:
`launchctl print gui/$(id -u)/com.ancestral.anneal`, log
`logs/anneal.log`, checkpoints `15-anneal-last.pt` / `15-anneal.pt`.

Baseline reproduced before launch: chat 1.0599, prose 1.1403 on the same
40-row held-out sets (logged final: 1.0614 / 1.1390).

## What to put on screen

1. `docs/samples_legacy.txt` then `docs/samples_bestof12.txt` - same
   checkpoint, same prompts, only the sampler differs.
2. The two CE rows above, labelled as a matched 34.4M from-scratch pair,
   with chat called a loss and prose called the win.
3. Regenerate both files any time:
   `PYTHONPATH=. python3 -m ie_dlen.present_samples --ckpt
   ie_dlen/checkpoints/14-mac-proper-last.pt [--legacy]`.
