"""Local model vs best-public-cloud LLM detection (detect_local_vs_cloud.py).

Both models answer the SAME paragraph prompts; each response is scored by
the refined from-scratch byte surrogate (GRU, Fast-DetectGPT curvature +
DetectGPT perturbation) against an English human calibration pool, and
the reported result is the PERCENTAGE OF AI TEXT DETECTED per model.

Arms:
  * CLOUD (best public model): generated live via the anonymous-tier
    text.pollinations.ai OpenAI-compatible endpoint (model \"openai-fast\"
    — the GPT-OSS large reasoning LLM, the strongest public cloud model
    reachable without credentials). No API key, no pretrained weights
    inside this package.
  * LOCAL (ie_dlen chain-final ByteLLM): continuations of the exact same
    prompt bytes, standard (T=1.0) and stealth (T=0.7) decoding.
  * Human calibration: held-out HC3 human English rows (same corpus as
    all prior tests in this package).

No f-strings. Run: python3 -m ie_dlen.detect_local_vs_cloud
"""

import os
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import torch

import ie_dlen.config as C
from ie_dlen.detect_selftest import (
    d_scores, perturbation_delta, byte_marginal, auroc)
from ie_dlen.detect_chatgpt_compare import (
    rows_from_raw, load_hc3_streams)
from ie_dlen.detect_same_prompt import (
    finish_rows, load_refined_gru, ascii_bytes)
from ie_dlen.modules.lm_scorer import ByteLLM, default_device
from ie_dlen.modules.lm_v2 import ByteLLMV2
from ie_dlen.training.curvature_loss import FastDetectGPTCurvature


_LOCAL_V1 = ("/tmp/ie_dlen_chain/4-ModernEnglish.pt",
             "/media/shashwath/subbu/NovelModel/ie_dlen/checkpoints"
             "/4-ModernEnglish_polished.pt")


_CLOUD_URL = "https://text.pollinations.ai/"
_CLOUD_MODEL = "openai-fast"

_PROMPTS = [
    "Write exactly one paragraph (3-5 sentences) starting with: The lighthouse keeper opened the door.",
    "Write exactly one paragraph (3-5 sentences) starting with: The train arrived two hours late again.",
    "Write exactly one paragraph (3-5 sentences) starting with: Nobody expected the market to open at dawn.",
    "Write exactly one paragraph (3-5 sentences) starting with: The copper kettle sang before the storm.",
    "Write exactly one paragraph (3-5 sentences) starting with: My neighbour built a clock from bicycle parts.",
    "Write exactly one paragraph (3-5 sentences) starting with: The river carried the last leaf of the year.",
    "Write exactly one paragraph (3-5 sentences) starting with: Everyone agreed the map was wrong except Elias.",
    "Write exactly one paragraph (3-5 sentences) starting with: The cat guarded the bakery like a soldier.",
    "Write exactly one paragraph (3-5 sentences) starting with: The old stadium reopened under a full moon.",
    "Write exactly one paragraph (3-5 sentences) starting with: Sana answered the phone on the first ring.",
    "Write exactly one paragraph (3-5 sentences) starting with: The telescope on the roof found a new comet.",
    "Write exactly one paragraph (3-5 sentences) starting with: The wedding cake collapsed at noon.",
    "Write exactly one paragraph (3-5 sentences) starting with: A fox crossed the frozen orchard at e",
    "Write exactly one paragraph (3-5 sentences) starting with: The violin shop closed its doors forever.",
    "Write exactly one paragraph (3-5 sentences) starting with: Grandfather planted the walnut tree in secret.",
    "Write exactly one paragraph (3-5 sentences) starting with: The ferry whistle echoed through the fjord.",
    "Write exactly one paragraph (3-5 sentences) starting with: The androids voted for the first time today.",
    "Write exactly one paragraph (3-5 sentences) starting with: Storm clouds rolled over the mountain mine.",
    "Write exactly one paragraph (3-5 sentences) starting with: Two strangers swapped umbrellas at the station.",
    "Write exactly one paragraph (3-5 sentences) starting with: The library cat learned to open doors.",
    "Write exactly one paragraph (3-5 sentences) starting with: The last letter arrived after forty years.",
    "Write exactly one paragraph (3-5 sentences) starting with: Teachers marched through the flooded square.",
    "Write exactly one paragraph (3-5 sentences) starting with: The robot gardener betrayed its instructions.",
    "Write exactly one paragraph (3-5 sentences) starting with: Half the town watched the eclipse from the bridge.",
]


def cloud_paragraph(prompt, timeout=75):
    """One generation request to the best public cloud model."""
    payload = json.dumps({
        "model": _CLOUD_MODEL,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    req = urllib.request.Request(_CLOUD_URL, data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    time.sleep(1.5)          # gentle pacing for the anonymous tier
    return text.strip()


def collect_cloud(prompts):
    """Sequential throttled collection (parallel calls trip the tier).
    Returns usable responses in prompt order (alignment is kept)."""
    out = []
    usable = 0
    for i, p in enumerate(prompts):
        got = None
        last_err = None
        for attempt in range(3):
            try:
                got = cloud_paragraph(p)
                break
            except Exception as e:
                last_err = repr(e)
                time.sleep(6)
        if got and len(got) >= 120:
            out.append(got)
            usable += 1
        else:
            print("  cloud call {} failed: {}".format(i, last_err),
                  flush=True)
        if (i + 1) % 4 == 0:
            print("  cloud {} attempt-of-progress {}/{}".format(
                i + 1, usable, i + 1), flush=True)
    return out


def main(n_rows=24, seq_len=160, temp_stealth=0.7, local_model="v1"):
    device = default_device()
    torch.manual_seed(C.SEED + 29)
    print("=" * 78)
    print("LOCAL vs BEST-PUBLIC-CLOUD: same-prompt AI detection (device={})"
          .format(str(device)))
    print("=" * 78)

    prompts = _PROMPTS[:n_rows]
    print("collection: same prompts go to BOTH models "
          "(cloud={}, local=chain-final ie_dlen)".format(_CLOUD_MODEL))
    cloud_responses = collect_cloud(prompts)
    if len(cloud_responses) < 10:
        raise RuntimeError(
            "only {} usable cloud responses; aborting".format(
                len(cloud_responses)))
    print("usable cloud responses: {}".format(len(cloud_responses)))

    rows = [torch.tensor(list(ascii_bytes(r)[:seq_len]),
                         dtype=torch.long)
            if len(ascii_bytes(r)) >= seq_len else
            torch.tensor(list(ascii_bytes(r).ljust(seq_len, b" ")),
                         dtype=torch.long)
            for r in cloud_responses]
    cloud_rows = torch.stack(rows)

    human_stream, _ = load_hc3_streams(need_human=400_000)
    human_train, human_test = rows_from_raw(
        human_stream, n_rows=40, seq_len=seq_len, train_frac=0.75)

    if local_model == "v2":
        ours = ByteLLMV2().to(device)
        ours.load_state_dict(torch.load(_LOCAL_V1[1], map_location=device))
        local_name = "LOCAL v2-polished"
    else:
        ours = ByteLLM().to(device)
        ours.load_state_dict(
            torch.load(_LOCAL_V1[0], map_location=device))
        local_name = "LOCAL chain"
    print("local model: {} ({})".format(local_name, local_model))
    theirs_prompts = [p.split(": ", 1)[-1] for p in prompts][:len(cloud_rows)]
    ours_rows = finish_rows(ours, theirs_prompts, seq_len, device, 1.0)
    ours_stealth = finish_rows(ours, theirs_prompts, seq_len, device,
                               temp_stealth)
    ours_rows = ours_rows[:len(cloud_rows)]
    ours_stealth = ours_stealth[:len(cloud_rows)]

    gru = load_refined_gru(device, human_train)
    curv_scorer = FastDetectGPTCurvature(observer=gru)
    marg = byte_marginal(human_train)
    ds_h = d_scores(curv_scorer, human_test)
    delta_h = perturbation_delta(curv_scorer, human_test, marg)

    arms = [("CLOUD({})".format(_CLOUD_MODEL), cloud_rows),
            ("{} T=1.0".format(local_name), ours_rows),
            ("{} T=0.7".format(local_name), ours_stealth)]
    ds_ref = d_scores(curv_scorer, cloud_rows)
    orient = -1.0 if auroc(ds_ref, ds_h) >= 0.5 else 1.0
    print("detector orientation: machine scores d * {:g}".format(orient))
    s_h = [orient * v for v in ds_h]
    import torch as _t
    thr_fpr10 = _t.quantile(_t.tensor(s_h), 0.9).item()

    print("-" * 78)
    for arm, machine in arms:
        ds_m = d_scores(curv_scorer, machine)
        s_m = [orient * v for v in ds_m]
        pct_fpr = 100.0 * sum(1 for s in s_m if s >= thr_fpr10) / len(s_m)
        pool = sorted(s_h + s_m)
        med = pool[len(pool) // 2]
        pct_med = 100.0 * sum(1 for s in s_m if s >= med) / len(s_m)
        auc = auroc(ds_m, ds_h) if orient < 0 else 1.0 - auroc(ds_m, ds_h)
        delta_m = perturbation_delta(curv_scorer, machine, marg)
        auc_p = auroc(delta_m, delta_h) if orient < 0 else \
            1.0 - auroc(delta_m, delta_h)
        preview = "".join(
            chr(b) for b in machine[0, :70].tolist()).replace("\n", " ")
        print("  arm={:20s} mean d {:+9.4f} (human {:+9.4f})  AUROC {:.4f} "
              "| AI DETECTED: {:.1f} percent @FPR10, {:.1f} percent at "
              "median | perturb {:.4f}".format(
                  arm, sum(ds_m) / len(ds_m),
                  sum(ds_h) / len(ds_h), auc, pct_fpr, pct_med, auc_p))
        print("     preview: {!r}".format(preview))

    print("-" * 78)
    print("Note: detection percentages are the surrogate detector's share")
    print("of rows flagged as machine text (FPR10 = human 90th-percentile).")
    return True


if __name__ == "__main__":
    main()
