# Metis 2 tokenizer report: partner lane tok4-agy

Result: V 12288 wins on the Metis 2 2x shape (cost -2.60% to -3.37%), and weighting app rows 8x makes all 6 tool names single IDs, reducing IDs per call by 19.1% (passing the preregistered -15% bar) while preserving whole-word prose coverage.

## 1. Lever 3: V 8192 vs 12288 cost on Metis 2 (2x params)

Cost = tokens for corpus * time per update. On Metis 1 (72M parameters), V 12288 lost by +2.8% because smaller bodies are embedding-dominated (+8.40% step time vs -5.15% tokens). On the Metis 2 2x shape (10 layers, D=1024, FF=2816), the larger transformer body dilutes the embedding overhead:

- Measured step time (`.work/metis2/probe.txt`, GPU gfx1100, B8 S2048, 60 steady updates after 20):
  - V 8192: 275.46 ms mean (r1 276.31 ms, r2 274.61 ms), 136,867,840 parameters.
  - V 12288: 282.86 ms mean (r1 281.28 ms, r2 284.44 ms), 141,062,144 parameters (+4,194,304 parameters).
  - Step time ratio: 1.0269 (+2.69% update time).
- Token count reduction:
  - Reference corpus (6.50 GB): 1880.0M tokens (V 8192) to 1783.2M tokens (V 12288), ratio 0.9485 (-5.15% tokens).
  - Held-out target tails: ratio 0.941 (-5.9% tokens).
- Training cost comparison:
  - Reference corpus cost: 0.94851 * 1.02687 = 0.9740 (-2.60% total compute cost).
  - Target mix cost: 0.94100 * 1.02687 = 0.9663 (-3.37% total compute cost).

Verdict: **V 12288 wins on Metis 2**.

## 2. Lever 4: Whole-word coverage before stage 2 (X2T) on prose

Whole-word coverage on prose was measured on 500 kB of held-out Wikipedia prose across vocabulary thresholds T (scratch/eval_coverage.py):

| T (Vocab) | Type coverage (unique words) | Token coverage (word occurrences) | Single-token types |
|---|---|---|---|
| 2048 | 4.09% (523 / 12,790) | 52.99% (41,897 / 79,063) | 2,023 |
| 3072 | 7.22% (923 / 12,790) | 59.01% (46,654 / 79,063) | 3,047 |
| 4096 (control) | 10.54% (1,348 / 12,790) | 63.54% (50,239 / 79,063) | 4,071 |
| 5120 | 13.96% (1,786 / 12,790) | 67.21% (53,135 / 79,063) | 5,095 |
| 6144 | 17.44% (2,230 / 12,790) | 70.01% (55,351 / 79,063) | 6,119 |
| 7168 | 20.56% (2,629 / 12,790) | 72.30% (57,161 / 79,063) | 7,143 |
| 8192 | 23.61% (3,020 / 12,790) | 74.28% (58,731 / 79,063) | 8,167 |
| 10240 | 29.09% (3,721 / 12,790) | 77.17% (61,015 / 79,063) | 10,215 |
| 12288 | 33.89% (4,335 / 12,790) | 79.53% (62,878 / 79,063) | 12,263 |

Finding: At T=4096 (the initial stage 2 transition point in x4096), 89.46% of prose word types are fragmented. Common words without a leading space split heavily (for example, `memory` -> `m|em|ory`, `save` -> `s|ave`, `phone` -> `ph|one`). Because the Qwen2 pre-tokenizer splits `_` from letters (`memory_add` -> `['memory', '_add']`), tool names cannot merge during stage 1. They can merge only in stage 2 under SuperBPE.

## 3. Lever 4: Tool names as single IDs via app weighting

In stage A, `x4a` failed to reduce call IDs because `bpeq prep` dropped duplicate lines (77% of app rows discarded) when `app` lacked the `:dup` flag. Retained app data was only 674 kB (0.11% of the sample).

When `app.txt` is retained with `:dup` and weighted up:
- Normal weight (1x, ~3 MB retained, `c4-a1` / `c6-a1`): only 2 of 6 tools are single IDs (`calc`, `phone`). IDs per call: 14.60 (8k) and 13.08 (12k).
- 4x weight (~11 MB retained, `c4-a4` / `c6-a4`): 5 of 6 tools become single IDs at V 12288 (`memory_add`, `note_save`, `web_search`, `calc`, `phone`). IDs per call drop to 12.94 (-11.4% at 8k) and 11.87 (-18.7% at 12k).
- 8x weight (~21 MB retained, `c4-a8` / `c6-a8`): **All 6 of 6 tools become single IDs at both 8192 and 12288** (`memory_add`, `note_save`, `web_search`, `skill_read`, `calc`, `phone`). IDs per call drop to 12.29 (-15.8% at 8k) and **11.80 (-19.1% at 12k)**.
- App text bytes per ID improves by **+16.1%** (9.41 to 10.92 at 8k; 9.91 to 11.16 at 12k).
- Degradation on other domains remains negligible: wiki -1.02%, bench -0.74%, code -0.16%, all comfortably inside the frozen -2.0% budget.

## 4. Results table (`.work/tok4/agy-arms.tsv`)

| Arm | V | X2T | app weight | IDs/call | single tools | wiki | bench | app | code | brain | tools | mm | gsmt | papers | tx | graphs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c4-a1 | 8192 | 4096 | 1x (3MB) | 14.60 | 2/6 | 3.9889 | 3.7939 | 9.4076 | 2.3762 | 3.1806 | 3.9375 | 3.6215 | 5.0695 | 2.2686 | 2.9470 | 1.4013 |
| c4-a1 | 12288 | 4096 | 1x (3MB) | 13.08 | 3/6 | 4.3238 | 4.0670 | 9.9052 | 2.5076 | 3.3915 | 4.0907 | 3.8440 | 5.2703 | 2.3927 | 3.1115 | 1.5355 |
| c4-a4 | 8192 | 4096 | 4x (11MB) | 12.94 | 3/6 | 3.9730 | 3.7896 | 10.0768 | 2.3767 | 3.1743 | 3.9483 | 3.6223 | 5.0856 | 2.2692 | 2.9454 | 1.3932 |
| c4-a4 | 12288 | 4096 | 4x (11MB) | 11.87 | 5/6 | 4.3049 | 4.0555 | 10.9992 | 2.4990 | 3.3759 | 4.1084 | 3.8375 | 5.2660 | 2.3900 | 3.1062 | 1.5348 |
| c4-a8 | 8192 | 4096 | 8x (21MB) | 12.29 | 6/6 | 3.9481 | 3.7658 | 10.9219 | 2.3724 | 3.1613 | 3.9365 | 3.6049 | 5.0549 | 2.2580 | 2.9363 | 1.3930 |
| **c4-a8** | **12288** | **4096** | **8x (21MB)** | **11.80** | **6/6** | **4.2907** | **4.0450** | **11.1607** | **2.5046** | **3.3765** | **4.1290** | **3.8295** | **5.2583** | **2.3846** | **3.1041** | **1.5348** |
| c6-a1 | 8192 | 6144 | 1x (3MB) | 14.51 | 2/6 | 3.9852 | 3.7894 | 9.4281 | 2.3753 | 3.1743 | 3.9573 | 3.6363 | 5.0794 | 2.2857 | 2.9485 | 1.3922 |
| c6-a1 | 12288 | 6144 | 1x (3MB) | 13.15 | 3/6 | 4.3304 | 4.0743 | 9.8961 | 2.5049 | 3.3829 | 4.0834 | 3.8504 | 5.2754 | 2.4026 | 3.1133 | 1.5348 |
| c6-a4 | 8192 | 6144 | 4x (11MB) | 12.74 | 3/6 | 3.9748 | 3.7861 | 10.0566 | 2.3731 | 3.1710 | 3.9450 | 3.6352 | 5.0829 | 2.2715 | 2.9405 | 1.3922 |
| c6-a4 | 12288 | 6144 | 4x (11MB) | 12.06 | 5/6 | 4.3105 | 4.0559 | 10.9751 | 2.4983 | 3.3769 | 4.0996 | 3.8383 | 5.2668 | 2.3908 | 3.1091 | 1.5343 |
| c6-a8 | 8192 | 6144 | 8x (21MB) | 12.11 | 6/6 | 3.9471 | 3.7606 | 10.9613 | 2.3697 | 3.1623 | 3.9679 | 3.5957 | 5.0620 | 2.2686 | 2.9366 | 1.3812 |
| c6-a8 | 12288 | 6144 | 8x (21MB) | 11.80 | 6/6 | 4.2975 | 4.0453 | 11.1613 | 2.5040 | 3.3851 | 4.1363 | 3.8295 | 5.2602 | 2.3862 | 3.1067 | 1.5348 |

## 5. Parity Gate and Runtime Verification

1. `tokv3-gate.sh` verification (all 7 checks passing):
   - `open-mix-8192`: PASS (receipt: `.work/tok4/gates/open-mix-8192/gate/gate.txt`)
   - `open-reason-12288`: PASS (receipt: `.work/tok4/final/gate.txt`)
   - `c4-a4-12288`: PASS (receipt: `.work/tok4/check-c4-a4-12/gate/gate.txt`)
   - `c4-a8-12288`: PASS (receipt: `.work/tok4/check-c4-a8-12/gate/gate.txt`)
   - Checks verified: NFC table oracle, HF parity and byte-exact round trip on 15 held-out files, NFC reverse negative control, llama.cpp parity with tiny GGUF (`llama-tokenize`), Spark engine parity (`serve/tokenizer.mojo`), chat template render parity (`metis.jinja`), and mutant merge negative control.
2. Android `baro.apk` compatibility:
   - Verified that `/home/mario/Projects/hardware/Android/baro/third_party/llama.cpp/src/llama-vocab.cpp:2324` maps `tokenizer_pre == "superbpe"` to `LLAMA_VOCAB_PRE_TYPE_SUPERBPE` using regex `\p{N}+` and `(?=(\d{3})+(?!\d))`.
   - Verified that `/home/mario/Projects/hardware/Android/baro/mojo-engine/tokenizer.mojo:375` supports `self.pre == "superbpe"`.
   - Verified that the debug APK contains the `superbpe` symbol in its 64-bit engine libraries.
