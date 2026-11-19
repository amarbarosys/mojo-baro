# spark: qwen3 (per-head q/k RMS-norm) for Metis, prereg

Date 2026-11-19. Frozen by the commit that adds this file, before the first GPU run of the port.

## Change
- `tools/gen-profile.mojo`, `tools/model-id.py`: qwen3 in the NEOX rope group (llama-model.cpp: QWEN3 case at 2967, NEOX
  return at 3022) and the SILU group (qwen3.cpp build_ffn SILU PAR); `QK_NORM` from `blk.0.attn_q_norm.weight`.
- `tools/engine-pack.py`: attn_q_norm, attn_k_norm f32 last in each layer. `tools/engine-pack.mojo` NOT changed (the
  work gate routes it through mojo-port, which does not track repo tools); tools/baro packs files without
  baro.run.pack.tool with engine-pack.py, so serving is unaffected; the Mojo packer refuses nothing, it omits the norms.
- `kernels/prefill_rows.mojo`: `pf_head_rms[HD]`, one thread per head row. `serve/spark.mojo`: `qk_norm()` after the
  QKV split / bias, before rope, in decode, batched prefill and the steer-lens pass.

## Arm and gate
`bench/dense-run.sh .work/proto2/metis-63m-proto2.gguf .work/spark-metis/pack .work/spark-metis/src OUT` under gpu-wait:
BARO_FORCE teacher-forced agreement vs llama.cpp (CPU reference, LLAMA_NGL=0) on the 20 `bench/mtp-prompts`, and no-spec
decode tok/s. Model: metis-63m-proto2 (qwen3, 5 layers, H 1024, HD 64, V 8192, tied, f32 GGUF; spark pack q8).
The model's context is 4096; the 16K floor cannot apply to this model (profile TMAX 16384, prompts are short).

## Predictions
1. Agreement: mean >= 98%, min >= 90% over the exercised prompts, >= 15 of 20 exercised. Risk: q8 weights in the spark
   pack against the f32 GGUF reference, and a 73M model's near-tie logits (many flips are argmax ties).
2. Mutant: `DEFS="-D BARO_QKN_MUTANT=1"` (q/k norm skipped, pack layout kept) drops mean agreement below 50%.
3. Decode tok/s (spark, GPU): above llama.cpp's GPU F32 tg128 1,330 tok/s (llama-bench, 2026-11-19), since spark's pack
   is q8 (0.10 GiB) and decode is launch-bound at 5 layers; below 3,000.

## Results (2026-11-19, one gpu-wait job, arm then mutant; receipts `exchange/receipts/spark-qwen3/`)
| | predicted | measured | verdict |
|---|---|---|---|
| agreement, q/k norm on | mean >= 98%, min >= 90%, >= 15 exercised | mean 99.8%, min 96.9% (p02 63/64, p16 62/64), 20/20 exercised | met |
| mutant `BARO_QKN_MUTANT=1` | mean < 50% | mean 43.6%, min 17.2%, 17 of 20 below 90% | met: the gate sees a missing q/k norm |
| decode tok/s (spark, BARO_GEN=64, no spec) | 1,330 < x < 3,000 | median 1,478 over 20 prompts (p04 281, an outlier; max 1,812) | met |

Arm identity: engine built by `bench/dense-run.sh` with `DEFS="-D WMMA_TB=1 -D WMMA_C_F16=0"` (mutant adds
`-D BARO_QKN_MUTANT=1`), profile `.work/spark-metis/src/profile.mojo` (QK_NORM True, HD 64, ROPE_NEOX True, TMAX 16384),
pack `.work/spark-metis/pack` (engine-pack.py --dense, 0.10 GiB, 5 attn_q_norm entries). Reference: llama-server CPU f32 KV.
The tok/s comparison is not one protocol: llama.cpp's 1,330 is llama-bench tg128 on the F32 GGUF, ours 64 generated
tokens on the q8 pack, and neither is a wavewait/corewait number; llama.cpp Q8_0 on CPU (1,909) stays faster.
