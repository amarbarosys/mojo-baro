# Metis tokenizer v3: report (lane-tokv3, 2026-11-20)

**Result.** The tokenizer for the next from-zero run is a byte-level BPE with **8,192 ids**, the Qwen pre-tokenizer
(llama.cpp pre-type `qwen2`, single digits), no normalizer, trained in Mojo on a 593.5 MB sample of all eight text sources.
It passes 7 of 7 gates (HF ids, byte-exact round trip, llama.cpp ids, the spark engine's ids, the chat template, a mutant
that must fail). A larger vocabulary does not pay: 16,384 ids save 8.2% of the tokens and cost 12.9% more time per update.

Against the tokenizers in use, on text no tokenizer saw:

| tokenizer (V 8192) | wiki | brain | tx | mm | gsmt | tools | code | papers | reference corpus |
|---|---|---|---|---|---|---|---|---|---|
| tokq (cut from Qwen3, the 400M round) | 3.463 | 2.420 | 2.435 | 2.755 | 2.972 | 2.525 | 1.958 | 2.065 | 1925.1M tokens |
| tokq2 (first own BPE, 60 MB) | 3.448 | 3.056 | 3.000 | 3.112 | 3.814 | 3.495 | 2.170 | 2.319 | 1907.7M |
| **tokv3** | **3.499** | **3.158** | **2.981** | **3.129** | **3.822** | **3.430** | **2.237** | **2.641** | **1880.0M** |

Bytes per token on the held-out tail of each source. Reference corpus = every source once (6.50 GB). tokv3 against tokq:
2.3% fewer tokens for the corpus, 25% more text per token on our own sources (mean of the seven non-wiki columns, 2.447
to 3.057). Against tokq2: 1.5% fewer tokens. tokq2's `tools` column is higher because its sample held every tool row four times.

**What this report does not show:** model quality. The lane ran no training, by rule. Every choice below is a token count
or a step time. The check that would overturn it is a bits-per-byte A/B at equal GPU time (last section).

Files: `.work/tokv3/tokenizer.json` (sha256 `617993800f0bf982`), `q.vocab`, `gate.txt`, `inventory.tsv` in the main
checkout. Rebuild and gate: `miniagi/latent/tokv3-train.sh OUT_DIR` (CPU, 2 min 56 s measured). Ids keep the bpeq layout:
bytes 0 to 255, 7,911 learned tokens in merge order, the 9 specials at 8167 to 8175, 16 reserved to 8191. Trainer builds,
checkpoints, `gguf_qwen3` and `metis-train.sh` take it with `VOCAB=.work/tokv3/q.vocab` and a re-encoded corpus.

## Sources

| source | bytes | lines | held out | what it is |
|---|---|---|---|---|
| wiki | 6,000,006,488 | 15,811,881 | 1,999,635 | `.work/corpus/wiki6g.txt`, enwiki prose |
| mm | 344,427,708 | 6,888,401 | 1,999,922 | `.work/cotc/metamath.txt`, all of MetaMathQA (the mix used its first 40 MB) |
| brain | 59,280,604 | 1,123,524 | 1,999,970 | `.work/proto/parts/brain.txt`, Brain md, redacted |
| code | 49,074,773 | 1,166,857 | 1,999,944 | 6,681 tracked mojo/sh/md/py/rs/toml/fish files of our repos and iTools, one copy per content (new) |
| tx | 19,619,321 | 264,463 | 1,999,999 | `.work/proto/parts/tx.txt`, transcripts, redacted |
| gsmt | 10,975,914 | 362,330 | 1,999,963 | `.work/cotc/gsmtool_train.txt`, GSM8K tool rows |
| papers | 10,158,907 | 152,212 | 1,999,968 | `~/PaperBrain/papers/*.md`, 719 files (new) |
| tools | 3,594,510 | 71,042 | 449,779 | `.work/tooldata/{js,brain,web,calc}.train.jsonl` through `cotfmt toolj`, each row once |
| bench | score only | | 2,189,877 | LAMBADA, ARC, PIQA eval text: never in a sample |
| graphs | score only | | 1,999,984 | tail of `roadNet-CA.edges`: digits and tabs, 1.000 bytes per token with single digits |

Held-out = the last 2 MB of a source, from its first line start; `bpeq prep` never reads it. Two deviations from "last 2 MB":
`tools` is 3.6 MB in all, so its held-out text is the generator's own held-out subjects (`*.heldout.jsonl`), which share
no subject with a train row; `bench` and `graphs` are scored whole and trained on never.

The other inputs the brief names are copies of these: `.work/corpus/brain.txt` (55.7 MB, an older export of the same
notes), `.work/proto2/parts/*` (60 MB of wiki, 40 MB of mm, the tool rows four times), `~/Models/datasets/cot` and `gsm8k`
(the raw files behind mm and gsmt). Proposed and taken: code and papers. The code source first held 11,614 files, 73.7 MB:
twin repos gave the same file twice and 29% duplicate lines; one copy per content md5 left 49.1 MB. Code and papers follow
live trees, so `inventory.tsv` carries a sha256 prefix per source and the `c/src` folder of a build is its snapshot.

## 1. Vocabulary size: 8,192

Cost = tokens for the reference corpus x time per update of 16,384 ids. Prediction and rule were frozen in
`docs/plans/2026-11-20-tokv3-prereg.md` (33e2c6e) before the first timed run.

| V | tokens | params | ms per update, S2048 (mean of 8 starts, sd) | step ratio | predicted | cost vs 8192 | S4096 ms (2 starts) |
|---|---|---|---|---|---|---|---|
| 8192 | 1880.0M | 72.63M | 170.2 (4.8) | 1.000 | | **1.000** | 200.4 |
| 12288 | 1783.2M (0.949) | 76.83M | 184.5 (6.1) | 1.084 | 1.04 to 1.07, MISS | 1.028 | 207.4 |
| 16384 | 1725.9M (0.918) | 81.02M | 192.1 (6.1) | 1.129 | 1.08 to 1.13, met | 1.036 | 213.1 |
| 24576 | 1659.6M (0.883) | 89.41M | 207.1 (14.1) | 1.217 | 1.17 to 1.26, met | 1.074 | 234.9 |

Every larger size costs more than it saves. The head GEMM, the loss and the embedding backward grow with V; the tokens
fall more slowly. 8192 has the lowest cost, and the frozen rule gives a tie to the smaller size anyway.

The timing was harder than planned, and three things are stated plainly:

- **Run 1 is void.** Same-arm repeats differed by 3 to 21% (16384 read 197.4 and 162.6 ms). Receipt kept:
  `tokv3-receipts/steptime-run1-disturbed.tsv`. Runs 2 and 3 interleave the sizes over 4 rounds each, flip the order
  every round, and read clock and power from the card per arm (run 3: 2402 to 2476 MHz, mclk 1249, 222 to 251 W).
- **The predicted repeat spread (under 1.5%) is a MISS.** A process start draws its own speed: 24576 read 182.9 and
  186.3 ms in two starts and 208 to 217 ms in eight others at equal clocks. The sd per size is 2.8 to 6.8%. The standard
  error of the 8192 to 12288 difference is about 2.7 ms against a difference of 14.3 ms.
- **Absolute times are not the long-run STEADY.** 60-update arms read 170 ms where the long-run receipt of the same
  build line is 147.8 ms. A control in the same job shows it is the box, not the lane's builds: main's own `q2048r` read
  164.1 and 171.2 ms (`steptime-control.txt`). Ratios between arms of one job stand; the absolute level does not.
  UNVERIFIED: why a 60-update arm is 12 to 16% slower than a long run. LACT profile Training-Metis, never changed.

Rare tokens point the same way (`coverage.txt`): at 1.5B training tokens, 5.0% of the 8192 vocabulary would be used
fewer than 10,000 times; 18.8% at 16384; 43.4% at 24576.

Tokenizers of the three other sizes are merge prefixes of one training and sit beside the chosen one
(`.work/tokv3/tokenizer-{12288,16384,24576}.json`); the 16384 one also passed the gate, 7 of 7 (`tokv3-receipts/gate-16384.txt`).

## 2. Pre-tokenizer: keep Qwen (`qwen2`), which already splits single digits

The brief set "keep the Qwen3 regex" against "single digits for math". They are the same thing: the Qwen regex holds
`\p{N}` alone, one digit per piece. The real alternative is to group digits, and it is cheaper in tokens:

| pre-tokenizer (a llama.cpp pre-type each, V 8192, 60 MB sample) | wiki | code | mm | graphs | reference corpus |
|---|---|---|---|---|---|
| qwen2: single digits (chosen) | 3.481 | 2.252 | 3.130 | 1.000 | 1888.5M |
| llama3: digit groups of 1 to 3, left to right | 3.598 | 2.455 | 3.307 | 1.626 | 1824.6M (-3.4%) |
| gpt-2: whole digit runs, no newline rule | 3.666 | 2.424 | 3.401 | 1.853 | 1792.1M (-5.1%) |
| refact / starcoder (the code-model pre-types) | 3.451 | 2.192 | 3.062 | 1.000 | 1908.3M (+1.0%) |
| deepseek-coder | 3.441 | 2.184 | 3.068 | 1.000 | 1913.7M (+1.3%) |

Single-digit tokens are 8.2% of the wiki ids and 26.9% of the code ids, so they cost 3.4% of the corpus against llama3.
I kept them: Metis copies numbers into tool calls and reads results back, and left-to-right 3-digit groups are the form
that gave stereotyped arithmetic errors in Singh and Strouse (arXiv 2402.14903). This is a judgment from a paper, not a
measurement here. The "code-aware" pre-types of llama.cpp are worse than Qwen on our code, so no code-specific split.
Changing the pre-type later is one word in `tokv3-sweep.sh`; `gguf_qwen3.mojo` writes `qwen2` as a literal.

## 3. Sample: 70% wiki, 600 MB, one copy of prose and code lines

Wiki share (60 MB samples, V 8192; "own" = mean bytes per token over the seven non-wiki sources):

| wiki share | 0.30 | 0.50 | 0.70 | 0.86 | 0.95 |
|---|---|---|---|---|---|
| reference corpus tokens | 1967.4M | 1920.3M | 1888.5M | 1877.3M | 1871.0M |
| own | 3.168 | 3.137 | 3.074 | 3.016 | 2.959 |

From 0.95 down to 0.70 the corpus costs 0.9% more tokens and our own text gains 3.9%. From 0.70 down to 0.50 it costs
1.7% for 2.0%. 0.70 is the knee, the value tokq2 used; it is now measured. The other sources share the remaining 30% by
min(size, 60 MB), so MetaMath (344 MB) does not take two thirds of it.

Sample size at 0.70: 60 MB 1888.5M, 200 MB 1882.9M, 600 MB 1880.0M. The gain is 0.4% and flattening; 600 MB trains in
under 2 minutes, so the build uses it.

Dedupe (V 8192, 60 MB): line dedupe of everything costs the row-template sources, where a repeated line is the row
format that every training row and every prompt carries.

| policy | gsmt | tools | mm | reference corpus |
|---|---|---|---|---|
| no dedupe | 3.817 | 3.542 | 3.128 | 1889.9M |
| dedupe every line of 32 bytes or more | 3.621 | 3.248 | 3.094 | 1888.2M |
| dedupe prose and code, keep mm / gsmt / tools whole (chosen) | 3.820 | 3.539 | 3.130 | 1888.5M |

In the final sample the dedupe removed 9.5 MB: 4.7 MB of code, 3.0 MB of Brain notes, 0.8 MB each of wiki and transcripts.

NFC: the shipped file has **no normalizer**. llama.cpp, the spark engine and bpeq never normalize, so a tokenizer.json that
says NFC describes a tokenizer nobody serves. The held-out code tail holds 10 lines that are not NFC (946 bytes); with
the Qwen `NFC` entry HF would encode them differently from all three engines. The gate holds this both ways: HF equals
bpeq on a probe with decomposed accents, and the same file with an NFC normalizer must differ. The training sample is
NFC by construction: `bpeq prep` drops every line with a code point that can break NFC (289 ranges generated from Python
`unicodedata` 16.0.0, checked against the oracle by the gate) or with malformed UTF-8: 0.47 MB of 603 MB. The filter is
conservative: it also drops NFC text in scripts that use combining marks (0.09% of the wiki bytes).

## 4. BPE, Unigram, merges across spaces

HF tokenizers as the oracle (`tokv3-alt.sh`, V 8192; the two BPE arms on the same 20 MB taken by stride from the 60 MB
sample, Unigram on all 60 MB):

| algorithm | wiki | brain | tx | mm | gsmt | tools | code | papers | reference corpus |
|---|---|---|---|---|---|---|---|---|---|
| BPE, Qwen pre-tokenizer (HF trainer, control) | 3.479 | 3.129 | 2.983 | 3.123 | 3.801 | 3.496 | 2.254 | 2.649 | 1890.0M |
| Unigram, Metaspace | 3.534 | 2.367 | 2.817 | 3.338 | 3.863 | 3.793 | 2.240 | 2.586 | 1862.5M (-1.5%) |
| BPE across spaces (`superbpe` pre-type, one stage) | 3.875 | 3.224 | 3.215 | 4.081 | 5.426 | 4.756 | 2.553 | 2.941 | **1682.6M (-11.0%)** |

- The HF control lands on the Mojo trainer's numbers (wiki 3.479 against 3.481): two trainers, one answer.
- **Unigram: rejected.** 1.5% fewer tokens, 24% worse on Brain notes, and it cannot pass the gates: no byte-exact
  round trip and no llama.cpp path with our byte-level specials.
- **Merges across spaces: the largest lever found, not shipped.** 11.0% fewer tokens at the same V and the same step
  time; at 16,384 the wiki column gains 16.8% over its control. It bundles two changes: tokens that bridge spaces and
  digit groups of three from the right (the form Singh and Strouse found best). SuperBPE (arXiv 2503.13423) reports
  +4.0% on 30 tasks with it, at 8B parameters and a 200k vocabulary. Nothing is known at 73M and 8k, where every bridge
  token takes a slot from a subword, and this lane may not train. The plumbing is closer than expected: the Mojo
  `tokenizers` runtime already encodes the oracle's file to the same count as HF (wiki 515,999 ids), llama.cpp has the
  `superbpe` pre-type, and `serve/tokenizer.mojo` names it. Missing: a sequence-level trainer stage in `bpeq` (the word
  table of today does not scale to line-long pieces), the pre-type as a parameter of `gguf_qwen3`, and the A/B. The
  oracle's file is at `.work/tokv3/alt/xword-8192-hf-oracle.json` (20 MB sample, HF id layout, not gated).

An earlier run of this table trained both BPE arms on wiki only (the first 20 MB of a sample that is written source by
source). The pair was comparable, the rows were not; receipt `alt-run1-wiki-head.tsv`, script fixed to take by stride.

## Gates

`miniagi/latent/tokv3-gate.sh .work/tokv3/final8 C_DIR`, inside `tokv3-train.sh` (`tokv3-receipts/gate-final-8192.txt`):

```
PASS nfc table == unicodedata oracle
PASS hf parity + byte-exact round trip on 11 files
PASS nfc-rev: HF with an NFC normalizer differs on the probe, the shipped file (normalizer null) does not
PASS llama.cpp parity on 11 files (llama-tokenize whole file == bpeq line by line, vocab 8192, pre-type qwen2)
PASS spark parity on 11 files (serve/tokenizer.mojo on the GGUF == bpeq)
PASS template parity 2/2 rows (cotfmt toolj == llama-server metis.jinja)
PASS mutant: swapped merges 0 and 300 fail hf parity on 9 and llama parity on 9 of 11 files
PASS tokv3-gate: 7 of 7 checks, V 8192
```

The 11 files are the ten held-out tails (4.06M ids on the eight trained sources) and a probe with decomposed accents,
CRLF, tabs, specials and a joined emoji. llama.cpp and spark read a tiny qwen3 GGUF (D256, one layer, zero weights) that
`gguf_qwen3` writes with this vocabulary. llama-tokenize needs `--no-escape`: its default turns a literal `\n` in the text
into a newline. The spark check is an addition to the brief: spark serves Metis by default since today. The mutant leaves
2 of 11 files with equal ids and fails both parity checks on the other 9. Real
tokenizers, real llama.cpp and spark binaries; no stub.

Merge-gate lines: `tools/ci-checks.sh` on the lane tree: 1 check failed, and it is main's own (`docs/phone-adreno.md`
references a `docs/DEVICES.md` that does not exist; the lane touches neither); every other check OK. `bench/preflight.sh` and `run-tests.sh` not run: the lane changes no kernel, engine or serve
file (`git diff --stat main` is `miniagi/latent/` and `docs/` only). The merge needs `bench/preflight.sh` on the lane tree first.

## Cost

GPU: 18 minutes in 4 jobs (run 1 void 218 s, run 2 24 arms about 460 s, control 6 arms about 110 s, run 3 16 arms about
295 s; 58 process starts of 60 updates). CPU: about 60 minutes of wall time, an estimate from the logs (8 probe builds,
about 35 tokenizer trainings over two source snapshots, 3 oracle runs, 5 gate runs); the final build alone is 2 min 56 s.

Code: `bpeq.mojo` 377 to 511 lines (ids up to 65,536, one training for a list of sizes, `prep`, `count`); new
`nfc_table.mojo` (generated), `tokv3-corpus.sh`, `tokv3-sweep.sh`, `tokv3-gate.sh`, `tokv3-train.sh`, `tokv3-steptime.sh`,
`tokv3-alt.sh`. `bpeq train` to V 24576 on 593 MB: under 2 minutes. `bpeq-train.sh` (tokq2) still works and is now
superseded; delete it at the merge if tokq2 is retired.

Mistakes, all in `docs/rules.md`: a guessed `gpu-wait --title` (one queue place lost), a UTF-8 check that skipped lines
without a byte of 0xCC or more (two samples stopped the trainer), a pipefail exit that ended the gate silently, the
wiki-only oracle arms above, a line count typed into a commit body before `wc`.

## What would overturn this

1. **Bits per byte at equal GPU time.** Token counts and step times say 8192 and plain BPE. A model can still learn more
   per second from another tokenizer. The decisive run: same recipe, same GPU minutes, `test_bpb` on the same held-out
   bytes, arms tokv3-8192, tokv3-16384 and the cross-space file. The 16384 file is gated and ready.
2. **A quiet box.** If long-run STEADY ratios between sizes differ from the 60-update ratios above (1.084, 1.129, 1.217),
   the cost column moves: 12288 breaks even at a ratio of 1.054.
3. **Digit groups.** llama3 digits are 3.4% of the corpus. If the calc-tool gate holds with them, they are free tokens.
