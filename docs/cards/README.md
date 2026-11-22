# Cards

- `metis-model-card/`: model card of Metis x4096 (2026-11-21 checkpoint). **Every new Metis version gets one:**
  `amarbaro-card new model-card docs/cards/metis-<version>/`, fill it from a `metis-facts.tsv` (field, value, source,
  MEASURED|CLAIMED|MISSING) beside the card, `amarbaro-card render`. Missing values stay marked missing.
- `metis-p1a8-card/`: **Metis x4096-p1-a8 (2026-11-22), current best**: bpb 1.2335, toolgate 56/56, dev 16/16, app finals 7/8; weights ~/Models/metis/metis-73m-p1a8.
- `metis-p1-card/`: Metis x4096-p1 (2026-11-22, +1.1B tokens): bpb 1.2330, toolgate 55/56, app finals 7/8.
- `metis-sleep/`: sleep process card (big-report preset).
