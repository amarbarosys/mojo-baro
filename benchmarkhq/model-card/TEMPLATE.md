# Model Card Template (amarbaro)

Use with `amarbaro-card` style.

## Files
- `card.html` - visual card (dark amarbaro style)
- `facts.tsv` - field/value/source/status (MEASURED|CLAIMED|MISSING)
- `render.sh` - optional render command

## Rules
- Every number has source + status.
- Missing values stay `MISSING`, never guessed.
- Include: model id, quant, engine/commit, adapter, context, parity gate, tok/s receipt, benchmark scores, known limits.
- Render with:
```bash
amarbaro-card render benchmarkhq/model-card/card.html
```
