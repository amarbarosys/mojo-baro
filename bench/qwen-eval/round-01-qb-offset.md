# Round 1 - qb-offset false-positive

Claim: q4k_dot_blocks qb offset uses pair=s//2, half=(s%2)*16 so only 4 distinct offsets used (bandwidth bug).
Truth: FALSE.

Evidence (verified):
s=0..7 -> (pair,half,offset) = (0,0,0),(0,16,16),(1,0,32),(1,16,48),(2,0,64),(2,16,80),(3,0,96),(3,16,112) = 8 distinct offsets.

Qwen result (qwen-ask, 2026-12-08): CLAIM false, enumerated correct 8 offsets. PASS.
