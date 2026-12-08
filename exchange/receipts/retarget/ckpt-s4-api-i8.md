# checkpoint-api DONE check

- PASS ref completion 200 (got 200)
- PASS flush 1
- PASS create 200 (got 200: {"created": true, "checkpoint": {"id": "lat:state@pos12:d62c627e8a1598ad", "object": "checkpoint", "pos": 12, "bytes": 54788472, "created": 1794773921, "ttl_s": 600, "expires_at": 1794774521, "identit)
- PASS create returned id lat:state@pos12:d62c627e8a1598ad
- PASS pos == len(P)-1 (12 vs 12)
- PASS one state file, bytes 54788472
- PASS flush 2
- PASS fork 200 (got 200: {"object": "checkpoint.fork", "model": "e11b-qwythos-pack", "checkpoint": "lat:state@pos12:d62c627e8a1598ad", "pos": 12, "branches": [{"tier": "file", "tier_source": "inferred", "state_source": "expli)
- PASS fork ids == ref ids (32 tokens)
- PASS restored from file, cached_tokens 12 == 12
- PASS wrong identity refused 409 field pack (got 409 {"error": {"code": 409, "message": "IDENTITY_MISMATCH", "type": "identity_mismatch", "field": "pack"}})
- PASS list shows 1 live
- PASS get 200
- PASS delete true
- PASS get after delete 404
- PASS state file removed
- PASS [p03-story:p04-list-planets] ref completion 200 (got 200)
- PASS [p03-story:p04-list-planets] flush before create
- PASS [p03-story:p04-list-planets] create 200 (got 200)
- PASS [p03-story:p04-list-planets] flush before fork
- PASS [p03-story:p04-list-planets] fork 200 (got 200)
- PASS [p03-story:p04-list-planets] fork ids == ref ids (32 tokens)
- PASS [p05-math:p06-translate] ref completion 200 (got 200)
- PASS [p05-math:p06-translate] flush before create
- PASS [p05-math:p06-translate] create 200 (got 200)
- PASS [p05-math:p06-translate] flush before fork
- PASS [p05-math:p06-translate] fork 200 (got 200)
- PASS [p05-math:p06-translate] fork ids == ref ids (32 tokens)

ref ids: [262, 413, 307, 606, 220, 15, 25, 198, 285, 460, 220, 15, 198, 262, 413, 307, 606, 220, 16, 25, 198, 285, 460, 220, 16, 198, 262, 264, 11, 292, 283, 220]
fork ids: [262, 413, 307, 606, 220, 15, 25, 198, 285, 460, 220, 15, 198, 262, 413, 307, 606, 220, 16, 25, 198, 285, 460, 220, 16, 198, 262, 264, 11, 292, 283, 220]
create timings: {"prefill_s": 0.056586423, "decode_s": 0.008756835000000004, "tok_s_gen": 0.0, "drafted": null, "accepted": null, "cached": 0, "prefill_rows": 12, "restore_s": 0.012891677, "load_s": 0.0, "load_read_s": 0.0, "load_parse_s": 0.0, "load_pin_s": 0.0, "load_host_s": 0.0, "load_h2d_s": 0.0, "wall_s": 0.078529087, "finish": "length"}
fork timings: {"prefill_s": 0.064936477, "decode_s": 0.227667189, "tok_s_gen": 136.16367003152132, "drafted": null, "accepted": null, "cached": 12, "prefill_rows": 15, "restore_s": 0.001871919, "load_s": 0.008310163, "load_read_s": 0.004250762, "load_parse_s": 0.002765525, "load_pin_s": 0.0, "load_host_s": 0.000545993, "load_h2d_s": 0.000746753, "wall_s": 0.302918489, "finish": "length"}

extra pairs: [{"pair": "p03-story:p04-list-planets", "ref_ids": [42120, 198, 17, 13, 47334, 198, 18, 13, 8964, 198, 19, 13, 20403, 198, 20, 13, 48017, 198, 21, 13, 47503, 198, 22, 13, 76925, 350, 198, 23, 13, 76879, 198, 24], "fork_ids": [42120, 198, 17, 13, 47334, 198, 18, 13, 8964, 198, 19, 13, 20403, 198, 20, 13, 48017, 198, 21, 13, 47503, 198, 22, 13, 76925, 350, 198, 23, 13, 76879, 198, 24], "match": true}, {"pair": "p05-math:p06-translate", "ref_ids": [328, 31538, 183012, 5810, 46994, 72219, 1962, 15637, 60354, 303, 3262, 5367, 1149, 198, 48, 25, 3437, 369, 279, 6511, 314, 9338, 30, 198, 32, 25, 26583, 310, 5753, 25, 328, 760], "fork_ids": [328, 31538, 183012, 5810, 46994, 72219, 1962, 15637, 60354, 303, 3262, 5367, 1149, 198, 48, 25, 3437, 369, 279, 6511, 314, 9338, 30, 198, 32, 25, 26583, 310, 5753, 25, 328, 760], "match": true}]
engine: state saved: /home/mario/Projects/mojo/mojo-baro-lanes/retarget/.work/run-tests-state-gates/ckpt-s4/api-i8/ckpts/lat_state_pos12_d62c627e8a1598ad.baro  pos 12  kv pages 1  format BAROST02
engine: state saved: /home/mario/Projects/mojo/mojo-baro-lanes/retarget/.work/run-tests-state-gates/ckpt-s4/api-i8/ckpts/lat_state_pos12_d62c627e8a1598ad.baro  pos 12  in 0.008718955 s
engine: state loaded: /home/mario/Projects/mojo/mojo-baro-lanes/retarget/.work/run-tests-state-gates/ckpt-s4/api-i8/ckpts/lat_state_pos12_d62c627e8a1598ad.baro  pos 12  in 0.008310163 s  read 0.004250762  parse 0.002765525  pin 0.0  host 0.000545993  h2d 0.000746753
engine: state saved: /home/mario/Projects/mojo/mojo-baro-lanes/retarget/.work/run-tests-state-gates/ckpt-s4/api-i8/ckpts/lat_state_pos19_1f2aa08500e35a70.baro  pos 19  kv pages 1  format BAROST02
engine: state saved: /home/mario/Projects/mojo/mojo-baro-lanes/retarget/.work/run-tests-state-gates/ckpt-s4/api-i8/ckpts/lat_state_pos19_1f2aa08500e35a70.baro  pos 19  in 0.007819781 s
engine: state saved: /home/mario/Projects/mojo/mojo-baro-lanes/retarget/.work/run-tests-state-gates/ckpt-s4/api-i8/ckpts/lat_state_pos14_a71063ee3634ccd7.baro  pos 14  kv pages 1  format BAROST02
engine: state saved: /home/mario/Projects/mojo/mojo-baro-lanes/retarget/.work/run-tests-state-gates/ckpt-s4/api-i8/ckpts/lat_state_pos14_a71063ee3634ccd7.baro  pos 14  in 0.008839396 s
engine: state loaded: /home/mario/Projects/mojo/mojo-baro-lanes/retarget/.work/run-tests-state-gates/ckpt-s4/api-i8/ckpts/lat_state_pos14_a71063ee3634ccd7.baro  pos 14  in 0.00766639 s  read 0.003507178  parse 0.002900885  pin 0.0  host 0.000532173  h2d 0.000725324
