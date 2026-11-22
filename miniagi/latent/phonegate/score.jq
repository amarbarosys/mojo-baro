# phonegate score of one appcheck row (q, want, cards, answer): the right tool ran (valid, not failed) and the final
# answer uses its result: shares a number (decimal kept whole, trailing dot dropped) or a word of >= 4 letters with it.
# memory_add and note_save results only acknowledge ("added to memory", "saved 'x'"): a good call is the score.
def toks: ascii_downcase | [scan("[0-9]+(?:\\.[0-9]+)?|[a-z_/-]{4,}")] | unique;
. as $r | [$r.cards[] | select(.name == $r.want and (.invalid | not) and (.failed | not)) | .result | ascii_downcase] as $res
| ($res | length > 0) and ($r.answer | test("<tool_call>|Stopped after|does not fit the tool") | not)
  and (if ($r.want == "memory_add" or $r.want == "note_save") then true
       else ([$r.answer | toks[] as $t | $res[] | contains($t)] | any) end)
