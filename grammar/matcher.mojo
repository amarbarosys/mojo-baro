from std.memory import ArcPointer
from grammar.automaton import Automaton, Bitset, MatcherState, Frame, resolve_epsilon, step_byte, step_byte_tracked
from grammar.trie import TokenTrie
from grammar.vocab import Vocab


@fieldwise_init
struct Snap(Copyable, Movable):
    var rule_id: Int32
    var state_id: Int32
    var call_stack: List[Frame]
    var terminated: Bool


struct Matcher(Copyable, Movable):
    var automaton: Automaton
    var trie: ArcPointer[TokenTrie]
    var vocab: ArcPointer[Vocab]
    var ms: MatcherState
    var snaps: List[Snap]
    # release: once the automaton terminates, the rest of the token is free
    # (a tool-name prefix grammar: `hold>` and `hold>\n` are both legal ends).
    # False keeps the whole-document contract response_format needs.
    var release: Bool
    # accept() calls that returned False (a special token, or a byte the grammar forbids): a masked draw
    # can never produce one, so a non-zero count on a served request is a host/device desync (C6).
    var rejected: Int

    def __init__(out self, var automaton: Automaton, trie: ArcPointer[TokenTrie], vocab: ArcPointer[Vocab], release: Bool = False):
        self.automaton = automaton^
        self.trie = trie
        self.vocab = vocab
        self.release = release
        self.ms = MatcherState(self.automaton.start_rule)
        resolve_epsilon(self.automaton, self.ms)
        self.snaps = []
        self.rejected = 0

    def is_terminated(self) -> Bool:
        return self.ms.terminated

    def snapshot(mut self) -> Int:
        self.snaps.append(Snap(self.ms.cur_rule, self.ms.cur_state, self.ms.call_stack.copy(), self.ms.terminated))
        return len(self.snaps) - 1

    def rollback(mut self, to: Int):
        ref s = self.snaps[to]
        self.ms.cur_rule = s.rule_id
        self.ms.cur_state = s.state_id
        self.ms.call_stack = s.call_stack.copy()
        self.ms.terminated = s.terminated

    def accept(mut self, token_id: Int) -> Bool:
        if self.vocab[].is_special[token_id]:
            self.rejected += 1
            return False
        var saved_rule = self.ms.cur_rule
        var saved_state = self.ms.cur_state
        var saved_stack = self.ms.call_stack.copy()
        var saved_term = self.ms.terminated
        ref bs = self.vocab[].token_bytes[token_id]
        var bytes_ok = True
        for i in range(len(bs)):
            if self.release and self.ms.terminated:
                break
            if not step_byte(self.automaton, self.ms, bs[i]):
                bytes_ok = False
                break
            resolve_epsilon(self.automaton, self.ms)
        if not bytes_ok:
            self.ms.cur_rule = saved_rule
            self.ms.cur_state = saved_state
            self.ms.call_stack = saved_stack^
            self.ms.terminated = saved_term
            self.rejected += 1
            return False
        return True

    def fill_mask(mut self, mut mask: Bitset):
        mask.clear_all()
        var scratch: List[Frame] = []
        _walk(self.automaton, self.trie[], self.ms, 0, mask, scratch, self.release)

    # A token with no legal first byte is not legal: two legal next bytes mean at least two legal tokens
    # whenever each byte starts some legal token, so forced() skips the 250k-token walk of fill_mask there.
    def _lone_byte(mut self) -> Bool:
        var found = False
        var saved_rule = self.ms.cur_rule
        var saved_state = self.ms.cur_state
        var saved_term = self.ms.terminated
        var saved_stack = self.ms.call_stack.copy()
        var many = False
        for b in range(256):
            if step_byte(self.automaton, self.ms, UInt8(b)):
                if found:
                    many = True
                found = True
            self.ms.cur_rule = saved_rule
            self.ms.cur_state = saved_state
            self.ms.terminated = saved_term
            self.ms.call_stack = saved_stack.copy()
            if many:
                break
        return found and not many

    # Jump-forward: while the matcher is live and exactly one token is legal, accept it and append it to out
    # (at most cap tokens). The tokens are the ones a masked decode would draw at those positions at any
    # temperature, so only the numerics of the rows that carry them can differ.
    def forced(mut self, mut out: List[Int], cap: Int) -> Int:
        var mask = Bitset(self.vocab[].vocab_size)
        var n = 0
        while n < cap and not self.ms.terminated and self._lone_byte():
            self.fill_mask(mask)
            var only = _only_bit(mask)
            if only < 0 or not self.accept(only):
                break
            out.append(only)
            n += 1
        return n


def _only_bit(mask: Bitset) -> Int:
    var found = -1
    for w in range(len(mask.words)):
        var x = mask.words[w]
        if x == UInt64(0):
            continue
        if found >= 0 or (x & (x - UInt64(1))) != UInt64(0):
            return -1
        var b = 0
        while ((x >> UInt64(b)) & UInt64(1)) == UInt64(0):
            b += 1
        found = w * 64 + b
    return found


def _mark_subtree(trie: TokenTrie, node_idx: Int, mut mask: Bitset):
    ref node = trie.nodes[node_idx]
    if node.token_id >= 0:
        mask.set_bit(Int(node.token_id))
    for i in range(len(node.child_idx)):
        _mark_subtree(trie, Int(node.child_idx[i]), mask)


def _walk(automaton: Automaton, trie: TokenTrie, mut ms: MatcherState, node_idx: Int, mut mask: Bitset, mut scratch: List[Frame], release: Bool = False):
    if release and node_idx != 0 and ms.terminated:
        _mark_subtree(trie, node_idx, mask)
        return
    ref node = trie.nodes[node_idx]
    if node.token_id >= 0:
        mask.set_bit(Int(node.token_id))
    for i in range(len(node.child_byte)):
        var b = node.child_byte[i]
        var saved_rule = ms.cur_rule
        var saved_state = ms.cur_state
        var saved_term = ms.terminated
        var scratch_start = len(scratch)
        if step_byte_tracked(automaton, ms, b, scratch):
            var stack_len_after_step = len(ms.call_stack)
            resolve_epsilon(automaton, ms)
            _walk(automaton, trie, ms, Int(node.child_idx[i]), mask, scratch, release)
            while len(ms.call_stack) > stack_len_after_step:
                _ = ms.call_stack.pop()
            var k = len(scratch)
            for j in range(k - 1, scratch_start - 1, -1):
                ms.call_stack.append(scratch[j])
            while len(scratch) > scratch_start:
                _ = scratch.pop()
        ms.cur_rule = saved_rule
        ms.cur_state = saved_state
        ms.terminated = saved_term
