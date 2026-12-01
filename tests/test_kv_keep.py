"""vllm_hooks/kv_keep.py against stand-ins with the interface of vLLM 0.8.5's free queue, block pool and KV manager.
The hook was also replayed through vLLM 0.8.5.post1's own classes (replication/mac/README.md)."""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replication" / "mac" / "vllm_hooks"))


class Block:
    def __init__(self, block_id):
        self.block_id, self.ref_cnt, self.prev_free_block, self.next_free_block = block_id, 0, None, None

    def incr_ref(self):
        self.ref_cnt += 1

    def decr_ref(self):
        self.ref_cnt -= 1


class Queue:  # FreeKVCacheBlockQueue
    def __init__(self, blocks):
        self.num_free_blocks, self.free_list_head, self.free_list_tail = 0, None, None
        for b in blocks:
            self.append(b)

    def popleft(self):
        block = self.free_list_head
        self.remove(block)
        return block

    def remove(self, block):
        if block.prev_free_block is not None:
            block.prev_free_block.next_free_block = block.next_free_block
        if block.next_free_block is not None:
            block.next_free_block.prev_free_block = block.prev_free_block
        if block is self.free_list_head:
            self.free_list_head = block.next_free_block
        if block is self.free_list_tail:
            self.free_list_tail = block.prev_free_block
        block.prev_free_block = block.next_free_block = None
        self.num_free_blocks -= 1

    def append(self, block):
        if self.free_list_tail is not None:
            self.free_list_tail.next_free_block, block.prev_free_block = block, self.free_list_tail
        else:
            self.free_list_head = block
        self.free_list_tail, block.next_free_block = block, None
        self.num_free_blocks += 1

    def ids(self):
        out, b = [], self.free_list_head
        while b is not None:
            out.append(b.block_id)
            b = b.next_free_block
        assert len(out) == self.num_free_blocks
        return out


class Pool:  # BlockPool
    def __init__(self, n):
        self.blocks = [Block(i) for i in range(n)]
        self.free_block_queue = Queue(self.blocks)
        self.null_block = self.free_block_queue.popleft()
        self.evicted = []

    def take(self, n):
        out = [self.free_block_queue.popleft() for _ in range(n)]
        for b in out:
            self._maybe_evict_cached_block(b)
            b.incr_ref()
        return out

    def _maybe_evict_cached_block(self, block):
        self.evicted.append(block.block_id)

    def touch(self, blocks):
        for b in blocks:
            if b.ref_cnt == 0:
                self.free_block_queue.remove(b)
            b.incr_ref()

    def free_blocks(self, ordered_blocks):
        for b in ordered_blocks:
            b.decr_ref()
            if b.ref_cnt == 0:
                self.free_block_queue.append(b)


class Manager:  # KVCacheManager
    enable_caching, block_size = True, 4

    def __init__(self, n):
        self.block_pool, self.req_to_blocks = Pool(n), {}

    def free(self, request):
        self.block_pool.free_blocks(reversed(self.req_to_blocks.pop(request.request_id, [])))


def load(monkeypatch, policy, mark="7,8"):
    """kv_keep with the policy applied to fresh copies of the stand-ins."""
    monkeypatch.setenv("MAC_KV_KEEP", policy)
    monkeypatch.setenv("MAC_KV_KEEP_MARK", mark)
    monkeypatch.delenv("VLLM_REQ_LOG_DIR", raising=False)
    kk = importlib.reload(importlib.import_module("kv_keep"))
    mods = {"vllm.v1.core.kv_cache_utils": SimpleNamespace(FreeKVCacheBlockQueue=type("Q", (Queue,), {})),
            "vllm.v1.core.block_pool": SimpleNamespace(BlockPool=type("P", (Pool,), {})),
            "vllm.v1.core.kv_cache_manager": SimpleNamespace(KVCacheManager=type("M", (Manager,), {}))}
    for name, patch in kk.patches().items():
        patch(mods[name])
    q, p, m = (next(iter(vars(mods[k]).values())) for k in mods)

    def manager(n):
        mgr = m.__new__(m)
        mgr.req_to_blocks, mgr.block_pool = {}, p.__new__(p)
        pool = mgr.block_pool
        pool.blocks, pool.evicted = [Block(i) for i in range(n)], []
        pool.free_block_queue = q(pool.blocks)
        pool.null_block = pool.free_block_queue.popleft()
        return mgr
    return kk, manager


def run(mgr, rid, tokens, n_blocks):
    """Allocate n_blocks for a request with these prompt tokens, then finish it."""
    mgr.req_to_blocks[rid] = mgr.block_pool.take(n_blocks)
    mgr.free(SimpleNamespace(request_id=rid, prompt_token_ids=tokens))


def test_opening_blocks(monkeypatch):
    kk, _ = load(monkeypatch, "opening")
    assert kk.opening_blocks([1] * 9 + [7, 8, 1], 4) == 2      # marker starts at token 9: blocks 0 and 1 end before it
    assert kk.opening_blocks([7, 8] + [1] * 10, 4) == 0
    assert kk.opening_blocks([1] * 12, 4) == 0 and kk.opening_blocks([7, 1, 8] * 4, 4) == 0


def test_opening_blocks_are_taken_after_every_other_free_block(monkeypatch):
    kk, manager = load(monkeypatch, "opening")
    mgr = manager(9)                                            # blocks 1..8 free, in that order
    q = mgr.block_pool.free_block_queue
    run(mgr, "a", [1] * 8 + [7, 8] + [1] * 6, 4)                # blocks 1-4, opening = blocks 1 and 2
    assert q.ids() == [5, 6, 7, 8, 4, 3, 2, 1] and q._keep_first.block_id == 2
    run(mgr, "b", [1] * 16, 4)                                  # no marker: takes 5-8, all plain
    assert q.ids() == [4, 3, 8, 7, 6, 5, 2, 1]
    run(mgr, "c", [1] * 8, 2)                                   # takes 4 and 3; the opening survives
    assert q.ids() == [8, 7, 6, 5, 3, 4, 2, 1]
    assert kk.status()["freed_kept"] == 2 and kk.status()["requests_with_mark"] == 1


def test_kept_blocks_are_taken_oldest_first_once_nothing_else_is_free(monkeypatch):
    _, manager = load(monkeypatch, "opening")
    mgr = manager(5)
    q = mgr.block_pool.free_block_queue
    run(mgr, "a", [1] * 8 + [7, 8], 4)                          # opening = blocks 1 and 2
    assert q.ids() == [4, 3, 2, 1]
    taken = mgr.block_pool.take(3)
    assert [b.block_id for b in taken] == [4, 3, 2] and q._keep_first.block_id == 1
    mgr.block_pool.take(1)
    assert q._keep_first is None and q.ids() == []
    mgr.block_pool.free_blocks(taken)                           # freed outside a request: plain
    assert q.ids() == [4, 3, 2]


def test_a_reused_opening_leaves_the_queue_and_returns_to_its_back(monkeypatch):
    _, manager = load(monkeypatch, "opening")
    mgr = manager(7)
    q = mgr.block_pool.free_block_queue
    tokens = [1] * 4 + [7, 8] + [1] * 2
    run(mgr, "a", tokens, 2)                                    # block 1 kept, block 2 plain
    assert q.ids() == [3, 4, 5, 6, 2, 1]
    hit = [mgr.block_pool.blocks[1]]
    mgr.block_pool.touch(hit)                                   # the next request reuses block 1
    assert q.ids() == [3, 4, 5, 6, 2] and q._keep_first is None
    mgr.req_to_blocks["b"] = hit + mgr.block_pool.take(1)
    mgr.free(SimpleNamespace(request_id="b", prompt_token_ids=tokens))
    assert q.ids() == [4, 5, 6, 2, 3, 1]


def test_reused_policy_keeps_blocks_that_were_hit_until_they_are_evicted(monkeypatch):
    kk, manager = load(monkeypatch, "reused")
    mgr = manager(6)
    pool, q = mgr.block_pool, mgr.block_pool.free_block_queue
    run(mgr, "a", [1] * 8, 2)
    assert q.ids() == [3, 4, 5, 2, 1]                           # nothing reused yet: vLLM's order
    pool.touch([pool.blocks[1]])
    pool.free_blocks([pool.blocks[1]])
    assert q.ids() == [3, 4, 5, 2, 1] and q._keep_first.block_id == 1
    run(mgr, "b", [1] * 8, 4)                                   # takes 3, 4, 5, 2
    assert q.ids() == [2, 5, 4, 3, 1]
    pool.take(5)                                                # block 1 is evicted last, and forgotten
    assert pool.evicted[-1] == 1 and 1 not in pool._reused


def test_settings(monkeypatch):
    kk, _ = load(monkeypatch, "")
    assert kk.patches() == {}
    for policy, mark in (("lru", "7,8"), ("opening", "")):
        monkeypatch.setenv("MAC_KV_KEEP", policy)
        monkeypatch.setenv("MAC_KV_KEEP_MARK", mark)
        with pytest.raises(ValueError):
            importlib.reload(kk).patches()


def test_status_file(monkeypatch, tmp_path):
    kk, manager = load(monkeypatch, "opening")
    monkeypatch.setenv("VLLM_REQ_LOG_DIR", str(tmp_path))
    kk.save()
    import json
    got = json.loads(next(tmp_path.glob("kv_keep_*.json")).read_text())
    assert got["policy"] == "opening" and got["patched"] == ["queue", "pool", "manager"]
