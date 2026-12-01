"""Eviction order for vLLM 0.8.5's KV block pool that keeps prefixes worth reusing (../kv_policy_sim.py's policies).

vLLM takes free blocks in the order they were freed, so a finished request's blocks are overwritten by the next
prompts whether or not anything could reuse them. With MAC_KV_KEEP set, the free queue has two parts and vLLM
takes every block of the first part before any block of the second:

  MAC_KV_KEEP=opening  second part: a finished request's blocks that lie wholly before the marker
                       MAC_KV_KEEP_MARK (comma-separated token ids; for MAC, "### Self Memory", which ends an
                       action prompt's persona and action list). Requests without the marker keep nothing.
  MAC_KV_KEEP=reused   second part: blocks that another request reused while they were cached

Within a part the order is vLLM's. Only the position of a freed block in the queue changes: which blocks a
request reuses, their contents and all allocation are vLLM's own code, so replies are computed as before.

sitecustomize.py applies `patches()` as vLLM's modules are imported. `save()` writes the status to
VLLM_REQ_LOG_DIR/kv_keep_<pid>.json, and job.sh stops if the three patches are not all listed there. The patches
use the internals of vLLM 0.8.5's free queue (free_list_head, prev_free_block, next_free_block).
"""
import json
import os

POLICY = os.environ.get("MAC_KV_KEEP", "")
MARK = [int(x) for x in os.environ.get("MAC_KV_KEEP_MARK", "").split(",") if x.strip()]
POLICIES = ("opening", "reused")

_stats = {"policy": POLICY, "mark": MARK, "patched": [], "freed_kept": 0, "freed_plain": 0, "requests_freed": 0,
          "requests_with_mark": 0}


def status():
    return dict(_stats)


def save():
    """Write status() to VLLM_REQ_LOG_DIR/kv_keep_<pid>.json (after each patch and every 2,000 freed requests)."""
    d = os.environ.get("VLLM_REQ_LOG_DIR")
    if not d:
        return
    try:
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, f"kv_keep_{os.getpid()}.json.tmp")
        with open(tmp, "w") as f:
            json.dump(_stats, f)
        os.replace(tmp, tmp[:-4])
    except OSError:
        pass


def opening_blocks(token_ids, block_size):
    """Full blocks of a prompt that end before the marker's first occurrence (0 without the marker)."""
    n = len(MARK)
    if not n:
        return 0
    first = MARK[0]
    for i, t in enumerate(token_ids):
        if t == first and list(token_ids[i:i + n]) == MARK:
            return i // block_size
    return 0


def put(queue, block, keep):
    """Add a freed block to vLLM's free queue: kept blocks at the back, others just before the first kept one."""
    first = getattr(queue, "_keep_first", None)
    if keep or first is None:
        queue.append(block)
        if keep and first is None:
            queue._keep_first = block
        return
    prev = first.prev_free_block
    block.prev_free_block, block.next_free_block = prev, first
    first.prev_free_block = block
    if prev is None:
        queue.free_list_head = block
    else:
        prev.next_free_block = block
    queue.num_free_blocks += 1


def patch_queue(mod):
    orig = mod.FreeKVCacheBlockQueue.remove

    def remove(self, block):  # popleft goes through remove too
        if getattr(self, "_keep_first", None) is block:
            self._keep_first = block.next_free_block
        orig(self, block)

    mod.FreeKVCacheBlockQueue.remove = remove
    _stats["patched"].append("queue")
    save()


def patch_pool(mod):
    pool = mod.BlockPool
    orig_touch, orig_evict = pool.touch, pool._maybe_evict_cached_block

    def free_blocks(self, ordered_blocks):  # BlockPool.free_blocks with `put` in place of the queue's append
        keep = self.__dict__.pop("_keep_ids", ()) if POLICY == "opening" else self.__dict__.setdefault("_reused", set())
        for block in ordered_blocks:
            block.decr_ref()
            if block.ref_cnt == 0 and block is not self.null_block:
                kept = block.block_id in keep
                put(self.free_block_queue, block, kept)
                _stats["freed_kept" if kept else "freed_plain"] += 1

    def touch(self, blocks):  # called with the blocks a new request found cached
        self.__dict__.setdefault("_reused", set()).update(b.block_id for b in blocks)
        orig_touch(self, blocks)

    def evict(self, block):
        self.__dict__.setdefault("_reused", set()).discard(block.block_id)
        return orig_evict(self, block)

    pool.free_blocks = free_blocks
    if POLICY == "reused":
        pool.touch, pool._maybe_evict_cached_block = touch, evict
    _stats["patched"].append("pool")
    save()


def patch_manager(mod):
    orig = mod.KVCacheManager.free

    def free(self, request):
        if POLICY == "opening" and self.enable_caching:
            n = opening_blocks(request.prompt_token_ids, self.block_size)
            blocks = self.req_to_blocks.get(request.request_id) or []
            self.block_pool._keep_ids = {b.block_id for b in blocks[:n]}
            _stats["requests_with_mark"] += n > 0
        _stats["requests_freed"] += 1
        if _stats["requests_freed"] % 2000 == 0:
            save()
        orig(self, request)

    mod.KVCacheManager.free = free
    _stats["patched"].append("manager")
    save()


def patches():
    """{vLLM module name: patch function}; empty unless MAC_KV_KEEP names a policy."""
    if not POLICY:
        return {}
    if POLICY not in POLICIES or (POLICY == "opening" and not MARK):
        raise ValueError(f"MAC_KV_KEEP={POLICY!r} MAC_KV_KEEP_MARK={MARK}: policy must be one of {POLICIES}, "
                         f"and opening needs the marker's token ids")
    return {"vllm.v1.core.kv_cache_utils": patch_queue, "vllm.v1.core.block_pool": patch_pool,
            "vllm.v1.core.kv_cache_manager": patch_manager}
