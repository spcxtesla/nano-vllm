from collections import deque
import xxhash
import numpy as np
import torch

from nanovllm.engine.sequence import Sequence
from nanovllm.engine.cpu_block_cache import CPUBlockCache


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int, kv_cache: torch.Tensor = None,
                 cpu_block_cache: CPUBlockCache = None):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()
        self.kv_cache = kv_cache  # GPU KV cache引用
        self.cpu_block_cache = cpu_block_cache  # CPU block cache引用

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _offload_block(self, block_id: int, block_hash: int):
        """将GPU block数据同步offload到CPU缓存"""
        if block_hash == -1 or self.kv_cache is None or self.cpu_block_cache is None:
            return
        kv_data = self.kv_cache[:, :, block_id]  # [2, num_layers, block_size, num_kv_heads, head_dim]
        self.cpu_block_cache.offload(block_hash, kv_data)

    def _load_block_from_cpu(self, block_hash: int, block_id: int) -> bool:
        """从CPU缓存加载block数据到GPU block"""
        if self.kv_cache is None or self.cpu_block_cache is None:
            return False
        kv_buffer = self.kv_cache[:, :, block_id]  # [2, num_layers, block_size, num_kv_heads, head_dim]
        return self.cpu_block_cache.load(block_hash, kv_buffer)

    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0

        # Block即将被重新分配（覆盖），如果包含有效数据，先offload到CPU
        if block.hash != -1:
            self._offload_block(block_id, block.hash)

        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return block

    def _deallocate_block(self, block_id: int) -> Block:
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq: Sequence):
        """为序列分配block：GPU内存 -> CPU内存 -> 重新计算"""
        assert not seq.block_table
        h = -1

        for i in range(seq.num_blocks):
            token_ids = seq.block(i)
            num_tokens_in_block = len(token_ids)
            h = self.compute_hash(token_ids, h) if num_tokens_in_block == self.block_size else -1

            # 1. 检查GPU内存缓存
            block_id = self.hash_to_block_id.get(h, -1)
            gpu_cache_hit = block_id != -1 and self.blocks[block_id].token_ids == token_ids

            # 2. 检查CPU内存缓存
            cpu_cache_hit = not gpu_cache_hit and h != -1 and \
                           self.cpu_block_cache and self.cpu_block_cache.contains(h)

            if gpu_cache_hit:
                # GPU缓存命中
                seq.num_cached_tokens += num_tokens_in_block
                if block_id in self.used_block_ids:
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    block = self._allocate_block(block_id)
            else:
                # 需要分配新block（CPU缓存命中 或 都未命中）
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)

                # 如果从CPU加载，拷贝数据到GPU，并增加cached tokens
                if cpu_cache_hit:
                    self._load_block_from_cpu(h, block_id)
                    seq.num_cached_tokens += num_tokens_in_block

            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id

            seq.block_table.append(block_id)

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]
        if len(seq) % self.block_size == 1:
            assert last_block.hash != -1
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
        elif len(seq) % self.block_size == 0:
            assert last_block.hash == -1
            token_ids = seq.block(seq.num_blocks-1)
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            h = self.compute_hash(token_ids, prefix)
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id
        else:
            assert last_block.hash == -1
