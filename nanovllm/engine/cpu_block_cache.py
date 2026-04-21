from collections import OrderedDict
import torch


class CPUBlockCache:
    """CPU KV Cache Block存储，使用LRU管理和固定长度Tensor内存池"""

    def __init__(self, num_blocks: int, num_layers: int, block_size: int,
                 num_kv_heads: int, head_dim: int, dtype: torch.dtype):
        self.cache = torch.empty(2, num_layers, num_blocks, block_size, num_kv_heads, head_dim,
                                 dtype=dtype, pin_memory=True)
        self.free_slots: set[int] = set(range(num_blocks))
        self.hash_to_slot: OrderedDict[int, int] = OrderedDict()

    def offload(self, block_hash: int, kv_data: torch.Tensor):
        """Offload GPU block数据到CPU缓存

        Args:
            block_hash: block的hash值
            kv_data: KV cache [2, num_layers, block_size, num_kv_heads, head_dim]
                   其中dim 0: 0=K, 1=V
        """
        # 如果已存在，释放旧slot
        if block_hash in self.hash_to_slot:
            self.free_slots.add(self.hash_to_slot.pop(block_hash))

        # 分配slot
        if self.free_slots:
            slot_id = self.free_slots.pop()
        else:
            # LRU驱逐
            _, slot_id = self.hash_to_slot.popitem(last=False)

        # 异步拷贝数据到CPU (pin_memory + non_blocking)
        self.cache[:, :, slot_id].copy_(kv_data, non_blocking=True)

        self.hash_to_slot[block_hash] = slot_id

    def load(self, block_hash: int, kv_buffer: torch.Tensor) -> bool:
        """从CPU缓存加载block数据到GPU

        Args:
            block_hash: block的hash值
            kv_buffer: GPU KV cache buffer [2, num_layers, block_size, num_kv_heads, head_dim]
                      其中dim 0: 0=K, 1=V

        Returns:
            bool: 是否成功加载（block是否在CPU缓存中）
        """
        if block_hash not in self.hash_to_slot:
            return False

        slot_id = self.hash_to_slot[block_hash]

        # 异步拷贝数据到GPU (pin_memory + non_blocking)
        kv_buffer.copy_(self.cache[:, :, slot_id], non_blocking=True)

        # 更新LRU顺序（移动到末尾表示最近使用）
        self.hash_to_slot.move_to_end(block_hash)

        return True

    def contains(self, block_hash: int) -> bool:
        """检查block是否在CPU缓存中"""
        return block_hash in self.hash_to_slot

    def clear(self):
        """清空所有缓存"""
        self.hash_to_slot.clear()
        self.free_slots = set(range(self.cache.shape[2]))
