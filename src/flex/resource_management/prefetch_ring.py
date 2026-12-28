"""Two serial training slots, one background model builder per cache session."""
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
from torch import nn

from .object_pool import ObjectPool
from .training_utils import ResourceTrainingUtils


@dataclass
class PrefetchSlot:
    # 一个槽只代表一次客户端访问。model 可以暂时为空，等上一端归还模型后再借。
    client_id: str
    pool: ObjectPool
    weights: dict
    model: nn.Module | None = None
    reserved: bool = False  # 已占用池容量和内存预算，尚未登记为借出。
    future: Future | None = None  # 后台线程完成准备或抛出异常。
    ready: torch.cuda.Event | None = None  # CUDA 传输流完成本槽的工作。
    staging: dict | None = None


class PrefetchRing:
    """The runner thread owns all pool operations, trainer bindings and publications."""

    # 以 A、B、C 为例，两个槽位轮换使用，访问顺序由本轮参与列表决定。
    #                槽 0          槽 1
    # start          准备 A         空
    # borrow(A)      训练 A         准备 B
    # borrow(B)      准备 C         训练 B
    # borrow(C)      训练 C         空
    # 主线程串行训练，后台线程最多提前准备一端。两个槽可以从不同的模型池借用。
    def __init__(self, manager):
        self.manager = manager
        self.slots = [None, None]
        self.index = 0
        self.next_node = None
        self.stats = manager.stats["prefetch"] = dict(submitted=0, prepared=0, deferred=0)
        self.stream = torch.cuda.Stream(device=manager.device) if manager.device.type == "cuda" else None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flex-prefetch")

    @property
    def current(self):
        return self.slots[self.index]

    def start(self, participants, decode=None):
        assert not any(self.slots)
        self.participants = iter(participants)
        self.next_node = next(self.participants, None)
        self.decode = decode
        self._submit(self.index)

    def after_publish(self):
        # 连续选中 A、A 时，第二次访问要读取第一次训练的结果。
        # _submit 会先保留 next_node，等 ResourceManager.train 写回权重后再提交。
        if self.current is None and self.next_node is not None:
            self._submit(self.index)

    def _can_build(self, pool):
        if pool.max_live is not None and pool.live_count >= pool.max_live:
            return False
        if self.stream is not None and self.current:
            # Standard Trainer 还会为计算权重差复制一份当前模型。除这份副本和下一端模型外，
            # 还要给激活、梯度和优化器留空间。未指定余量时，预取只复用已有的 GPU 副本。
            if self.manager.args.budget.headroom_mib is None:
                return False
            free, _ = self.manager.get_memory(self.manager.device)
            needed = self.current.pool.item_bytes + pool.item_bytes + self.manager._headroom
            if free < needed:
                return False
        return self.manager.can_fit(pool.item_bytes)

    def _submit(self, index):
        node = self.next_node
        if node is None or (self.current and node.node_id == self.current.client_id):
            return
        self.next_node = next(self.participants, None)
        key = node.node_id
        pool = self.manager.resource_map.get(key, "model_pool")
        slot = PrefetchSlot(key, pool, node.node_var.model_weight)
        # 主线程先借空闲副本，或为后台构造新副本预留容量。后台不修改池的借还记录。
        # 自定义 on_get 可能重置模型，必须等交接时先执行回调，再加载权重。
        if pool.build is not None and pool.on_get is None:
            if pool.idle_count:
                slot.model = pool.get()
            elif self._can_build(pool):
                pool.reserve()
                slot.reserved = True
        self.slots[index] = slot
        if self.stream is not None:
            # 传输流先等主线程此前对下行权重的写入，再和接下来的训练并行。
            self.stream.wait_stream(torch.cuda.current_stream(self.manager.device))
        # 例如同池限用一个副本且已借出时，后台仍可解码和准备传输，模型加载留到 borrow。
        deferred = slot.model is None and not slot.reserved
        try:
            slot.future = self.executor.submit(self._prepare, slot)
        except torch.cuda.OutOfMemoryError:
            raise
        except RuntimeError as error:
            # 提交失败也由对应槽在交接时报告，当前端仍可完成训练。
            slot.future = Future()
            slot.future.set_exception(error)
            return
        self.stats["submitted"] += 1
        self.stats["deferred"] += int(deferred)

    @torch.no_grad()
    def _prepare(self, slot):
        """Only the worker touches this slot until its future completes."""
        with torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
            if self.decode:
                slot.weights = self.decode(slot.weights)
            if slot.reserved:
                slot.model = slot.pool.build()
            if self.stream is not None:
                self._stage(slot)
            if slot.model is not None:
                self._load(slot)
            if self.stream is not None:
                slot.ready = self.stream.record_event()

    def _stage(self, slot):
        # 主机内存充足时，用锁页内存暂存权重。槽内保留源张量和暂存区直到拷贝完成。
        free, total = self.manager.get_memory(torch.device("cpu"))
        if total and free - slot.pool.item_bytes > total * (1 - self.manager.args.gc.high):
            slot.staging = {k: t.pin_memory() if t.device.type == "cpu" else t
                            for k, t in slot.weights.items()}

    @staticmethod
    def _load(slot):
        ResourceTrainingUtils.load_model_weights(slot.model, slot.weights, slot.staging)

    def get_weights(self, client_id):
        slot = self.current
        assert slot.client_id == client_id
        # Future 完成时，GPU 上的拷贝可能仍在排队。训练流还要等待本槽的 CUDA 事件。
        slot.future.result()
        if slot.ready is not None:
            torch.cuda.current_stream(self.manager.device).wait_event(slot.ready)
            slot.ready = None
        return slot.weights

    @contextmanager
    def borrow(self, client_id):
        slot = self.current
        try:
            self.get_weights(client_id)
            if slot.reserved:
                # commit 即使失败也会消耗预留，先移交所有权，避免异常清理时再次 cancel。
                model, slot.model, slot.reserved = slot.model, None, False
                slot.model = slot.pool.commit(model)
            if slot.model is None:
                slot.model = slot.pool.get()
                self._load(slot)
            else:
                # 首端也计入 prepared。这里统计交接时模型已就绪的次数，无法据此推算节省的时间。
                self.stats["prepared"] += 1
            # 在 yield 前提交另一槽。主线程进入训练时，后台就可以准备下一端。
            self._submit(1 - self.index)
            yield slot.model
            if self.stream is not None:
                # 归还前只等当前训练流用完模型，下一槽的传输可以继续。
                torch.cuda.current_stream(self.manager.device).record_event().synchronize()
        except BaseException as error:
            # 中断时后台可能仍在写任一槽。close 先等线程和传输结束，再丢弃未完成的副本。
            ObjectPool.cleanup_after_error(error, self.close)
            raise
        else:
            slot.pool.release(slot.model)
        finally:
            if self.slots:
                # 当前槽腾空后，下次 borrow 从另一槽接手。下一端也可能因重复选择而尚未提交。
                self.slots[self.index] = None
                self.index = 1 - self.index

    @staticmethod
    def _discard(slot):
        model, reserved = slot.model, slot.reserved
        slot.model, slot.reserved = None, False
        if reserved:
            slot.pool.cancel(model)
        elif model is not None:
            slot.pool.invalidate(model)

    def _drain(self):
        interrupted = None
        try:
            self.executor.shutdown(wait=True, cancel_futures=True)
        except (KeyboardInterrupt, SystemExit) as error:
            # 等待线程退出时若再次收到中断，仍要等后台停止写槽，才能清理模型和预算。
            interrupted = error
            self.executor.shutdown(wait=True, cancel_futures=True)
            wait(s.future for s in self.slots if s and s.future and s.future.running())
        if self.stream is not None:
            self.stream.synchronize()
            torch.cuda.current_stream(self.manager.device).record_event().synchronize()
        if interrupted is not None:
            raise interrupted

    def _discard_slots(self):
        slots, self.slots = self.slots, []
        self.next_node = self.participants = self.decode = None
        ObjectPool.dispose_all(filter(None, slots), self._discard)

    def close(self):
        if not self.slots:
            return
        try:
            self._drain()
        except BaseException as error:
            ObjectPool.cleanup_after_error(error, self._discard_slots)
            raise
        self._discard_slots()
