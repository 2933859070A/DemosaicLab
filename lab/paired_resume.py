"""Index-only resume for the deterministic paired loader (MMEngine 0.10.7)."""
from collections import deque
from itertools import islice
from time import perf_counter

from mmengine.dataset import InfiniteSampler
from mmengine.registry import LOOPS
from mmengine.runner.base_loop import BaseLoop
from mmengine.runner.loops import IterBasedTrainLoop
from mmengine.runner.utils import calc_dynamic_intervals
from torch.utils.data import BatchSampler


def seek_batches(loader, completed):
    # InfiniteSampler iterators share the rank-local cursor. Consume exactly the
    # same batches, without DataLoader prefetch or dataset.__getitem__ calls.
    if (type(loader.sampler) is not InfiniteSampler or
            type(loader.batch_sampler) is not BatchSampler or
            loader.batch_sampler.sampler is not loader.sampler):
        raise ValueError('快速续训需要标准 InfiniteSampler 和 BatchSampler。')
    # A temporary iter(sampler) uses `yield from`; its destructor would
    # close the shared generator. Advance the owned cursor itself instead.
    deque(islice(loader.sampler.indices, completed * loader.batch_sampler.batch_size), maxlen=0)


@LOOPS.register_module()
class PairedResumeLoop(IterBasedTrainLoop):
    """Delay iterator creation until Runner has restored the true iteration."""

    def __init__(self, runner, dataloader, max_iters, val_begin=1,
                 val_interval=1000, dynamic_intervals=None):
        # The stock constructor immediately starts workers and prefetches, so
        # advancing the sampler after super().__init__ would skip extra samples.
        BaseLoop.__init__(self, runner, dataloader)
        self._max_iters = int(max_iters)
        self._max_epochs = 1
        self._epoch = self._iter = 0
        self.stop_training = False
        self.val_begin, self.val_interval = val_begin, val_interval
        self.dynamic_milestones, self.dynamic_intervals = calc_dynamic_intervals(
            val_interval, dynamic_intervals)
        if hasattr(self.dataloader.dataset, 'metainfo'):
            runner.visualizer.dataset_meta = self.dataloader.dataset.metainfo

    def run(self):
        runner = self.runner
        runner.call_hook('before_train')
        runner.call_hook('before_train_epoch')
        begin = perf_counter()
        seek_batches(self.dataloader, self._iter)
        runner.logger.info(f'快速续训：已定位到第 {self._iter + 1} 批，跳过 '
                           f'{self._iter} 个历史批次，未解码旧视频（索引定位 '
                           f'{perf_counter() - begin:.3f} 秒）。')
        self.dataloader_iterator = iter(self.dataloader)
        while self._iter < self._max_iters and not self.stop_training:
            runner.model.train()
            self.run_iter(next(self.dataloader_iterator))
            self._decide_current_val_interval()
            if (runner.val_loop is not None and self._iter >= self.val_begin and
                    (self._iter % self.val_interval == 0 or self._iter == self._max_iters)):
                runner.val_loop.run()
        runner.call_hook('after_train_epoch')
        runner.call_hook('after_train')
        return runner.model
