"""Optional resource measurements for XR1. No CUDA initialization or cluster queries."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import resource
import statistics
import subprocess
import threading
import time


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def process_tree_rss(pid=None):
    """Sample this process and its descendants, never other cluster users."""
    pending, seen, total = [pid or os.getpid()], set(), 0
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            for line in Path(f'/proc/{pid}/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    total += int(line.split()[1]) * 1024
            pending.extend(int(p) for p in Path(f'/proc/{pid}/task/{pid}/children').read_text().split())
        except (OSError, ValueError):
            pass
    return total


def cuda_oom(error):
    # CPU OOM and unrelated setup failures must not trigger a GPU-size retry.
    return 'cuda out of memory' in str(error).lower() or 'cuda error: out of memory' in str(error).lower()


class ResourceReport:
    def __init__(self, directory, config):
        rank = int(os.environ.get('RANK', '0'))
        local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        self.directory = Path(directory) if rank == 0 else Path(directory)/f'rank-{rank}'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.started = time.monotonic()
        self.step_times = []
        self.previous_step_time = None
        self.previous_step = None
        self.summary = dict(status='initializing', config=config, pid=os.getpid(),
                            slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                            gpu_count=config['num_gpus'], rank=rank, local_rank=local_rank, peak_gpu_used_bytes=0,
                            peak_torch_allocated_bytes=0, peak_torch_reserved_bytes=0,
                            peak_host_tree_rss_bytes=0, samples=0, loss_count=0,
                            telemetry_errors=[], phases={})
        # SLURM_JOB_GPUS are physical IDs, unlike process-local CUDA device 0.
        gpu_ids = []
        for item in (os.environ.get('SLURM_JOB_GPUS') or os.environ.get('CUDA_VISIBLE_DEVICES') or '').split(','):
            if '-' in item and all(part.isdigit() for part in item.split('-')):
                first, last = map(int, item.split('-'))
                gpu_ids.extend(str(i) for i in range(first, last+1))
            else:
                gpu_ids.append(item)
        self.gpu_id = gpu_ids[local_rank] if local_rank < len(gpu_ids) else ''
        self.thread = threading.Thread(target=self._loop, name='xr1-resource-sampler', daemon=True)

    def start(self):
        self.flush()
        self.thread.start()

    def flush(self):
        with self.lock:
            self.summary['elapsed_s'] = time.monotonic() - self.started
            atomic_json(self.directory / 'summary.json', self.summary)

    def event(self, kind, **values):
        with self.lock:
            with (self.directory / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(event=kind, elapsed_s=time.monotonic()-self.started, **values), allow_nan=False)+'\n')

    def sample(self):
        host = process_tree_rss()
        with self.lock:
            self.summary['peak_host_tree_rss_bytes'] = max(self.summary['peak_host_tree_rss_bytes'], host)
            self.summary['peak_main_process_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if self.gpu_id:
            try:
                result = subprocess.run(['nvidia-smi', '-i', self.gpu_id,
                    '--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu',
                    '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3, check=True)
                uuid, name, total, used, utilization = [p.strip() for p in result.stdout.strip().split(',')]
                with self.lock:
                    self.summary.update(gpu_uuid=uuid, gpu_name=name, gpu_total_bytes=int(float(total)*1024**2))
                    self.summary['peak_gpu_used_bytes'] = max(self.summary['peak_gpu_used_bytes'], int(float(used)*1024**2))
                self.event('device_sample', gpu_used_mib=float(used), gpu_utilization_pct=float(utilization), host_tree_rss_bytes=host)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                with self.lock:
                    if len(self.summary['telemetry_errors']) < 10:
                        self.summary['telemetry_errors'].append(str(error))
        with self.lock:
            self.summary['samples'] += 1
        self.flush()

    def _loop(self):
        while not self.stop_event.is_set():
            self.sample()
            self.stop_event.wait(5)

    def torch_sample(self, phase, torch):
        if not torch.cuda.is_initialized():
            return
        values = dict(allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())
        with self.lock:
            # Lifetime peaks, intentionally not reset between phases.
            self.summary['peak_torch_allocated_bytes'] = max(self.summary['peak_torch_allocated_bytes'], values['allocated_bytes'])
            self.summary['peak_torch_reserved_bytes'] = max(self.summary['peak_torch_reserved_bytes'], values['reserved_bytes'])
            self.summary['phases'][phase] = values

    def loss(self, value):
        if not math.isfinite(value):
            raise FloatingPointError(f'Non-finite XR1 training loss: {value}')
        with self.lock:
            self.summary['last_loss'] = value
            self.summary['loss_count'] += 1

    def tokens(self, count):
        """The packed length of one micro-batch, against the recipe's max_length."""
        with self.lock:
            self.summary['peak_micro_batch_tokens'] = max(self.summary.get('peak_micro_batch_tokens', 0), int(count))

    def step(self, step):
        now = time.monotonic()
        if step == self.previous_step:
            return
        if self.previous_step is not None and step > self.previous_step and self.previous_step_time is not None:
            duration = (now-self.previous_step_time)/(step-self.previous_step)
            self.step_times.append(duration)
            if len(self.step_times) > 500:
                self.step_times.pop(0)
            # Exclude initialization and the first ten optimizer steps.
            steady = self.step_times[10:] if len(self.step_times) > 10 else []
            if steady:
                median = statistics.median(steady)
                with self.lock:
                    self.summary.update(steady_step_s=median,
                        samples_per_s=self.summary['config']['effective_batch']/median,
                        estimated_remaining_s=max(0, self.summary['config']['steps']-step)*median)
            self.event('optimizer_step', step=step, duration_s=duration)
        self.previous_step, self.previous_step_time = step, now
        with self.lock:
            self.summary.update(status='training', step=step)

    def finish(self, status, error=None):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=5)
        with self.lock:
            self.summary['status'] = status
            if error is not None:
                self.summary.update(error_type=type(error).__name__, error=str(error), cuda_oom=cuda_oom(error))
        self.sample()


def resource_callback(report):
    import torch
    from lightning.pytorch.callbacks import Callback

    class Resources(Callback):
        def on_fit_start(self, trainer, module):
            with report.lock:
                report.summary.update(total_parameters=sum(p.numel() for p in module.parameters()),
                    trainable_parameters=sum(p.numel() for p in module.parameters() if p.requires_grad))
            report.torch_sample('fit_start', torch)

        def on_train_start(self, trainer, module):
            report.step(trainer.global_step)
            report.torch_sample('train_start', torch)

        def on_after_backward(self, trainer, module):
            report.torch_sample('backward', torch)

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            value = outputs.get('loss') if isinstance(outputs, dict) else outputs
            if value is not None:
                report.loss(float(value.detach().float().cpu()))
            report.step(trainer.global_step)
            report.torch_sample('optimizer', torch)

        def on_exception(self, trainer, module, exception):
            report.torch_sample('exception', torch)

    return Resources()
