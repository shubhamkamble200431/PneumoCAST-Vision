"""Metrics outside the timed path: isolated-process RSS sampling and estimated FLOPs."""
import threading
import torch

class RamMonitor:
    interval_s = 0.01
    def __init__(self):
        self.peak = None
        self.baseline = None
        self.process = None
        self.stop = threading.Event()
        self.thread = None
        try:
            import psutil
            self.process = psutil.Process()
        except Exception:
            pass
    def sample(self):
        try:
            rss = self.process.memory_info().rss
            self.peak = max(self.peak or 0, rss)
        except Exception:
            pass
    def start(self):
        if self.process is None: return
        self.sample(); self.baseline = self.peak
        def loop():
            while not self.stop.wait(self.interval_s): self.sample()
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()
    def finish(self):
        if self.process is not None: self.sample()
        self.stop.set()
        if self.thread: self.thread.join()
        return {'peak_ram_mb': self.peak/1e6 if self.peak is not None else None,
                'ram_start_mb': self.baseline/1e6 if self.baseline is not None else None,
                'ram_sample_interval_ms': self.interval_s*1000,
                'ram_method': 'Sampled process RSS in a fresh per-model worker during measured loop (including loaded model/runtime; not whole-system RAM or exact instantaneous peak).'}


def estimate_flops(adapter, gray, device):
    """One extra prediction, excluded from latency, RAM and power measurements."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        if device.type == 'cuda': torch.cuda.synchronize(device)
        with torch.inference_mode(), FlopCounterMode(display=False) as counter:
            output = adapter.predict(gray)
            if device.type == 'cuda': torch.cuda.synchronize(device)
            del output
        counts = counter.get_flop_counts().get('Global', {})
        total = counter.get_total_flops()
        return {'gflops_per_image': total/1e9 if total>0 else None,
                'flop_operator_counts': {str(k): int(v) for k,v in counts.items()},
                'flops_method': 'PyTorch FlopCounterMode, one extra adapter prediction including configured TTA; multiply-add convention 2 FLOPs where supported. Only registered operators counted; custom, fused and non-PyTorch operations may be omitted. Partial estimate, not exact total.'}
    except Exception as e:
        return {'gflops_per_image':None, 'flop_operator_counts':{}, 'flops_method':'Profiler unavailable or unsupported: '+str(e)[:500]}
