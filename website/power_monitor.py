"""Optional NVML telemetry. Reports device-level GPU energy, not system/CPU energy."""
import threading
import time
import torch

class PowerMonitor:
    def __init__(self, device):
        self.device=device; self.nv=None; self.handle=None; self.method=None
        self.reason='CPU power telemetry not implemented; GPU power unavailable on CPU.'
        self.samples=[]; self.stop_event=threading.Event(); self.thread=None; self.start_energy=None
        if device.type!='cuda': return
        try:
            import pynvml as nv
            nv.nvmlInit(); self.nv=nv
            props=torch.cuda.get_device_properties(device)
            uuid=getattr(props,'uuid',None)
            if uuid is not None:
                try: self.handle=nv.nvmlDeviceGetHandleByUUID(str(uuid))
                except Exception:
                    try: self.handle=nv.nvmlDeviceGetHandleByUUID('GPU-'+str(uuid))
                    except Exception: pass
            if self.handle is None and nv.nvmlDeviceGetCount()==1 and torch.cuda.device_count()==1:
                self.handle=nv.nvmlDeviceGetHandleByIndex(0)
            if self.handle is None: raise RuntimeError('CUDA device could not be matched to NVML')
            # MIG shares the physical board: refuse attribution when MIG is enabled.
            try: mig=nv.nvmlDeviceGetMigMode(self.handle)[0]
            except Exception: mig=0
            if mig: raise RuntimeError('MIG board power is shared; no isolated reading')
            try:
                nv.nvmlDeviceGetTotalEnergyConsumption(self.handle)
                self.method='NVML total energy counter'
            except Exception:
                nv.nvmlDeviceGetPowerUsage(self.handle)
                self.method='NVML sampled power (estimated integral)'
            self.reason=''
        except Exception as e:
            self.reason='GPU telemetry unavailable: '+str(e)
            self.close(); self.method=None

    def _sample(self):
        try:
            t=time.perf_counter(); w=self.nv.nvmlDeviceGetPowerUsage(self.handle)/1000.0
            if w>=0: self.samples.append((t,w))
        except Exception: self.reason='GPU power sampling failed.'

    def _loop(self):
        while not self.stop_event.wait(0.1): self._sample()

    def start(self):
        if self.method=='NVML total energy counter':
            try: self.start_energy=self.nv.nvmlDeviceGetTotalEnergyConsumption(self.handle)
            except Exception: self.reason='GPU energy counter read failed.'; self.method=None
        elif self.method:
            self._sample(); self.thread=threading.Thread(target=self._loop,daemon=True); self.thread.start()
        self.t0=time.perf_counter()

    def finish(self,runs):
        t1=time.perf_counter(); duration=t1-self.t0; energy=None
        if self.method=='NVML total energy counter':
            try:
                delta=self.nv.nvmlDeviceGetTotalEnergyConsumption(self.handle)-self.start_energy
                if delta>0 and duration>=1: energy=delta/1000.0
                else: self.reason='Energy counter window too short or no measurable change; increase measured runs.'
            except Exception: self.reason='GPU energy counter read failed.'
        elif self.method:
            self.stop_event.set(); self.thread.join(); self._sample()
            if len(self.samples)>=3 and duration>=1 and not self.reason:
                # Clip to measured window; linear interpolation between observations.
                import numpy as np
                s=sorted(self.samples); ts,ws=zip(*s)
                points=[self.t0]+[t for t in ts if self.t0<t<t1]+[t1]
                values=np.interp(points,ts,ws)
                energy=sum((b-a)*(x+y)/2 for a,b,x,y in zip(points,points[1:],values,values[1:]))
            else: self.reason=self.reason or 'Power sample window too short; increase measured runs.'
        return {'average_power_w':energy/duration if energy is not None and duration>0 else None,
                'energy_per_inference_j':energy/runs if energy is not None else None,
                'power_method':self.method if energy is not None else None,
                'power_scope':'Whole GPU board, including idle/background draw; excludes CPU and rest of system.' if energy is not None else None,
                'power_note':self.reason or 'Device-level telemetry; isolate GPU from other workloads.',
                'power_samples':len(self.samples),'measurement_window_s':duration}

    def close(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive(): self.thread.join()
        if self.nv:
            try: self.nv.nvmlShutdown()
            except Exception: pass
            self.nv=None
