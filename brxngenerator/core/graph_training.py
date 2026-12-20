"""CUDA graph replay with changing, shuffled route batches."""
import torch
from .packed_vae import packed_forward


def _inputs(batch):
    # Only tensor contents change during replay; shapes belong to the graph.
    for table in batch[3]:
        yield from table
    yield from batch[4]
    yield batch[5]


def _metrics(losses):
    return torch.stack([x.detach().float() if torch.is_tensor(x)
                        else losses[0].new_full((), x) for x in losses])


class TrainingGraph:
    def __init__(self, model, dataset, batch, scaler):
        self.inputs = list(_inputs(batch))
        self.beta = torch.zeros((), device=dataset.device)
        self.temp = torch.ones((), device=dataset.device)
        self.graph = torch.cuda.CUDAGraph()

        def step():
            model.zero_grad(set_to_none=True)
            with torch.autocast('cuda', cache_enabled=False):
                losses = packed_forward(model, dataset, batch, self.beta, self.temp)
            scaler.scale(losses[0]).backward()
            return _metrics(losses)

        stream = torch.cuda.Stream(device=dataset.device)
        stream.wait_stream(torch.cuda.current_stream())
        # Warmup does not perform optimizer updates or advance training RNG.
        with torch.random.fork_rng(devices=[dataset.device]), torch.cuda.stream(stream):
            for _ in range(2):
                step()
            with torch.cuda.graph(self.graph, stream=stream):
                self.metrics = step()
        torch.cuda.current_stream().wait_stream(stream)
        # Full and short batches have independent gradient storage.
        self.grads = [(p, p.grad) for p in model.parameters()]

    def run(self, batch, beta, temp):
        for dest, src in zip(self.inputs, _inputs(batch), strict=True):
            dest.copy_(src)
        self.beta.fill_(float(beta))
        self.temp.fill_(float(temp))
        for param, grad in self.grads:
            param.grad = grad
        self.graph.replay()
        return self.metrics


class PackedTrainer:
    def __init__(self, model, dataset, optimizer, scaler):
        self.model = model
        self.dataset = dataset
        self.optimizer = optimizer
        self.scaler = scaler
        self.graphs = {}
        self.capacities = {}
        self.fallbacks = 0

    def step(self, indices, beta, temp):
        n = len(indices)
        if n not in self.capacities:
            self.capacities[n] = self.dataset.capacity(n)
        try:
            batch = self.dataset.batch(indices, self.capacities[n])
        except OverflowError:
            # Rare outlier batch, still train on every sample.
            self.fallbacks += 1
            batch = self.dataset.batch(indices)
            self.model.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                losses = packed_forward(self.model, self.dataset, batch, beta, temp)
            self.scaler.scale(losses[0]).backward()
            metrics = _metrics(losses)
        else:
            if n not in self.graphs:
                self.graphs[n] = TrainingGraph(self.model, self.dataset, batch, self.scaler)
            metrics = self.graphs[n].run(batch, beta, temp)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return metrics


class CheckpointWriter:
    """Queue at most one immutable CPU snapshot while training continues."""

    def __init__(self):
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    @staticmethod
    def _write(ready, state, path):
        import os
        ready.synchronize()
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)

    def save(self, state, path):
        if self.pending is not None:
            self.pending.result()
        copies = {}

        def snapshot(x):
            if isinstance(x, torch.Tensor):
                if id(x) not in copies:
                    host = torch.empty_like(x, device="cpu", pin_memory=True)
                    copies[id(x)] = host.copy_(x.detach(), non_blocking=True)
                return copies[id(x)]
            if isinstance(x, dict):
                return {key: snapshot(v) for key, v in x.items()}
            if isinstance(x, list):
                return [snapshot(v) for v in x]
            return x

        frozen = snapshot(state)
        ready = torch.cuda.current_stream().record_event()
        self.pending = self.pool.submit(self._write, ready, frozen, path)

    def close(self):
        self.pool.shutdown(wait=True)
        if self.pending is not None:
            self.pending.result()
