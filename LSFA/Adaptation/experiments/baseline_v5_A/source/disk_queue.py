from pathlib import Path

import numpy as np
import torch


class DiskQueue:

    def __init__(self, path, capacity, dim):

        self.path = Path(path)
        self.path.parent.mkdir(
            parents=True, exist_ok=True
        )

        self.capacity = int(capacity)
        self.dim = int(dim)

        self.data = np.memmap(
            str(self.path),
            dtype=np.float32,
            mode="w+",
            shape=(self.capacity, self.dim)
        )

        self.size = 0
        self.write_pos = 0

    def __len__(self):
        return self.size

    def extend(self, features):

        features = (
            features.detach()
            .reshape(-1, self.dim)
            .float()
            .cpu()
            .numpy()
        )

        n = len(features)

        if n == 0:
            return

        if n >= self.capacity:

            self.data[:] = features[-self.capacity:]
            self.size = self.capacity
            self.write_pos = 0
            return

        first = min(
            n, self.capacity - self.write_pos
        )

        self.data[
            self.write_pos:self.write_pos + first
        ] = features[:first]

        remaining = n - first

        if remaining > 0:
            self.data[:remaining] = features[first:]

        self.write_pos = (
            self.write_pos + n
        ) % self.capacity

        self.size = min(
            self.capacity, self.size + n
        )

    def chunks(self, chunk_size=4096):

        start = (
            self.write_pos - self.size
        ) % self.capacity

        offset = 0

        while offset < self.size:

            pos = (
                start + offset
            ) % self.capacity

            n = min(
                chunk_size,
                self.size - offset,
                self.capacity - pos
            )

            yield torch.from_numpy(
                np.array(
                    self.data[pos:pos+n],
                    copy=True
                )
            )

            offset += n

    def flush(self):
        self.data.flush()
