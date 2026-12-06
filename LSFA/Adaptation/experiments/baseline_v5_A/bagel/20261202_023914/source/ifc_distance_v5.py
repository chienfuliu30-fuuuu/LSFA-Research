import torch


def nearest_distance(query, queue, chunk_size=4096):

    if len(queue) == 0:
        raise RuntimeError("Empty IFC queue")

    with torch.cuda.amp.autocast(enabled=False):

        x = query.float()

        with torch.no_grad():

            best_dist = torch.full(
                (x.shape[0],),
                float("inf"),
                device=x.device
            )

            best_feature = torch.zeros_like(x)

            xx = x.square().sum(
                dim=1, keepdim=True
            )

            for chunk in queue.chunks(chunk_size):

                y = chunk.to(
                    device=x.device,
                    dtype=torch.float32
                )

                yy = y.square().sum(
                    dim=1
                ).unsqueeze(0)

                dist = xx + yy

                dist.addmm_(
                    x, y.T,
                    beta=1,
                    alpha=-2
                )

                dist = dist.clamp(
                    min=1e-12, max=50
                ).sqrt()

                values, indices = dist.min(dim=1)

                better = values < best_dist

                best_dist[better] = values[better]

                best_feature[better] = (
                    y[indices[better]]
                )

        # Recompute selected distances with gradients.
        squared = (
            x.square().sum(dim=1)
            + best_feature.square().sum(dim=1)
            - 2 * (x * best_feature).sum(dim=1)
        )

        return squared.clamp(
            min=1e-12, max=50
        ).sqrt()
