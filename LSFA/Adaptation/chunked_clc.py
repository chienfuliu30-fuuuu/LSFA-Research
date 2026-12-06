import torch
import torch.nn.functional as F


class ChunkedContrastiveFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, temperature, tile_size, bidirectional):

        n = q.shape[0]
        T = float(temperature)

        assert q.ndim == 2
        assert q.shape == k.shape
        assert n > 0
        assert T > 0
        assert tile_size > 0

        with torch.autocast(
            device_type=q.device.type,
            enabled=False
        ):

            qf = q.float()
            kf = k.float()

            row_lse = torch.full(
                (n,), -float("inf"),
                device=q.device,
                dtype=torch.float32
            )

            col_lse = torch.full_like(
                row_lse, -float("inf")
            )

            diagonal = torch.empty_like(row_lse)

            # Forward: tiled similarity matrix
            for i in range(0, n, tile_size):

                ie = min(i + tile_size, n)
                qi = qf[i:ie]

                for j in range(0, n, tile_size):

                    je = min(j + tile_size, n)
                    kj = kf[j:je]

                    logits = (qi @ kj.T) / T

                    row_lse[i:ie] = torch.logaddexp(
                        row_lse[i:ie],
                        torch.logsumexp(logits, dim=1)
                    )

                    if bidirectional:

                        col_lse[j:je] = torch.logaddexp(
                            col_lse[j:je],
                            torch.logsumexp(logits, dim=0)
                        )

                    if i == j:

                        diagonal[i:ie] = logits.diagonal()

            if bidirectional:

                loss = T * (
                    row_lse.mean()
                    + col_lse.mean()
                    - 2.0 * diagonal.mean()
                )

            else:

                loss = 2.0 * T * (
                    row_lse - diagonal
                ).mean()

        ctx.save_for_backward(
            qf, kf, row_lse, col_lse
        )

        ctx.temperature = T
        ctx.tile_size = tile_size
        ctx.bidirectional = bidirectional
        ctx.q_dtype = q.dtype
        ctx.k_dtype = k.dtype

        return loss

    @staticmethod
    def backward(ctx, grad_output):

        q, k, row_lse, col_lse = ctx.saved_tensors

        T = ctx.temperature
        tile_size = ctx.tile_size
        bidirectional = ctx.bidirectional

        n = q.shape[0]

        with torch.autocast(
            device_type=q.device.type,
            enabled=False
        ):

            grad_q = torch.zeros_like(q)
            grad_k = torch.zeros_like(k)

            scale = grad_output.float() * (2.0 / n)

            for i in range(0, n, tile_size):

                ie = min(i + tile_size, n)
                qi = q[i:ie]

                for j in range(0, n, tile_size):

                    je = min(j + tile_size, n)
                    kj = k[j:je]

                    # Recompute logits
                    logits = (qi @ kj.T) / T

                    p_row = torch.exp(
                        logits - row_lse[i:ie, None]
                    )

                    if bidirectional:

                        p_col = torch.exp(
                            logits - col_lse[None, j:je]
                        )

                        g = 0.5 * (p_row + p_col)

                    else:

                        g = p_row

                    # Subtract positive-pair labels
                    if i == j:

                        g.diagonal().sub_(1.0)

                    g.mul_(scale)

                    grad_q[i:ie].add_(g @ kj)

                    grad_k[j:je].add_(g.T @ qi)

        return (
            grad_q.to(ctx.q_dtype),
            grad_k.to(ctx.k_dtype),
            None,
            None,
            None
        )


def chunked_contrastive_loss(
    q,
    k,
    temperature=1.0,
    tile_size=2048,
    bidirectional=False
):

    # Preserve original normalization
    q = F.normalize(q, dim=1)
    k = F.normalize(k, dim=1)

    return ChunkedContrastiveFunction.apply(
        q,
        k,
        temperature,
        tile_size,
        bidirectional
    )
