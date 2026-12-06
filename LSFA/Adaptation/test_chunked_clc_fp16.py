GRAD_SCALE = 65536.0
import torch
import torch.nn.functional as F

from chunked_clc import chunked_contrastive_loss


torch.manual_seed(0)

torch.backends.cuda.matmul.allow_tf32 = False


def dense_loss(q, k, T, bidirectional):

    q = F.normalize(q, dim=1)
    k = F.normalize(k, dim=1)

    logits = torch.einsum(
        "nc,mc->nm", q, k
    ) / T

    labels = torch.arange(
        q.shape[0], device=q.device
    )

    loss = F.cross_entropy(logits, labels)

    if bidirectional:

        loss = (
            loss
            + F.cross_entropy(logits.T, labels)
        ) / 2.0

    return loss * (2.0 * T)


def relative_error(a, b):

    a = a.float()
    b = b.float()

    return (
        (a - b).norm()
        / a.norm().clamp_min(1e-12)
    ).item()


def run_test(n, dim, T, tile, amp, bidirectional):

    q = torch.randn(
        n, dim,
        device="cuda",
        dtype=torch.float16
    )
    k = torch.randn(
        n, dim,
        device="cuda",
        dtype=torch.float16
    )

    q1 = q.clone().requires_grad_(True)
    k1 = k.clone().requires_grad_(True)

    q2 = q.clone().requires_grad_(True)
    k2 = k.clone().requires_grad_(True)

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=amp
    ):

        l1 = dense_loss(
            q1, k1, T, bidirectional
        )

        l2 = chunked_contrastive_loss(
            q2, k2,
            temperature=T,
            tile_size=tile,
            bidirectional=bidirectional
        )

    # Test scaled gradients under AMP
    scale = GRAD_SCALE

    (l1 * scale).backward()
    (l2 * scale).backward()

    loss_error = relative_error(l1, l2)
    q_error = relative_error(q1.grad, q2.grad)
    k_error = relative_error(k1.grad, k2.grad)

    print("\n" + "=" * 60)
    print("N:", n)
    print("Feature dim:", dim)
    print("Temperature:", T)
    print("Tile size:", tile)
    print("AMP:", amp)
    print("Bidirectional:", bidirectional)

    print("Dense Loss:", l1.item())
    print("Chunked Loss:", l2.item())

    print("Loss relative error:", loss_error)
    print("Q gradient relative error:", q_error)
    print("K gradient relative error:", k_error)

    assert torch.isfinite(l2)
    assert torch.isfinite(q2.grad).all()
    assert torch.isfinite(k2.grad).all()

    loss_tol = 1e-3 if amp else 1e-5
    grad_tol = 2e-2 if amp else 1e-4

    assert loss_error < loss_tol
    assert q_error < grad_tol
    assert k_error < grad_tol

    print("TEST: SUCCESS")


for amp in [True]:

    for bidirectional in [False, True]:

        for T in [1.0, 0.1]:

            run_test(
                n=2053,
                dim=512,
                T=T,
                tile=512,
                amp=amp,
                bidirectional=bidirectional
            )

print("\nALL CHUNKED CLC TESTS: SUCCESS")
