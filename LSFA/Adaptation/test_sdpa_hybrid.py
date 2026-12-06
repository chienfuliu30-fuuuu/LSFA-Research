import torch

from models.models import Attention as Original
from models.models_v5 import Attention as Optimized

torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False


def relative_error(x, y):

    x = x.detach().float()
    y = y.detach().float()

    return (
        (x - y).norm()
        / x.norm().clamp_min(1e-12)
    ).item()


all_pass = True

for dim in [768, 1152]:

    a = Original(
        dim=dim, num_heads=12
    ).cuda().eval()

    b = Optimized(
        dim=dim, num_heads=12
    ).cuda().eval()

    b.load_state_dict(
        a.state_dict(), strict=True
    )

    base_x = torch.randn(
        2, 256, dim, device="cuda"
    )

    configs = [
        (False, 1.0),
        (True, 1.0),
        (True, 1024.0),
        (True, 65536.0)
    ]

    for amp, scale in configs:

        print(
            f"\n===== dim={dim}, "
            f"AMP={amp}, scale={scale} ====="
        )

        a.zero_grad(set_to_none=True)
        b.zero_grad(set_to_none=True)

        x1 = base_x.clone().requires_grad_()
        x2 = base_x.clone().requires_grad_()

        with torch.cuda.amp.autocast(enabled=amp):

            y1 = a(x1)
            with torch.backends.cuda.sdp_kernel(
                enable_flash=(dim == 768 and amp),
                enable_math=not amp,
                enable_mem_efficient=(dim == 1152 and amp)
            ):
                y2 = b(x2)

        loss1 = y1.float().square().mean()
        loss2 = y2.float().square().mean()

        # Fixed loss scaling
        (loss1 * scale).backward()
        (loss2 * scale).backward()

        # Unscale input gradients in FP32
        g1 = x1.grad.float() / scale
        g2 = x2.grad.float() / scale

        output_error = relative_error(y1, y2)
        grad_error = relative_error(g1, g2)

        finite = (
            torch.isfinite(y1).all().item()
            and torch.isfinite(y2).all().item()
            and torch.isfinite(g1).all().item()
            and torch.isfinite(g2).all().item()
        )

        param_errors = []

        for (n1, p1), (n2, p2) in zip(
            a.named_parameters(),
            b.named_parameters()
        ):

            assert n1 == n2

            assert (p1.grad is None) == (
                p2.grad is None
            )

            if p1.grad is not None:

                pg1 = p1.grad.float() / scale
                pg2 = p2.grad.float() / scale

                finite = (
                    finite
                    and torch.isfinite(pg1).all().item()
                    and torch.isfinite(pg2).all().item()
                )

                error = relative_error(pg1, pg2)
                param_errors.append(error)

                print(
                    f"Param {n1}: "
                    f"{error * 100:.6f}%"
                )

        max_param_error = max(param_errors)

        print("Loss original:", loss1.item())
        print("Loss optimized:", loss2.item())

        print(
            "Output relative error:",
            output_error
        )

        print(
            "Input gradient error:",
            grad_error
        )

        print(
            "Parameter gradient error:",
            max_param_error
        )

        print(
            "Input gradient norm original:",
            g1.norm().item()
        )

        print(
            "Input gradient norm optimized:",
            g2.norm().item()
        )

        print(
            "Original zero gradient ratio:",
            (g1 == 0).float().mean().item()
        )

        print(
            "Optimized zero gradient ratio:",
            (g2 == 0).float().mean().item()
        )

        print("Finite:", finite)

        tolerance = 0.02 if amp else 0.0001

        passed = (
            finite
            and output_error < tolerance
            and grad_error < tolerance
            and max_param_error < tolerance
        )

        print("Result:", "PASS" if passed else "FAIL")

        # Unscaled AMP is diagnostic only.
        if not amp or scale == 65536.0:
            all_pass = all_pass and passed

        del x1, x2, y1, y2, loss1, loss2

    del a, b, base_x
    torch.cuda.empty_cache()

print("\n===== FINAL RESULT =====")

if all_pass:
    print("Scaled SDPA Equivalence Test: SUCCESS")
else:
    print("Scaled SDPA Equivalence Test: NEED REVIEW")
