import itertools
import resource
from pathlib import Path

import torch

import fusion_pretrain_r1_ifc as r1

assert r1.LOCAL_IFC_CHECKPOINT

print("[IFC] Activation Checkpointing Enabled")
from models.models_r1_sdpa import Block as SDPABlock


MAX_STEPS = 128

# Only replace Attention implementation.
r1.Block = SDPABlock

torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)

original_train = r1.train_one_epoch


class DiagnosticComplete(Exception):
    pass


class LimitedLoader:

    def __init__(self, loader, model, scaler, counters):

        self.loader = loader
        self.model = model
        self.scaler = scaler
        self.counters = counters

    def __len__(self):

        # Preserve original LR schedule denominator.
        return len(self.loader)

    def __iter__(self):

        for step, batch in enumerate(
            itertools.islice(self.loader, MAX_STEPS),
            start=1
        ):

            yield batch

            if step % 16 == 0 or step in [1, 60, 128]:

                torch.cuda.synchronize()

                print(
                    f"[Stress] Step={step}/{MAX_STEPS}, "
                    f"Allocated="
                    f"{torch.cuda.memory_allocated()/1024**2:.2f} MiB, "
                    f"PeakAllocated="
                    f"{torch.cuda.max_memory_allocated()/1024**2:.2f} MiB, "
                    f"PeakReserved="
                    f"{torch.cuda.max_memory_reserved()/1024**2:.2f} MiB, "
                    f"CPU_RSS="
                    f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2:.3f} GiB, "
                    f"AMPScale={self.scaler._scaler.get_scale()}, "
                    f"OptimizerSteps={self.counters['updates']}, "
                    f"IFCActiveBatches={self.counters['active_batches']}, "
                    f"IFCActiveSamples={self.counters['active_samples']}"
                )

                print(
                    "RGB Queue:",
                    [len(q) for q in self.model.queue_rgb]
                )

                print(
                    "XYZ Queue:",
                    [len(q) for q in self.model.queue_point]
                )


def diagnostic_train(
    model,
    data_loader,
    optimizer,
    device,
    epoch,
    loss_scaler,
    **kwargs
):

    assert epoch == 0
    assert len(data_loader) == 332

    assert isinstance(model.rgb_mlp[0], SDPABlock)
    assert isinstance(model.xyz_mlp[0], SDPABlock)

    counters = {
        "updates": 0,
        "active_batches": 0,
        "active_samples": 0
    }

    def count_update(opt, args, kwargs):

        counters["updates"] += 1

    def count_ifc(module, inputs):

        labels = inputs[-1]

        active = sum(
            module.start_iteration <= 1
            and len(module.queue_rgb[int(c)])
            >= module.banksize - 100
            for c in labels
        )

        counters["active_samples"] += active

        if active > 0:

            counters["active_batches"] += 1

    optimizer_hook = optimizer.register_step_post_hook(
        count_update
    )

    model_hook = model.register_forward_pre_hook(
        count_ifc
    )

    print("===== R1 JOINT STRESS TEST =====")
    print("Dataset iterations:", len(data_loader))
    print("Diagnostic iterations:", MAX_STEPS)
    print("Initial AMP scale:", loss_scaler._scaler.get_scale())

    torch.cuda.reset_peak_memory_stats()

    limited_loader = LimitedLoader(
        data_loader,
        model,
        loss_scaler,
        counters
    )

    try:

        original_train(
            model,
            limited_loader,
            optimizer,
            device,
            epoch,
            loss_scaler,
            **kwargs
        )

    finally:

        optimizer_hook.remove()
        model_hook.remove()

    print("===== FINAL STRESS RESULTS =====")
    print("Optimizer step calls:", counters["updates"])
    print("IFC active batches:", counters["active_batches"])
    print("IFC active samples:", counters["active_samples"])

    print(
        "Final AMP scale:",
        loss_scaler._scaler.get_scale()
    )

    print(
        "Peak allocated GiB:",
        torch.cuda.max_memory_allocated()/1024**3
    )

    print(
        "Peak reserved GiB:",
        torch.cuda.max_memory_reserved()/1024**3
    )

    print(
        "Peak CPU RSS GiB:",
        resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss/1024**2
    )

    # Stop before original main saves an epoch checkpoint.
    raise DiagnosticComplete


r1.train_one_epoch = diagnostic_train

if __name__ == "__main__":

    args = r1.get_args_parser().parse_args()

    assert args.batch_size == 8
    assert args.accum_iter == 16
    assert args.epochs == 100

    Path(args.output_dir).mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        r1.main(args)

    except DiagnosticComplete:

        print("R1 JOINT STRESS TEST SUCCESS")

    else:

        raise RuntimeError(
            "Diagnostic did not stop as expected"
        )
