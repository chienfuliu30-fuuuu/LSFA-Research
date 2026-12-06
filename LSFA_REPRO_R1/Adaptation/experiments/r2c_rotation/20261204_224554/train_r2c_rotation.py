from pathlib import Path
import resource

import torch

import fusion_pretrain_r1_ifc as r1

from models.models_r1_sdpa import Block as SDPABlock


# Enable only the validated memory optimizations.
r1.Block = SDPABlock
r1.LOCAL_IFC_CHECKPOINT = True

torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)

from engine_fusion_pretrain_r2c import (
    train_one_epoch as original_train
)


def monitored_train(
    model,
    data_loader,
    optimizer,
    device,
    epoch,
    loss_scaler,
    **kwargs
):

    assert len(data_loader) == 332

    assert isinstance(model.rgb_mlp[0], SDPABlock)
    assert isinstance(model.xyz_mlp[0], SDPABlock)

    updates = 0

    def count_update(opt, args, kwargs):

        nonlocal updates

        updates += 1

    hook = optimizer.register_step_post_hook(
        count_update
    )

    torch.cuda.reset_peak_memory_stats()

    print(f"===== R1 EPOCH {epoch + 1}/2 =====")

    try:

        stats = original_train(
            model,
            data_loader,
            optimizer,
            device,
            epoch,
            loss_scaler,
            **kwargs
        )

    finally:

        hook.remove()

    torch.cuda.synchronize()

    print("===== R1 EPOCH SUMMARY =====")

    print("Epoch:", epoch + 1)
    print("Training stats:", stats)
    print("Optimizer step calls:", updates)
    print("AMP scale:", loss_scaler._scaler.get_scale())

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

    print(
        "RGB Queue:",
        [len(q) for q in model.queue_rgb]
    )

    print(
        "XYZ Queue:",
        [len(q) for q in model.queue_point]
    )

    writer = kwargs.get("log_writer")

    if writer is not None:

        writer.add_scalar(
            "epoch/average_loss",
            stats["loss"],
            epoch
        )

        writer.add_scalar(
            "epoch/peak_gpu_allocated_gib",
            torch.cuda.max_memory_allocated()/1024**3,
            epoch
        )

        writer.add_scalar(
            "epoch/optimizer_steps",
            updates,
            epoch
        )

        writer.flush()

    return stats


r1.train_one_epoch = monitored_train


if __name__ == "__main__":

    args = r1.get_args_parser().parse_args()

    assert args.batch_size == 8
    assert args.accum_iter == 16
    assert args.epochs == 100
    assert args.start_epoch == 0

    Path(args.output_dir).mkdir(
        parents=True,
        exist_ok=True
    )

    Path("savemodelnew").mkdir(
        parents=True,
        exist_ok=True
    )

    print("===== R2-C FINAL CONFIGURATION =====")
    print("Attention: SDPA")
    print("CLC: Original Dense")
    print("IFC: Dense + Activation Checkpointing")
    print("Queue: Original List")
    print("Actual epochs: 2")
    print("Scheduler epochs: 100")

    r1.main(args)

    print("R2-C FINAL TRAINING SUCCESS")
