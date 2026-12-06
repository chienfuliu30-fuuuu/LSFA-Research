import math


def adjust_learning_rate_update(
    optimizer,
    epoch,
    data_iter_step,
    steps_per_epoch,
    args
):

    updates_per_epoch = math.ceil(
        steps_per_epoch / args.accum_iter
    )

    update_idx = (
        epoch * updates_per_epoch
        + data_iter_step // args.accum_iter
    )

    warmup_updates = (
        args.warmup_epochs * updates_per_epoch
    )

    total_updates = (
        args.epochs * updates_per_epoch
    )

    if update_idx < warmup_updates:

        lr = args.lr * (
            update_idx + 1
        ) / max(1, warmup_updates)

    else:

        progress = (
            update_idx - warmup_updates
        ) / max(
            1,
            total_updates - warmup_updates
        )

        progress = min(max(progress, 0.0), 1.0)

        lr = args.min_lr + (
            args.lr - args.min_lr
        ) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    for group in optimizer.param_groups:

        group["lr"] = lr * group.get(
            "lr_scale", 1.0
        )

    print(
        f"[LR Update] "
        f"Update={update_idx + 1}/{total_updates}, "
        f"LR={lr:.10f}"
    )

    return lr
