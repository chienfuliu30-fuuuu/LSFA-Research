import runpy
import itertools
import torch
import engine_fusion_pretrain as engine

MAX_STEPS = 300

original_train = engine.train_one_epoch


class LimitedLoader:
    def __init__(self, loader, limit):
        self.loader = loader
        self.limit = limit

    def __iter__(self):
        return itertools.islice(self.loader, self.limit)

    def __len__(self):
        # Preserve the original LR scheduler denominator
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)


def stress_train(model, data_loader, *args, **kwargs):
    print("\n===== BS4 STRESS TEST =====")
    print("Maximum steps:", MAX_STEPS)
    print("Original loader length:", len(data_loader))

    torch.cuda.reset_peak_memory_stats()

    result = original_train(
        model,
        LimitedLoader(data_loader, MAX_STEPS),
        *args,
        **kwargs
    )

    torch.cuda.synchronize()

    print("\n===== STRESS TEST RESULT =====")
    print("Peak allocated (MiB):",
          torch.cuda.max_memory_allocated() / 1024**2)
    print("Peak reserved (MiB):",
          torch.cuda.max_memory_reserved() / 1024**2)

    print("RGB bank sizes:",
          [len(q) for q in model.queue_rgb])

    print("XYZ bank sizes:",
          [len(q) for q in model.queue_point])

    print("Last loss components:",
          model.last_loss_components)

    print("BS4 Stress Test: SUCCESS")

    # Stop before saving an incomplete training checkpoint.
    raise SystemExit(0)


engine.train_one_epoch = stress_train

runpy.run_path("fusion_pretrain.py", run_name="__main__")
