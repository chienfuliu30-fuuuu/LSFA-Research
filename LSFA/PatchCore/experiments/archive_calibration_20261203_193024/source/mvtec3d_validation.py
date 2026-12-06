from pathlib import Path

from torch.utils.data import DataLoader

from data.mvtec3d import MVTec3D, MVTec3DTest


def index_files(folder, suffix):

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    result = {}

    for path in sorted(folder.glob(f"*{suffix}")):

        if path.stem in result:
            raise RuntimeError(
                f"Duplicate sample: {path}"
            )

        result[path.stem] = str(path)

    if not result:
        raise RuntimeError(
            f"No files found: {folder}"
        )

    return result


class MVTec3DValidation(MVTec3DTest):

    def __init__(self, class_name, img_size=224):

        # Use the original preprocessing configuration.
        MVTec3D.__init__(
            self,
            split="validation",
            class_name=class_name,
            img_size=img_size
        )

        root = Path(self.img_path)

        defect_dirs = {
            p.name for p in root.iterdir()
            if p.is_dir()
        }

        if defect_dirs != {"good"}:
            raise RuntimeError(
                f"Unexpected validation folders: "
                f"{defect_dirs}"
            )

        good = root / "good"

        rgb = index_files(
            good / "rgb", ".png"
        )

        xyz = index_files(
            good / "xyz", ".tiff"
        )

        if set(rgb) != set(xyz):

            missing_rgb = sorted(
                set(xyz) - set(rgb)
            )

            missing_xyz = sorted(
                set(rgb) - set(xyz)
            )

            raise RuntimeError(
                f"{class_name}: "
                f"Missing RGB={missing_rgb}, "
                f"Missing XYZ={missing_xyz}"
            )

        names = sorted(rgb)

        self.img_paths = [
            (rgb[name], xyz[name])
            for name in names
        ]

        # All validation samples are normal.
        self.labels = [0] * len(names)

        # Inherited __getitem__ creates zero masks.
        self.gt_paths = [0] * len(names)


def get_validation_loader(
    class_name,
    img_size=224,
    num_workers=0
):

    dataset = MVTec3DValidation(
        class_name=class_name,
        img_size=img_size
    )

    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=True
    )
