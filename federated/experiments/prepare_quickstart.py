"""Generate a tiny synthetic image collection and config for local protocol tests."""

import json
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    output = Path("outputs/quickstart")
    dataset = output / "images"
    for label, color in enumerate(((190, 30, 30), (30, 160, 30), (30, 30, 190))):
        folder = dataset / f"synthetic-color-{label}"
        folder.mkdir(parents=True, exist_ok=True)
        for sample in range(36):
            image = Image.new("RGB", (48, 48), (22, 22, 22))
            x, y = 4 + 4 * (sample % 6), 4 + 4 * (sample // 6)
            ImageDraw.Draw(image).rectangle((x, y, x + 16, y + 16), fill=color)
            image.save(folder / f"{sample:02}.png")

    reference = Path("federated/configs/config-http-validation.json")
    config = json.loads(reference.read_text(encoding="utf-8"))
    config.pop("duplicate_groups_file", None)
    config.update(dataset=dataset.as_posix(), output_dir=(output / "splits").as_posix(),
                  rounds=3, max_train_per_class=24, max_validation_per_class=6,
                  max_test_per_class=6, validation_fraction=1 / 6, test_fraction=1 / 6)
    path = output / "config.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Generated 108 synthetic images. Configuration: {path.as_posix()}")


if __name__ == "__main__":
    main()
