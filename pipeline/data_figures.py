"""Headless preparation diagnostics using the training partition only."""

import math

import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_pil_image


def _distribution(path, counts, first, second):
    image = Image.new("RGB", (1080, 430), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 12), "Images per class (log scale)", fill="black", font_size=20)
    colors = ("#275388", "#c84d12")
    step = 1000 / len(counts[first])
    maximum = max(counts[first] + counts[second])

    def height(count):
        return 352 - 292 * math.log10(count) / math.ceil(math.log10(maximum))

    for power in range(math.ceil(math.log10(maximum)) + 1):
        y = height(10**power)
        draw.text((48, y), str(10**power), fill="black", anchor="rm", font_size=14)
        draw.line((60, y, 1060, y), fill="#dddddd")
    for series, (key, color) in enumerate(zip((first, second), colors)):
        draw.text((690 + series * 180, 14), key.title(), fill=color, font_size=18)
        for i, count in enumerate(counts[key]):
            x = 60 + step * (i + series / 2)
            draw.rectangle((x, height(count), x + step / 2 - 1, 370), fill=color)
            if series == 0 and i % max(1, len(counts[key]) // 20) == 0:
                draw.text((x + step / 2, 383), str(i), anchor="mt", fill="black", font_size=13)
    draw.text((560, 407), "Class index", anchor="mt", fill="black", font_size=15)
    image.save(path)


def save_figures(folder, training, metadata):
    counts = metadata["class_counts"]
    _distribution(folder / "retention.png", counts, "original", "retained")
    _distribution(folder / "split.png", counts, "train", "validation")
    preview = Image.new("RGB", (960, 280), "white")
    draw = ImageDraw.Draw(preview)
    mean = torch.tensor(metadata["mean"])[:, None, None]
    std = torch.tensor(metadata["std"])[:, None, None]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(metadata["data_seed"])
        for row, title in enumerate(("Original", "Augmented")):
            draw.text((8, 60 + row * 140), title, fill="black", font_size=18)
            for i in range(6):
                if row == 0:
                    sample = Image.fromarray(training.images[i])
                else:
                    tensor, _ = training[i]
                    sample = to_pil_image((tensor * std + mean).clamp(0, 1))
                preview.paste(sample.resize((128, 128), Image.Resampling.NEAREST),
                              (130 + i * 138, 6 + row * 140))
    preview.save(folder / "augmentation.png")
