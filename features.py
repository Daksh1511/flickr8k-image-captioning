"""Frozen ResNet-18 embeddings. Raw files, labels and features stay local."""

import hashlib, io, sys
from pathlib import Path
from urllib.request import urlretrieve
import pyarrow.parquet as pq
import torch
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image

REV = "56f58c967835f7c508d684f36bd7897cca9d7634"
FILES = [
    "train-00000-of-00002-2f8f6bfa852eac4b",
    "train-00001-of-00002-2173151d8cd6c7fb",
    "validation-00000-of-00001-7025a2b596f14b7b",
    "test-00000-of-00001-42a2661d12c73e48",
]


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def encoder():
    weights = ResNet18_Weights.DEFAULT
    net = resnet18(weights=weights)
    net.fc = torch.nn.Identity()
    return net.eval().to(device()), weights.transforms()


@torch.inference_mode()
def main(root):
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    net, prep = encoder()
    seen = set()
    for split, n in [("train", 5999), ("validation", 1000), ("test", 1000)]:
        rows, features = [], []
        for stem in FILES:
            if not stem.startswith(split):
                continue
            path = root / (stem + ".parquet")
            if not path.exists():
                tmp = path.with_suffix(".partial")
                urlretrieve(
                    f"https://huggingface.co/datasets/jxie/flickr8k/resolve/{REV}/data/{path.name}",
                    tmp,
                )
                tmp.rename(path)
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
                inputs = []
                for r in batch.to_pylist():
                    data = r["image"]["bytes"]
                    name = r["image"]["path"]
                    sig = hashlib.sha256(data).hexdigest()
                    if split == "train" and sig in seen:
                        continue
                    assert name not in seen and sig not in seen
                    seen.update([name, sig])
                    inputs.append(prep(Image.open(io.BytesIO(data)).convert("RGB")))
                    rows.append([r[f"caption_{i}"] for i in range(5)])
                features.append(net(torch.stack(inputs).to(device())).cpu())
                if len(rows) % 640 == 0:
                    print(split, len(rows), flush=True)
        assert len(rows) == n
        torch.save((torch.cat(features), rows), root / (split + ".pt"))
        print(split, len(rows), "images", device(), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
