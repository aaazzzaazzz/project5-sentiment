"""Cache frozen ViT features in manifest order. No task labels are used."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torchvision.models import ViT_B_32_Weights, vit_b_32

from dataset import load


@torch.inference_mode()
def extract(archive, output, batch_size=48):
    ids, _, _ = load(archive)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = ViT_B_32_Weights.IMAGENET1K_V1
    preprocess = weights.transforms()
    model = vit_b_32(weights=weights)
    model.heads = torch.nn.Identity()
    model.eval().to(device)
    print(device, weights, flush=True)
    hashes, center, averaged = [], [], []
    with ZipFile(archive) as z:
        for start in range(0, len(ids), batch_size):
            batch = []
            for key in ids[start:start + batch_size]:
                raw = z.read(f"project5/data/{key}.jpg")
                hashes.append(sha256(raw).hexdigest())
                with Image.open(BytesIO(raw)) as im:
                    batch.append(preprocess(im.convert("RGB")))
            x = torch.stack(batch).to(device)
            h = model(x)
            center.append(h.cpu().numpy())
            averaged.append(((h + model(x.flip(-1))) * 0.5).cpu().numpy())
            if start % (batch_size * 10) == 0:
                print(len(hashes), "/", len(ids), flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez(output, ids=ids, hashes=hashes, center=np.vstack(center),
             averaged=np.vstack(averaged))
    print(output, len(ids), "images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--out", type=Path, default=Path("outputs/vision.npz"))
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()
    extract(args.archive, args.out, args.batch_size)
