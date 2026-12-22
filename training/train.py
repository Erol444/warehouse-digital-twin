"""Train RF-DETR Nano on the full-circle Shift 02 release, then evaluate held-out cameras."""

import argparse
from pathlib import Path
import random
import time

import numpy as np
import torch
from rfdetr import RFDETRNano
from rfdetr.config import TrainConfig
from rfdetr.models import build_criterion_from_config

from frames import data, SIZE as S, NATIVE_SIZE, CLASSES as classes

B = 16


def reset(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("shift02"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Resume from epoch1.pth, unfreeze six DINOv2 blocks, train through epoch 5.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Test one optimizer step without writing checkpoints.",
    )
    return parser.parse_args()


def normalize(x):
    D = x.device
    mean = torch.tensor([0.485, 0.456, 0.406], device=D)
    std = torch.tensor([0.229, 0.224, 0.225], device=D)
    return ((x.float() / 255 - mean) / std).permute(0, 3, 1, 2).contiguous()


def step_batch(imgs, tg, idx, D):
    x = normalize(imgs[idx].to(D))
    t = [{k: v.clone() for k, v in tg[i].items()} for i in idx]
    if random.random() < 0.5:
        x = x.flip(3)
        for r in t:
            r["boxes"][:, 0] = 1 - r["boxes"][:, 0]
    if random.random() < 0.5:
        x = x.flip(2)
        for r in t:
            r["boxes"][:, 1] = 1 - r["boxes"][:, 1]
    if random.random() < 0.5:
        x = x.transpose(2, 3).contiguous()
        for r in t:
            r["boxes"] = r["boxes"][:, [1, 0, 3, 2]]
    x = (
        x * (0.78 + 0.55 * torch.rand(len(x), 1, 1, 1, device=D))
        - 0.32
        + 0.90 * torch.rand(len(x), 1, 1, 1, device=D)
    )
    return x, [{k: v.to(D) for k, v in r.items()} for r in t]


def setup(D):
    n = RFDETRNano(device=D, resolution=S)
    m = n.model.model
    # Initialize the two foreground logits from COCO person and truck. Keep the spare output.
    m.reorder_detection_head([1, 8, 0])
    n.model.args.num_classes = n.model_config.num_classes = 2
    n.model.args.class_names = classes
    n.model.args.pretrain_weights = "rf-detr-nano.pth"
    # Keep one query group and deterministic dropout. Gradients remain enabled.
    m = m.eval().to(D)
    m.backbone[0].encoder.requires_grad_(False)
    crit, _ = build_criterion_from_config(n.model_config, TrainConfig(dataset_dir="."))
    crit = crit.to(D).eval()
    return n, m, crit


def save(m, ctx, e, base):
    path = base / f"epoch{e}.pth"
    tmp = path.with_suffix(".temp")
    torch.save(
        dict(
            model={k: v.cpu() for k, v in m.state_dict().items()},
            args=ctx.model.args,
            epoch=e,
            class_names=classes,
        ),
        tmp,
    )
    tmp.replace(path)


@torch.no_grad()
def val(m, imgs, e, D, base):
    preds = []
    for batch in imgs.split(B):
        y = m(normalize(batch.to(D)))
        score, cls = y["pred_logits"][..., :2].sigmoid().max(-1)
        preds.append(
            torch.cat(
                [y["pred_boxes"] * NATIVE_SIZE, score[..., None], cls[..., None]], -1
            )
            .cpu()
            .numpy()
        )
    np.savez(base / f"val{e}.npz", pred=np.concatenate(preds))


def main():
    args = arguments()
    torch.set_num_threads(3)
    reset(174)
    D = args.device
    base = args.out
    base.mkdir(parents=True, exist_ok=True)
    start = time.time()
    n, m, crit = setup(D)
    print("setup", time.time() - start, m.class_embed)
    vimgs, _ = data(args.data / "valid")
    imgs, tg = data(args.data / "train")
    print("data", time.time() - start, len(tg))
    opt = torch.optim.AdamW(
        [
            dict(
                params=[
                    p
                    for k, p in m.named_parameters()
                    if p.requires_grad and "class_embed" not in k
                ],
                lr=0.0001,
            ),
            dict(
                params=[
                    p
                    for k, p in m.named_parameters()
                    if p.requires_grad and "class_embed" in k
                ],
                lr=0.0006,
            ),
        ],
        weight_decay=0.0001,
        foreach=False,
    )
    if args.refine:
        m.load_state_dict(
            torch.load(base / "epoch1.pth", weights_only=False, map_location="cpu")[
                "model"
            ]
        )
        layers = m.backbone[0].encoder.encoder.encoder.layer[-6:]
        layers.requires_grad_(True)
        print("unfrozen encoder", sum(q.numel() for q in layers.parameters()))
        opt.add_param_group(dict(params=layers.parameters(), lr=0.00006))
        reset(2077)
        epochs = range(2, 6)
    else:
        epochs = range(1, 2)
    for epoch in epochs:
        if epoch == 4:
            for g in opt.param_groups:
                g["lr"] *= 0.45
        if epoch == 5:
            for g in opt.param_groups:
                g["lr"] *= 0.35
        ix = np.random.permutation(len(tg)).reshape(-1, B)
        losses = []
        for i, idx in enumerate(ix):
            x, t = step_batch(imgs, tg, idx, D)
            y = m(x)
            loss = crit(y, t)
            total = sum(
                v * crit.weight_dict[k]
                for k, v in loss.items()
                if k in crit.weight_dict
            )
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 0.5)
            opt.step()
            losses.append(total.detach().item())
            assert np.isfinite(losses[-1])
            if i in [0, 4] or i % 25 == 24:
                print(
                    epoch,
                    i + 1,
                    np.mean(losses[-25:]),
                    "elapsed",
                    round(time.time() - start, 2),
                )
            if args.smoke:
                return
        save(m, n, epoch, base)
        val(m, vimgs, epoch, D, base)
        print("saved epoch", epoch, "elapsed", time.time() - start)


if __name__ == "__main__":
    main()
