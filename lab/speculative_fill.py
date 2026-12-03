"""Optional masked speculative completion model.

This model is intentionally separate from Lada. It is trained on exported
clean/mosaic clip pairs and is only allowed to change the supplied mask.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


class SpeculativeNet(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(4, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(width, 3, 3, padding=1),
        )

    def forward(self, image, mask):
        residual = self.body(torch.cat((image, mask), dim=1))
        return (image + residual).clamp(0, 1)


def _read_video(path: Path, limit: int | None = None):
    cap = cv2.VideoCapture(str(path)); frames = []
    try:
        while limit is None or len(frames) < limit:
            ok, frame = cap.read()
            if not ok: break
            frames.append(frame)
    finally:
        cap.release()
    return frames


def _mask_from_meta(meta, index, shape):
    h, w = shape[:2]; mask = np.zeros((h, w), np.uint8)
    shape_info = (meta.get('shapes') or [None])[index] if index < len(meta.get('shapes') or []) else None
    if shape_info:
        from lab.roi_shapes import mask_for
        mask = np.asarray(mask_for(shape_info, h, w), dtype=np.uint8)
    return mask


def _pairs(root: Path, split: str):
    import json
    meta_dir = root / split / 'meta'
    for meta_path in sorted(meta_dir.glob('*.json')):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        stem = meta_path.stem
        gt_path = root / split / 'gt' / (stem + '.avi')
        lq_path = root / split / 'lq' / (stem + '.avi')
        if gt_path.is_file() and lq_path.is_file():
            yield meta, lq_path, gt_path


def _assert_disjoint_sources(root: Path):
    import json
    sources = {}
    for split in ('train', 'val'):
        for path in (root / split / 'meta').glob('*.json'):
            source = Path(json.loads(path.read_text(encoding='utf-8'))['source']).resolve()
            if source in sources and sources[source] != split:
                raise ValueError(f'源视频同时出现在 train 和 val：{source}')
            sources[source] = split


def train(root: Path, output: Path, epochs=2, lr=2e-4, device='cuda', split='train', lada_model=None, init_from=None):
    _assert_disjoint_sources(root)
    device = torch.device(device if device == 'cpu' or torch.cuda.is_available() else 'cpu')
    if lada_model is None:
        lada_model = Path(__file__).resolve().parents[1] / 'models' / 'pretrained' / 'lada_mosaic_restoration_model_generic_v1.2.pth'
    from lab.infer_image import load_model as load_lada
    lada = load_lada(str(lada_model), fp16=device.type == 'cuda', device=str(device))
    model = SpeculativeNet().to(device)
    if init_from:
        data = torch.load(init_from, map_location=device, weights_only=False)
        state = data.get('state_dict', data)
        model.load_state_dict(state, strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    pairs = list(_pairs(root, split))
    if not pairs: raise ValueError(f'没有找到 {split} 的标注切片。')
    model.train(); seen = 0
    for _ in range(int(epochs)):
        for meta, lq_path, gt_path in pairs:
            lq_frames, gt_frames = _read_video(lq_path), _read_video(gt_path)
            for i, (lq, gt) in enumerate(zip(lq_frames, gt_frames)):
                mask = _mask_from_meta(meta, i, lq.shape)
                if not mask.any(): continue
                if lada is not None:
                    ys, xs = np.where(mask > 0)
                    lq, _ = __import__('lab.infer_image', fromlist=['restore_region']).restore_region(
                        lada, lq, mask, (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)), fp16=device.type == 'cuda')
                x = torch.from_numpy(cv2.cvtColor(lq, cv2.COLOR_BGR2RGB)).permute(2,0,1).float().div(255).unsqueeze(0).to(device)
                y = torch.from_numpy(cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)).permute(2,0,1).float().div(255).unsqueeze(0).to(device)
                m = torch.from_numpy(mask).float().div(255).unsqueeze(0).unsqueeze(0).to(device)
                pred = model(x, m)
                loss = ((pred - y).abs() * m).sum() / (m.sum() * 3).clamp_min(1)
                opt.zero_grad(); loss.backward(); opt.step(); seen += 1
    model.eval()
    val_loss = lada_val_l1 = None
    val_frames = 0
    val_pairs = list(_pairs(root, 'val'))
    if val_pairs:
        error_totals = torch.zeros(2, dtype=torch.float64, device=device)
        with torch.inference_mode():
            for meta, lq_path, gt_path in val_pairs:
                for i, (lq, gt) in enumerate(zip(_read_video(lq_path), _read_video(gt_path))):
                    mask = _mask_from_meta(meta, i, lq.shape)
                    if not mask.any(): continue
                    ys, xs = np.where(mask > 0)
                    lq, _ = __import__('lab.infer_image', fromlist=['restore_region']).restore_region(
                        lada, lq, mask, (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)), fp16=device.type == 'cuda')
                    x = torch.from_numpy(cv2.cvtColor(lq, cv2.COLOR_BGR2RGB)).permute(2,0,1).float().div(255).unsqueeze(0).to(device)
                    y = torch.from_numpy(cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)).permute(2,0,1).float().div(255).unsqueeze(0).to(device)
                    m = torch.from_numpy(mask).float().div(255).unsqueeze(0).unsqueeze(0).to(device)
                    normalizer = (m.sum() * 3).clamp_min(1)
                    base_error = ((x - y).abs() * m).sum() / normalizer
                    post_error = ((model(x, m) - y).abs() * m).sum() / normalizer
                    error_totals += torch.stack((base_error, post_error))
                    val_frames += 1
        if val_frames:
            lada_val_l1, val_loss = (error_totals / val_frames).tolist()
            print(f'掩膜内平均绝对误差（{val_frames} 个验证帧，越低越好） '
                  f'纯 Lada {lada_val_l1:.6f}，开启推测补全 {val_loss:.6f}')
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'width': 32, 'samples': seen,
                'val_l1': val_loss, 'val_lada_l1': lada_val_l1, 'val_frames': val_frames}, output)
    return seen, val_loss


def load(path: str | Path, device='cpu'):
    device = torch.device(device if device == 'cpu' or torch.cuda.is_available() else 'cpu')
    data = torch.load(path, map_location=device, weights_only=False)
    model = SpeculativeNet(width=int(data.get('width', 32))).to(device)
    model.load_state_dict(data['state_dict']); model.eval()
    return model


def apply(model, image_bgr: np.ndarray, mask: np.ndarray, strength=100):
    if not mask.any() or not 0 <= strength <= 100: raise ValueError('推测补全强度必须在 0..100。')
    device = next(model.parameters()).device
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2,0,1).float().div(255).unsqueeze(0).to(device)
    m = torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    with torch.inference_mode(): out = model(x, m)[0].permute(1,2,0).cpu().numpy()
    pred = cv2.cvtColor(np.clip(out*255,0,255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    a = (mask.astype(np.float32)/255.0 * (strength/100.0))[...,None]
    return np.clip(image_bgr.astype(np.float32)*(1-a)+pred.astype(np.float32)*a,0,255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description='Train optional speculative completion model')
    ap.add_argument('--data-root', required=True); ap.add_argument('--output', required=True)
    ap.add_argument('--epochs', type=int, default=2); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--device', default='cuda'); ap.add_argument('--lada-model', default=None); ap.add_argument('--init', default=None)
    args = ap.parse_args()
    n, val = train(Path(args.data_root), Path(args.output), args.epochs, args.lr, args.device, lada_model=args.lada_model, init_from=args.init)
    print(f'完成推测补全训练：{n} 个带标注帧，val L1={val if val is not None else "n/a"}，权重已保存到 {args.output}')


if __name__ == '__main__': main()
