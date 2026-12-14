"""
Kiểm tra code tấn công chạy được với YOLO-CCA (module CCA thật) - chạy trên máy GPU.

  python check_cca.py                          # dựng YOLO-CCA từ yolocca/cfg/yolov7-cca.yaml (trọng số ngẫu nhiên)
  python check_cca.py weights/yoloCCA.pt       # kiểm tra checkpoint YOLO-CCA
  python check_cca.py --img-size 1024          # thử kích thước ảnh khác (đo VRAM)

Các bước: nạp qua model_loader (giống test.py / dct_attack.py) -> forward -> backward về ẢNH
-> báo định dạng, số lớp CCA, gradient có hợp lệ không, VRAM đỉnh.
"""
import argparse
import tempfile
import time
from pathlib import Path

import torch

from model_loader import THIRD_PARTY, detect_format, load_model, model_nc, use_repo


def build_random_ckpt(nc, out):
    """Dựng YOLO-CCA từ yaml và lưu giống train.py ({'model': model.half()}) để đi đúng đường nạp checkpoint."""
    repo = use_repo('yolocca')
    from models.yolo import Model  # noqa: import từ yolocca/
    model = Model(str(repo / 'cfg' / 'yolov7-cca.yaml'), ch=3, nc=nc)
    model.names = [f'class{i}' for i in range(nc)]
    torch.save({'model': model.half(), 'ema': None}, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('weights', nargs='?', default='', help='checkpoint YOLO-CCA (bỏ trống = dựng ngẫu nhiên)')
    ap.add_argument('--img-size', type=int, default=640)
    ap.add_argument('--nc', type=int, default=45)
    opt = ap.parse_args()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    weights = opt.weights
    if not weights:
        weights = build_random_ckpt(opt.nc, Path(tempfile.mkdtemp()) / 'yolocca_random.pt')
        print(f'Đã dựng YOLO-CCA ngẫu nhiên -> {weights}')

    fmt = detect_format(str(weights))
    print(f'Định dạng nhận diện: {fmt}' + ('' if fmt == 'yolocca' else '  <-- KHÔNG phải YOLO-CCA (không có module CCA)'))

    model = load_model(str(weights), device)
    n_cca = sum(type(m).__name__ in ('CCA', 'CCA1', 'CCA2') for m in model.modules())
    print(f'Số lớp: {model_nc(model)} | stride: {[int(s) for s in model.stride]} | số khối CCA: {n_cca} | '
          f'code: {THIRD_PARTY.get(fmt, "ultralytics")}')

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    x = torch.rand(1, 3, opt.img_size, opt.img_size, device=device, requires_grad=True)
    t = time.time()
    pred, _ = model(x)
    loss = pred[:, 4:].max(1)[0].sum()  # giống mục tiêu tấn công: kéo điểm lớp xuống
    loss.backward()
    dt = time.time() - t
    g = x.grad
    ok = g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    print(f'Đầu ra: {tuple(pred.shape)} (kỳ vọng [1, 4+nc, N]) | forward+backward {dt:.2f}s')
    print(f'Gradient về ảnh: {"OK" if ok else "LỖI"}' + (f' (|g| TB = {g.abs().mean().item():.3e})' if g is not None else ''))
    if device.type == 'cuda':
        print(f'VRAM đỉnh: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB ở img_size {opt.img_size}')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
