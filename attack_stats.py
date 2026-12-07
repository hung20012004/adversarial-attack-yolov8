"""
Thống kê dùng chung cho test.py (thống kê từng vòng) và auto_attack.py (thống kê từng cấu hình).

- per-image CSV  : <exp>/results/attack_summary.csv   (1 dòng / ảnh, ghi ngay khi ảnh xong)
- config CSV     : <exp>/results/config_summary.csv   (1 dòng, ghi đè sau MỖI ảnh -> trung bình chạy)
- overall CSV    : experiments/<run>/overall_summary.csv (1 dòng / cấu hình, append ngay khi cấu hình xong)
"""
import csv
import os
import tempfile
from pathlib import Path

import pandas as pd

# Thứ tự cột cho file per-image
IMAGE_FIELDS = [
    'image_name', 'success', 'attack_time_s', 'iterations_ran', 'map_reduction_percent',
    'original_map', 'adversarial_map', 'original_map50', 'ssim', 'lpips', 'linf_255', 'error',
]


def _mean(s):
    s = pd.to_numeric(s, errors='coerce').dropna()
    return round(float(s.mean()), 6) if len(s) else None


def _std(s):
    s = pd.to_numeric(s, errors='coerce').dropna()
    return round(float(s.std(ddof=0)), 6) if len(s) else None


def _min(s):
    s = pd.to_numeric(s, errors='coerce').dropna()
    return round(float(s.min()), 6) if len(s) else None


def _max(s):
    s = pd.to_numeric(s, errors='coerce').dropna()
    return round(float(s.max()), 6) if len(s) else None


def cuda_env(gpu=0):
    """Biến môi trường cho tiến trình con chạy GPU (dùng chung cho preflight và lúc chạy thật)."""
    env = dict(os.environ)
    env.setdefault('CUDA_VISIBLE_DEVICES', str(gpu))
    if 'PYTORCH_CUDA_ALLOC_CONF' not in env:
        try:
            from importlib.metadata import version
            major, minor = (int(x) for x in version('torch').split('.')[:2])
            # expandable_segments giảm phân mảnh VRAM khi chạy hàng nghìn vòng (torch >= 2.1)
            env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True' if (major, minor) >= (2, 1) \
                else 'max_split_size_mb:128'
        except Exception:
            pass
    env.setdefault('PYTHONUNBUFFERED', '1')
    return env


def summarize_df(df):
    """Tính các chỉ số trung bình từ DataFrame per-image. Dòng có lỗi bị loại khỏi trung bình."""
    if df is None or len(df) == 0:
        return {'n_done': 0, 'n_errors': 0}

    if 'error' in df.columns:
        err_mask = df['error'].fillna('').astype(str).str.len() > 0
    else:
        err_mask = pd.Series(False, index=df.index)
    ok = df[~err_mask]

    success = ok['success'].astype(str).str.lower().isin(['true', '1']) if len(ok) else pd.Series(dtype=bool)
    out = {
        'n_done': int(len(ok)),
        'n_errors': int(err_mask.sum()),
        'success_rate': round(float(success.mean()) * 100, 4) if len(ok) else None,
        'avg_map_reduction': _mean(ok.get('map_reduction_percent')),
        'std_map_reduction': _std(ok.get('map_reduction_percent')),
        'avg_original_map': _mean(ok.get('original_map')),
        'avg_adversarial_map': _mean(ok.get('adversarial_map')),
        'avg_attack_time': _mean(ok.get('attack_time_s')),
        'avg_iterations': _mean(ok.get('iterations_ran')),
    }
    for col in ('ssim', 'lpips'):
        if col in ok.columns:
            out[f'avg_{col}'] = _mean(ok[col])
            out[f'min_{col}'] = _min(ok[col])
            out[f'max_{col}'] = _max(ok[col])
    if 'linf_255' in ok.columns:
        out['avg_linf_255'] = _mean(ok['linf_255'])
    return out


def summarize_csv(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return summarize_df(None)
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return summarize_df(None)
    return summarize_df(df)


def write_row_atomic(path, row):
    """Ghi đè file CSV 1 dòng một cách an toàn (không bao giờ để file ở trạng thái dở dang)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.tmp_', suffix='.csv')
    with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)
    os.replace(tmp, path)


def append_row(path, row):
    """Append 1 dòng vào CSV tổng. Nếu header cũ thiếu cột thì gộp lại toàn bộ file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerow(row)
        return
    with open(path, newline='', encoding='utf-8') as f:
        header = next(csv.reader(f), [])
    if set(row.keys()) <= set(header):
        with open(path, 'a', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=header).writerow(row)
    else:
        df = pd.read_csv(path)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        tmp = path.with_suffix('.tmp')
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)


def crop_letterbox(t, shape):
    """Cắt bỏ phần viền letterbox để SSIM/LPIPS chỉ tính trên vùng ảnh thật.
    t: [B, C, H, W]; shape = (ori_shape(h, w), ratio_pad((gain, gain), (padw, padh)))"""
    try:
        (h0, w0), ((gain, _), (padw, padh)) = shape[0], shape[1]
        h_un, w_un = int(round(float(h0) * float(gain))), int(round(float(w0) * float(gain)))
        top, left = int(round(float(padh) - 0.1)), int(round(float(padw) - 0.1))
        if h_un <= 0 or w_un <= 0:
            return t
        return t[..., top:top + h_un, left:left + w_un]
    except Exception:
        return t


def quantize_uint8(t):
    """Mô phỏng đúng ảnh PNG được lưu ra (float*255 -> uint8 cắt phần thập phân)."""
    import torch
    return (t.detach().float().clamp(0, 1) * 255).to(torch.uint8).float() / 255.0


class PerceptualMetrics:
    """Tính SSIM / LPIPS / L-inf trực tiếp trên tensor GPU sau mỗi ảnh (không đọc lại file)."""

    def __init__(self, device, enable=True):
        import torch
        self.torch = torch
        self.device = device
        self.ssim_fn = None
        self.lpips_model = None
        if not enable:
            return
        try:
            from pytorch_msssim import ssim
            self.ssim_fn = ssim
        except ImportError:
            print("Warning: pytorch-msssim chưa cài -> bỏ qua SSIM")
        try:
            import lpips
            self.lpips_model = lpips.LPIPS(net='alex', verbose=False).to(device).eval()
            for p in self.lpips_model.parameters():
                p.requires_grad_(False)
        except Exception as e:
            print(f"Warning: không khởi tạo được LPIPS ({e}) -> bỏ qua LPIPS")

    def compute(self, orig, adv, shape=None):
        torch = self.torch
        out = {'ssim': None, 'lpips': None, 'linf_255': None}
        with torch.no_grad():
            a = orig.detach().float().to(self.device)
            b = quantize_uint8(adv).to(self.device)
            if shape is not None:
                a, b = crop_letterbox(a, shape), crop_letterbox(b, shape)
            out['linf_255'] = round(float((a - b).abs().max().item() * 255.0), 4)
            if self.ssim_fn is not None:
                out['ssim'] = round(float(self.ssim_fn(a, b, data_range=1.0, size_average=True).item()), 6)
            if self.lpips_model is not None:
                out['lpips'] = round(float(self.lpips_model(a * 2 - 1, b * 2 - 1).mean().item()), 6)
        return out
