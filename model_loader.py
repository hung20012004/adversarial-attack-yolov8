"""
Load mọi loại checkpoint YOLO về CÙNG một giao diện để test.py / dct_attack.py dùng chung.

Hỗ trợ:
  - ultralytics  : YOLOv8, YOLO11, YOLO26 ...      (yolov8_best.pt, yolo26.pt)
  - yolov5       : repo gốc ultralytics/yolov5      (yolov5_best.pt = YOLOv5x, train ở commit eed9bc19)
  - yolov7       : repo WongKinYiu/yolov7 (IDetect)
  - yolocca      : YOLO-CCA (train bằng yolov7-cca.yaml: 4 khối ELAN ở head thay bằng CCA = ngữ cảnh cục bộ
                   + ngữ cảnh toàn cục + TransformerBlock). Code của nhóm đặt trong yolocca/ (models/, utils/).
                   Tự nhận diện khi checkpoint có lớp CCA / CCA1 / CCA2.
                   Lưu ý: TransformerBlock chạy attention trên TOÀN BỘ pixel của feature map -> VRAM tăng theo
                   (H*W)^2. img_size 2048 cần ~68 GB/lớp ở P3 -> dùng img_size nhỏ (640) cho model này.

Lưu ý YOLOv7 IDetect: gán in-place lên output sigmoid -> không backward qua z được; fuse() sửa trọng số in-place
-> phải tắt requires_grad của tham số. Adapter bên dưới xử lý cả hai.

Đầu ra chuẩn hoá giống YOLOv8:  model(x) -> (pred, extra) với pred dạng [B, 4+nc, N]
    pred[:, :4]  = hộp xywh (pixel)
    pred[:, 4:]  = điểm lớp (YOLOv5/7: = objectness * class_prob, đúng như NMS gốc của chúng)
Các thuộc tính chung: .stride, .names (dict), .model[-1].nc

Code yolov5 / yolov7 được setup_env.sh clone vào third_party/ (đổi bằng biến môi trường YOLOV5_DIR / YOLOV7_DIR).
Code YOLO-CCA nằm sẵn trong yolocca/ (đổi bằng YOLOCCA_DIR).
"""
import io
import os
import pickletools
import sys
import zipfile
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
THIRD_PARTY = {
    'yolov5': Path(os.environ.get('YOLOV5_DIR', ROOT / 'third_party' / 'yolov5')),
    'yolov7': Path(os.environ.get('YOLOV7_DIR', ROOT / 'third_party' / 'yolov7')),
    'yolocca': Path(os.environ.get('YOLOCCA_DIR', ROOT / 'yolocca')),
}
YOLOV7_MARKERS = ('ImplicitA', 'ImplicitM', 'IDetect', 'IAuxDetect', 'IBin', 'SPPCSPC', 'RepConv', 'MP')
# Module chỉ có trong code YOLO-CCA (repo yolov7 gốc không có) -> phải nạp bằng yolocca/
# Chỉ dùng tên CHỈ có ở YOLO-CCA: C3TR / TransformerBlock cũng có trong yolov5 / yolov7 gốc -> không dùng làm dấu hiệu
YOLOCCA_MARKERS = ('CCA', 'CCA1', 'CCA2')
CCA_MAX_IMG_SIZE = 1024  # trên mức này attention của TransformerBlock gần như chắc chắn OOM


def pickled_globals(weights):
    """Danh sách lớp được tham chiếu trong checkpoint - đọc mà KHÔNG unpickle."""
    z = zipfile.ZipFile(weights)
    pk = next(n for n in z.namelist() if n.endswith('data.pkl'))
    strs, globs = [], set()
    for op, arg, _ in pickletools.genops(io.BytesIO(z.read(pk))):
        if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE'):
            strs.append(arg)
        elif op.name == 'STACK_GLOBAL' and len(strs) >= 2:
            globs.add(f'{strs[-2]}.{strs[-1]}')
        elif op.name == 'GLOBAL':
            globs.add(arg.replace(' ', '.'))
    return globs


def detect_format(weights):
    try:
        globs = pickled_globals(weights)
    except Exception:
        return 'ultralytics'
    if any(g.startswith('ultralytics.') for g in globs):
        return 'ultralytics'
    if any(g.startswith('models.') for g in globs):
        names = {g.rsplit('.', 1)[-1] for g in globs if g.startswith('models.')}
        if names & set(YOLOCCA_MARKERS):
            return 'yolocca'
        return 'yolov7' if names & set(YOLOV7_MARKERS) else 'yolov5'
    return 'ultralytics'


# ----------------------------------------------------------------------------------------------------------------------
def _load_ultralytics(weights):
    from ultralytics import YOLO
    model = YOLO(weights).model
    for m in model.modules():
        # YOLO26 / YOLOv10: nhánh one2one (end-to-end) chạy trên feature đã detach() -> KHÔNG có gradient về ảnh.
        # Chuyển sang nhánh one2many + NMS (giống YOLOv8) để tấn công được.
        if hasattr(m, 'one2one') and getattr(m, 'end2end', False):
            if not hasattr(m, 'cv2') or not hasattr(m, 'cv3'):
                raise RuntimeError(f'{weights}: head end2end đã bị fuse (mất nhánh one2many) -> không tấn công được')
            m.end2end = False
    return model


class LegacyYOLOAdapter(nn.Module):
    """Bọc model YOLOv5 / YOLOv7 để đầu ra giống YOLOv8: [B, 4+nc, N]."""

    def __init__(self, net, family):
        super().__init__()
        self.net = net
        self.model = net.model            # để dct_attack đọc được model.model[-1].nc
        self.family = family
        self.stride = net.stride
        names = getattr(net, 'names', None) or getattr(net.model[-1], 'names', None)
        nc = int(net.model[-1].nc)
        if isinstance(names, (list, tuple)):
            names = dict(enumerate(names))
        self.names = names or {i: f'class{i}' for i in range(nc)}
        self.yaml = getattr(net, 'yaml', {})

    def forward(self, x, *args, **kwargs):
        out = self.net(x)
        z, raw = out[0], out[1]            # z: [B, N, 5+nc] đã decode; raw: list [B, na, ny, nx, 5+nc] logits
        bs = x.shape[0]
        # Điểm tính lại từ logits (không đi qua các phép gán in-place trong Detect/IDetect -> backward an toàn)
        scores = torch.cat([r.reshape(bs, -1, r.shape[-1]) for r in raw], 1)
        scores = scores[..., 4:5].sigmoid() * scores[..., 5:].sigmoid()
        boxes = z[..., :4].detach()
        pred = torch.cat([boxes, scores], -1).permute(0, 2, 1).contiguous()
        return pred, raw


def _torch_load(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:  # torch cũ không có weights_only
        return torch.load(path, map_location='cpu')


def use_repo(family):
    """Đưa code của họ model (yolov5 / yolov7 / yolocca) lên sys.path để import 'models' / 'utils' đúng bản."""
    repo = THIRD_PARTY[family]
    if not (repo / 'models' / 'yolo.py').exists():
        hint = ('giải nén code YOLO-CCA (models/, utils/) vào đó hoặc đặt YOLOCCA_DIR' if family == 'yolocca'
                else f'chạy: bash setup_env.sh (hoặc git clone repo {family} vào đó)')
        raise FileNotFoundError(f'Không thấy code {family} tại {repo} -> {hint}')
    # 'models' / 'utils' của yolov5 / yolov7 / yolocca trùng tên -> mỗi tiến trình chỉ nạp 1 họ
    for k in [k for k in sys.modules if k in ('models', 'utils') or k.startswith(('models.', 'utils.'))]:
        mod_file = getattr(sys.modules[k], '__file__', '') or ''
        if not mod_file.startswith(str(repo)):
            del sys.modules[k]
    if str(repo) in sys.path:
        sys.path.remove(str(repo))
    sys.path.insert(0, str(repo))
    return repo


def _load_legacy(weights, family):
    use_repo(family)
    net = _prepare_legacy(weights, family)
    try:
        # Gộp Conv+BN, RepConv, ImplicitA/M vào conv (giống attempt_load gốc). IDetect.fuse() sửa trọng số in-place
        # nên phải chạy trong no_grad với tham số requires_grad=False (đã đặt ở _prepare_legacy).
        with torch.no_grad():
            net = net.fuse()
    except Exception as e:
        # fuse có thể đã sửa dở trọng số -> load lại bản sạch, chạy không fuse
        print(f'Warning: fuse {family} lỗi ({e}) -> dùng model chưa fuse')
        net = _prepare_legacy(weights, family)
    return LegacyYOLOAdapter(net.eval(), family)


def _prepare_legacy(weights, family):
    ckpt = _torch_load(weights)
    net = (ckpt.get('ema') or ckpt['model']) if isinstance(ckpt, dict) else ckpt
    del ckpt  # yolov5_best.pt còn chứa optimizer (~700 MB) -> giải phóng RAM
    net = net.float()
    # Tấn công chỉ cần gradient theo ẢNH, không cần theo tham số (tiết kiệm VRAM, và cần cho fuse in-place)
    for p in net.parameters():
        p.requires_grad_(False)

    # Tương thích checkpoint cũ với torch mới (giống attempt_load của yolov5/yolov7)
    for m in net.modules():
        t = type(m).__name__
        if isinstance(m, nn.Upsample) and not hasattr(m, 'recompute_scale_factor'):
            m.recompute_scale_factor = None
        if t in ('Detect', 'IDetect', 'IAuxDetect', 'Segment'):
            if hasattr(m, 'inplace'):
                m.inplace = False
            if family == 'yolov5':  # yolov5 mới tự tính lại grid + anchor_grid theo kích thước ảnh
                if hasattr(m, 'anchor_grid') and not isinstance(m.anchor_grid, list):
                    delattr(m, 'anchor_grid')
                    m.anchor_grid = [torch.zeros(1)] * m.nl
            if hasattr(m, 'grid'):
                m.grid = [torch.zeros(1)] * m.nl
            for attr, val in (('export', False), ('end2end', False), ('include_nms', False), ('concat', False),
                              ('dynamic', False)):
                if not hasattr(m, attr):
                    setattr(m, attr, val)
            # IDetect trong code YOLO-CCA không có fuse()/fuseforward() nhưng Model.fuse() vẫn gọi
            # -> giữ nguyên head (ImplicitA/M không gộp vào conv; kết quả giống hệt, chỉ chậm hơn chút)
            if t in ('IDetect', 'IAuxDetect') and not hasattr(m, 'fuseforward'):
                m.fuse = lambda: None
                m.fuseforward = m.forward
    return net.eval()


def load_model(weights, device='cpu'):
    """Load checkpoint bất kỳ -> nn.Module (eval, fp32) trên device với đầu ra chuẩn YOLOv8."""
    fmt = detect_format(weights)
    model = _load_ultralytics(weights) if fmt == 'ultralytics' else _load_legacy(weights, fmt)
    model = model.to(device).float().eval()
    model.weights_format = fmt
    return model


def model_nc(model):
    try:
        return int(model.model[-1].nc)
    except Exception:
        return len(getattr(model, 'names', {}) or {})


if __name__ == '__main__':
    for w in sys.argv[1:]:
        m = load_model(w)
        print(f'{w}: format={m.weights_format}, nc={model_nc(m)}, stride={[int(s) for s in m.stride]}, '
              f'params={sum(p.numel() for p in m.parameters()) / 1e6:.1f}M')
