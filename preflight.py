"""
Kiểm tra đầu vào TRƯỚC khi chạy thực nghiệm: đảm bảo máy trạm GPU chạy được, không bị lỗi giữa chừng / OOM.

Kiểm tra:
  1. Python + thư viện (torch, ultralytics, cv2 (libGL), pandas, pytorch_msssim, lpips...)
  2. Driver / CUDA / GPU: torch có thấy GPU không, torch có kernel cho kiến trúc GPU này không (vd RTX 50xx cần cu128)
  3. File: weights load được, data yaml, thư mục ảnh + labels, file danh sách ảnh (nếu có)
  4. Ổ đĩa: đủ chỗ lưu ảnh adversarial (PNG) cho tất cả cấu hình
  5. CHẠY THỬ THẬT trong tiến trình con: load model + attacker (đúng img_size, attack_freq) + LPIPS/SSIM,
     chạy N vòng tấn công forward+backward+DCT trên ảnh thật -> đo VRAM đỉnh, RAM đỉnh, giây/vòng.
     Từ đó tính số worker song song tối đa an toàn và ước lượng thời gian.

Mã thoát:
  0 = OK với số worker yêu cầu
  2 = chạy được nhưng phải giảm worker (xem recommended_workers)
  1 = KHÔNG chạy được (lỗi cấu hình / không đủ VRAM cho cả 1 worker)

Ví dụ:
  python preflight.py --weights yolov8_best.pt --img-size 2048 --attack-freq low --workers 2 \\
                      --num-images 500 --num-configs 8 --iter-atk 2000
"""
import argparse
import importlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

OK, WARN, FAIL = 'OK', 'WARN', 'FAIL'
_SYMBOL = {OK: '\033[32m✓\033[0m', WARN: '\033[33m!\033[0m', FAIL: '\033[31m✗\033[0m'}


class Report:
    def __init__(self):
        self.items = []

    def add(self, status, name, detail=''):
        self.items.append((status, name, detail))
        print(f"  {_SYMBOL[status]} {name:<28} {detail}")

    @property
    def failed(self):
        return any(s == FAIL for s, _, _ in self.items)


# ----------------------------------------------------------------------------------------------------------------------
# nvidia-smi helpers (không khởi tạo CUDA trong tiến trình cha)
# ----------------------------------------------------------------------------------------------------------------------
def nvidia_smi(query, gpu_index=0):
    if not shutil.which('nvidia-smi'):
        return None
    try:
        out = subprocess.run(['nvidia-smi', f'--query-gpu={query}', '--format=csv,noheader,nounits', f'--id={gpu_index}'],
                             capture_output=True, text=True, timeout=20)
        if out.returncode != 0:
            return None
        return [x.strip() for x in out.stdout.strip().split(',')]
    except Exception:
        return None


def nvidia_smi_driver_cuda():
    if not shutil.which('nvidia-smi'):
        return None
    try:
        out = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=20).stdout
        for tok in out.split('CUDA Version:')[1:2]:
            return tok.split()[0]
    except Exception:
        return None


def nvidia_smi_other_procs():
    if not shutil.which('nvidia-smi'):
        return []
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout
        return [l.strip() for l in out.strip().splitlines() if l.strip()]
    except Exception:
        return []


# ----------------------------------------------------------------------------------------------------------------------
# Static checks
# ----------------------------------------------------------------------------------------------------------------------
REQUIRED_PKGS = ['torch', 'torchvision', 'numpy', 'yaml', 'pandas', 'tqdm', 'scipy', 'polars', 'psutil', 'thop',
                 'matplotlib', 'PIL']
METRIC_PKGS = ['pytorch_msssim', 'lpips']


def check_packages(rep, need_metrics):
    v = sys.version_info
    rep.add(OK if v >= (3, 8) else FAIL, 'Python', f'{v.major}.{v.minor}.{v.micro} ({sys.executable})')
    missing = [p for p in REQUIRED_PKGS if importlib.util.find_spec(p) is None]
    rep.add(FAIL if missing else OK, 'Thư viện bắt buộc', f'thiếu: {missing}' if missing else 'đủ')
    try:
        import cv2  # noqa: F401  (lỗi libGL.so.1 hay gặp trên server)
        rep.add(OK, 'opencv (cv2)', cv2.__version__)
    except Exception as e:
        rep.add(FAIL, 'opencv (cv2)', f'{e} -> pip install opencv-python-headless')
    miss_m = [p for p in METRIC_PKGS if importlib.util.find_spec(p) is None]
    if miss_m:
        rep.add(FAIL if need_metrics else WARN, 'SSIM/LPIPS', f'thiếu: {miss_m}')
    else:
        rep.add(OK, 'SSIM/LPIPS', 'đủ')
    local = Path('ultralytics/__init__.py').exists()
    rep.add(OK if local else FAIL, 'ultralytics (bản sửa local)',
            'dùng ./ultralytics' if local else 'phải chạy từ thư mục gốc repo')


def count_files(d, exts):
    n = 0
    for _, _, files in os.walk(d):
        n += sum(1 for f in files if f.rsplit('.', 1)[-1].lower() in exts)
    return n


def check_files(rep, opt):
    """Trả về True nếu có dữ liệu thật để chạy thử."""
    w = Path(opt.weights)
    if not w.exists():
        rep.add(FAIL, 'Weights', f'không thấy {w}')
    else:
        from model_loader import THIRD_PARTY, detect_format
        fmt = detect_format(str(w))
        rep.add(OK, 'Weights', f'{w} ({w.stat().st_size / 2**20:.1f} MB, định dạng {fmt})')
        if fmt in THIRD_PARTY:
            repo = THIRD_PARTY[fmt]
            ok = (repo / 'models' / 'yolo.py').exists()
            fix = 'cần thư mục yolocca/ (models/, utils/) trong repo' if fmt == 'yolocca' else 'chạy bash setup_env.sh'
            rep.add(OK if ok else FAIL, f'Code {fmt}', str(repo) if ok else f'thiếu {repo} -> {fix}')

    have_data = False
    if opt.img_list:
        p = Path(opt.img_list)
        if not p.exists():
            rep.add(FAIL, 'Danh sách ảnh', f'không thấy {p}')
        else:
            lines = [l.strip() for l in p.read_text().splitlines() if l.strip()]
            missing = [l for l in lines if not Path(l).exists()]
            rep.add(FAIL if missing or not lines else OK, 'Danh sách ảnh',
                    f'{len(lines)} ảnh' + (f', {len(missing)} không tồn tại (vd {missing[0]})' if missing else ''))
            have_data = bool(lines) and not missing

    d = Path(opt.data)
    if not d.exists():
        rep.add(WARN if opt.skip_data else FAIL, 'Data yaml', f'không thấy {d}')
        return have_data
    import yaml
    try:
        dd = yaml.safe_load(d.read_text())
        val = Path(dd[opt.task])
        nc, names = int(dd['nc']), dd.get('names', [])
        rep.add(OK if len(names) == nc else WARN, 'Data yaml', f'nc={nc}, names={len(names)}')
    except Exception as e:
        rep.add(FAIL, 'Data yaml', f'lỗi đọc: {e}')
        return have_data

    if not val.exists():
        rep.add(WARN if (opt.skip_data or have_data) else FAIL, f'Ảnh ({opt.task})', f'không thấy {val}')
        return have_data
    exts = {'jpg', 'jpeg', 'png', 'bmp', 'tif', 'tiff', 'webp'}
    n_img = count_files(val, exts) if val.is_dir() else len(val.read_text().splitlines())
    rep.add(OK if n_img else FAIL, f'Ảnh ({opt.task})', f'{n_img} ảnh trong {val}')
    if val.is_dir():
        parts = list(val.resolve().parts)
        lab = None
        if 'images' in parts:
            i = len(parts) - 1 - parts[::-1].index('images')
            parts[i] = 'labels'
            lab = Path(*parts)
        if lab is None or not lab.exists():
            rep.add(FAIL, 'Labels', f'không thấy thư mục labels tương ứng ({lab})')
        else:
            n_lab = count_files(lab, {'txt'})
            rep.add(OK if n_lab else FAIL, 'Labels', f'{n_lab} file trong {lab}')
            have_data = have_data or (n_img > 0 and n_lab > 0)
    if opt.num_images and n_img and n_img < opt.num_images:
        rep.add(WARN, 'Số ảnh', f'yêu cầu {opt.num_images} nhưng dataset chỉ có {n_img}')
    return have_data


def check_disk(rep, opt):
    out = Path(opt.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out).free / 2**30
    # PNG 3 kênh ảnh thật ~ 0.7 byte/pixel/kênh
    need_gb = opt.num_images * opt.num_configs * (opt.img_size ** 2 * 3 * 0.7) / 2**30 * 1.1
    st = OK if free_gb > need_gb * 1.2 else (WARN if free_gb > need_gb else FAIL)
    rep.add(st, 'Ổ đĩa', f'trống {free_gb:.1f} GB, cần ~{need_gb:.1f} GB ({opt.num_images} ảnh x {opt.num_configs} cấu hình)')


# ----------------------------------------------------------------------------------------------------------------------
# GPU probe (chạy trong tiến trình con)
# ----------------------------------------------------------------------------------------------------------------------
def _peak_rss_mb():
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**20 if sys.platform == 'darwin' else r / 1024
    except Exception:
        return None


def probe(opt):
    res = {'ok': False}
    import torch
    res['torch'] = torch.__version__
    res['torch_cuda'] = torch.version.cuda
    use_cuda = torch.cuda.is_available()
    res['cuda_available'] = use_cuda
    if not use_cuda and not opt.allow_cpu:
        res['error'] = 'torch.cuda.is_available() = False (torch bản CPU hoặc driver lỗi)'
        return res
    device = torch.device('cuda:0' if use_cuda else 'cpu')

    if use_cuda:
        props = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        res.update(gpu_name=props.name, capability=f'{cap[0]}.{cap[1]}', total_mb=props.total_memory / 2**20,
                   arch_list=torch.cuda.get_arch_list())
        try:  # kernel thật trên GPU - bắt lỗi "no kernel image is available"
            a = torch.randn(256, 256, device=device)
            (a @ a).sum().item()
            torch.nn.functional.conv2d(torch.randn(1, 3, 64, 64, device=device), torch.randn(8, 3, 3, 3, device=device)).sum().item()
        except Exception as e:
            res['error'] = f'GPU không chạy được kernel: {e}. Cài lại torch đúng CUDA (RTX 50xx cần cu128).'
            return res
        torch.cuda.synchronize()
        free_b, total_b = torch.cuda.mem_get_info()
        used_total_mb = (total_b - free_b) / 2**20
        reserved_mb = torch.cuda.memory_reserved() / 2**20
        if opt.baseline_used_mb is not None:
            ctx = used_total_mb - opt.baseline_used_mb - reserved_mb
        else:
            ctx = 500.0
        res['ctx_mb'] = float(min(max(ctx, 200.0), 2500.0))
        res['free_mb_at_start'] = free_b / 2**20 + res['ctx_mb'] + reserved_mb

    from dct_attack import DCT4OD_mAP, set_seed
    from attack_stats import PerceptualMetrics
    from model_loader import load_model, model_nc
    set_seed(0)

    t_load = time.time()
    model = load_model(opt.weights, device)
    names = model.names if hasattr(model, 'names') else {}
    res['model_load_s'] = round(time.time() - t_load, 2)
    res['model_format'] = model.weights_format
    res['model_nc'] = model_nc(model)
    try:
        import yaml
        res['data_nc'] = int(yaml.safe_load(Path(opt.data).read_text())['nc'])
    except Exception:
        res['data_nc'] = None

    # Lấy 1 ảnh thật (đúng tiền xử lý của test.py), không có thì dùng ảnh ngẫu nhiên
    img, targets, shapes, src = None, None, None, 'random'
    try:
        import yaml
        from ultralytics.cfg import get_cfg
        from ultralytics.data import build_dataloader, build_yolo_dataset
        from ultralytics.utils import DEFAULT_CFG
        dd = yaml.safe_load(Path(opt.data).read_text())
        path = opt.img_list or dd[opt.task]
        gs = max(int(model.stride.max()), 32)
        cfg = get_cfg(DEFAULT_CFG)
        cfg.imgsz, cfg.rect, cfg.cache, cfg.single_cls = opt.img_size, False, False, False
        cfg.task, cfg.classes, cfg.fraction = 'detect', None, 1.0
        ds = build_yolo_dataset(cfg, path, 1, dd, mode='val', rect=False, stride=gs)
        batch = next(iter(build_dataloader(ds, 1, 0, shuffle=False, rank=-1, drop_last=False, pin_memory=True)))
        img = batch['img'].to(device).float() / 255.0
        targets = torch.cat([batch['batch_idx'].view(-1, 1), batch['cls'].view(-1, 1), batch['bboxes']], 1).to(device)
        shapes = []
        for ori, pad in zip(batch['ori_shape'], batch['ratio_pad']):
            shapes.append((ori.cpu().numpy() if isinstance(ori, torch.Tensor) else ori,
                           pad.cpu().numpy() if isinstance(pad, torch.Tensor) else pad))
        src = batch['im_file'][0]
    except Exception as e:
        res['data_note'] = f'không lấy được ảnh thật ({type(e).__name__}: {e}) -> dùng ảnh ngẫu nhiên'
    if img is None:
        s = opt.img_size
        img = torch.rand(1, 3, s, s, device=device)
        targets = torch.tensor([[0, 0, 0.5, 0.5, 0.05, 0.05]], device=device)
        shapes = [((s, s), ((1.0, 1.0), (0.0, 0.0)))]
    res['probe_image'] = src
    res['input_shape'] = list(img.shape)

    attacker = DCT4OD_mAP(model=model, epsilon=0.1, max_iter=opt.probe_iters, step_size=0.01,
                          target_map_reduction=0.5, conf_thres=opt.conf_thres, iou_thres=opt.iou_thres,
                          img_size=opt.img_size, names=names, freq_type=opt.attack_freq)
    metrics = PerceptualMetrics(device, enable=not opt.no_perceptual)

    # NMS + compute_map thật 1 lần (đỉnh bộ nhớ khi có nhiều box)
    real_compute_map = attacker.compute_map
    with torch.no_grad():
        real_compute_map(attacker._extract_predictions(model(img)), targets.clone().mul_(
            torch.tensor([1, 1, img.shape[3], img.shape[2], img.shape[3], img.shape[2]], device=device)), img, shapes)
    # Ép attacker chạy đủ probe_iters vòng (không dừng sớm) để đo VRAM và tốc độ
    attacker.compute_map = lambda *a, **k: {'map': 1.0, 'map50': 1.0}
    r = attacker.run(original_image=img.clone(), targets=targets, shapes=shapes, image_path=src, save_dir=Path('.'))
    adv = r['adversarial_image'] if r.get('adversarial_image') is not None else img
    metrics.compute(img, adv, shapes[0])
    with torch.no_grad():  # forward đánh giá cuối trong test.py
        model(adv)

    if use_cuda:
        torch.cuda.synchronize()
        res['peak_reserved_mb'] = torch.cuda.max_memory_reserved() / 2**20
        res['peak_alloc_mb'] = torch.cuda.max_memory_allocated() / 2**20
        res['peak_process_mb'] = res['peak_reserved_mb'] + res['ctx_mb']
    res['iters_ran'] = r['iterations_ran']
    res['sec_per_iter'] = r['attack_time'] / max(1, r['iterations_ran'])
    res['peak_rss_mb'] = _peak_rss_mb()
    res['ok'] = True
    return res


def run_probe_subprocess(opt, baseline_used_mb):
    cmd = [sys.executable, __file__, '--_probe', '--weights', opt.weights, '--data', opt.data, '--task', opt.task,
           '--img-size', str(opt.img_size), '--attack-freq', opt.attack_freq, '--probe-iters', str(opt.probe_iters),
           '--conf-thres', str(opt.conf_thres), '--iou-thres', str(opt.iou_thres)]
    if opt.img_list:
        cmd += ['--img-list', opt.img_list]
    if opt.no_perceptual:
        cmd += ['--no-perceptual']
    if opt.allow_cpu:
        cmd += ['--allow-cpu']
    if baseline_used_mb is not None:
        cmd += ['--baseline-used-mb', str(baseline_used_mb)]
    from attack_stats import cuda_env
    env = cuda_env(opt.gpu)
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=opt.probe_timeout)
    for line in reversed(p.stdout.splitlines()):
        if line.startswith('PROBE_JSON:'):
            res = json.loads(line[len('PROBE_JSON:'):])
            res['wall_s'] = round(time.time() - t, 1)
            return res, p
    tail = '\n'.join((p.stdout + '\n' + p.stderr).strip().splitlines()[-25:])
    oom = 'out of memory' in (p.stdout + p.stderr).lower()
    return {'ok': False, 'oom': oom, 'error': 'CUDA OUT OF MEMORY ngay với 1 worker' if oom else 'probe bị lỗi',
            'log_tail': tail}, p


# ----------------------------------------------------------------------------------------------------------------------
def main(opt):
    print('=' * 80)
    print(' PREFLIGHT - kiểm tra máy trước khi chạy thực nghiệm')
    print('=' * 80)
    rep = Report()
    result = {'requested_workers': opt.workers}

    print('\n[1] Môi trường Python')
    check_packages(rep, need_metrics=not opt.no_perceptual)

    print('\n[2] GPU / driver')
    gpu = nvidia_smi('name,memory.total,memory.used,memory.free,driver_version', opt.gpu)
    baseline_used = None
    smi_free = None
    if gpu:
        name, tot, used, free, drv = gpu
        baseline_used, smi_free = float(used), float(free)
        rep.add(OK, 'nvidia-smi', f'{name} | VRAM {float(tot)/1024:.1f} GB, đang dùng {float(used)/1024:.1f} GB, '
                                  f'trống {float(free)/1024:.1f} GB | driver {drv} (CUDA ≤ {nvidia_smi_driver_cuda()})')
        others = nvidia_smi_other_procs()
        if others:
            rep.add(WARN, 'Tiến trình khác trên GPU', f'{len(others)} tiến trình: ' + '; '.join(others[:4]) +
                    ' -> VRAM trống có thể thay đổi khi đang chạy')
    else:
        rep.add(WARN if opt.allow_cpu else FAIL, 'nvidia-smi', 'không chạy được (chưa cài driver NVIDIA?)')

    print('\n[3] File cấu hình / dữ liệu')
    check_files(rep, opt)
    check_disk(rep, opt)

    if rep.failed and not opt.force_probe:
        print('\n[4] Chạy thử GPU: BỎ QUA vì đã có lỗi ở trên (dùng --force-probe để vẫn chạy)')
        return finish(rep, result, opt, code=1)

    print(f'\n[4] Chạy thử thật {opt.probe_iters} vòng tấn công (img {opt.img_size}, freq {opt.attack_freq}) ...')
    res, proc = run_probe_subprocess(opt, baseline_used)
    result['probe'] = {k: v for k, v in res.items() if k != 'log_tail'}
    if not res.get('ok'):
        rep.add(FAIL, 'Chạy thử', res.get('error', ''))
        if res.get('log_tail'):
            print('\n----- log cuối của tiến trình thử -----\n' + res['log_tail'] + '\n---------------------------------------')
        if res.get('oom'):
            print('Gợi ý: giảm --img-size, dùng GPU VRAM lớn hơn, hoặc tắt LPIPS (--no-perceptual).')
        return finish(rep, result, opt, code=1)

    rep.add(OK, 'torch', f"{res['torch']} (CUDA {res['torch_cuda']})")
    mnc, dnc = res.get('model_nc'), res.get('data_nc')
    if dnc is not None and mnc != dnc:
        rep.add(FAIL, 'Số lớp model / data', f'model có {mnc} lớp nhưng {opt.data} có nc={dnc} -> mAP sai hoàn toàn')
        return finish(rep, result, opt, code=1)
    rep.add(OK, 'Model', f"{res.get('model_format')}, {mnc} lớp, load {res.get('model_load_s')}s")
    if res.get('data_note'):
        rep.add(WARN, 'Ảnh chạy thử', res['data_note'])
    else:
        rep.add(OK, 'Ảnh chạy thử', f"{Path(str(res['probe_image'])).name} -> tensor {res['input_shape']}")

    if res.get('cuda_available'):
        rep.add(OK, 'GPU', f"{res['gpu_name']} (sm_{res['capability'].replace('.', '')}), "
                           f"{res['total_mb']/1024:.1f} GB")
        peak = res['peak_process_mb']
        need = peak * opt.safety
        free_mb = smi_free if smi_free is not None else res['free_mb_at_start']
        max_workers = int(free_mb // need)
        result.update(peak_process_mb=round(peak), need_per_worker_mb=round(need), free_mb=round(free_mb),
                      max_workers=max_workers)
        rep.add(OK, 'VRAM đỉnh / worker', f"{peak/1024:.2f} GB (alloc {res['peak_alloc_mb']/1024:.2f}, "
                                          f"context {res['ctx_mb']/1024:.2f}) x hệ số an toàn {opt.safety} "
                                          f"= {need/1024:.2f} GB")
        if max_workers < 1:
            rep.add(FAIL, 'Đủ VRAM?', f'cần {need/1024:.2f} GB nhưng chỉ trống {free_mb/1024:.2f} GB')
            result['recommended_workers'] = 0
            return finish(rep, result, opt, code=1)
        rec = min(opt.workers, max_workers)
        result['recommended_workers'] = rec
        st = OK if opt.workers <= max_workers else WARN
        rep.add(st, 'Số worker song song', f'yêu cầu {opt.workers}, tối đa an toàn {max_workers} -> dùng {rec}')
    else:
        rec = 1
        result['recommended_workers'] = 1
        rep.add(WARN, 'GPU', 'chạy trên CPU (--allow-cpu) - chỉ để kiểm thử logic')

    # RAM
    try:
        import psutil
        avail = psutil.virtual_memory().available / 2**20
        rss = res.get('peak_rss_mb') or 0
        need_ram = rss * 1.3 * rec
        rep.add(OK if avail > need_ram else FAIL, 'RAM', f'trống {avail/1024:.1f} GB, cần ~{need_ram/1024:.1f} GB '
                                                       f'({rss/1024:.2f} GB/worker)')
    except Exception:
        pass

    spi = res['sec_per_iter']
    total_iters = opt.num_images * opt.num_configs * opt.iter_atk
    eta_h = total_iters * spi / 3600
    result.update(sec_per_iter=round(spi, 4), eta_hours_upper_1worker=round(eta_h, 1))
    rep.add(OK, 'Tốc độ', f'{spi:.3f} s/vòng -> tối đa {opt.iter_atk * spi / 60:.1f} phút/ảnh; '
                         f'toàn bộ ≤ {eta_h:.1f} giờ với 1 worker (dừng sớm khi đạt mục tiêu sẽ nhanh hơn)')
    if rec > 1:
        print('     (chạy song song trên cùng 1 GPU thường chỉ nhanh hơn 1.2-1.7x vì GPU đã gần full tải)')

    code = 0 if opt.workers <= result['recommended_workers'] else 2
    return finish(rep, result, opt, code=code if not rep.failed else 1)


def finish(rep, result, opt, code):
    result['checks'] = [{'status': s, 'name': n, 'detail': d} for s, n, d in rep.items]
    result['exit_code'] = code
    if opt.json_out:
        Path(opt.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(opt.json_out).write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    print('\n' + '=' * 80)
    msg = {0: '\033[32mPREFLIGHT ĐẠT - có thể chạy thực nghiệm\033[0m',
           2: f"\033[33mPREFLIGHT ĐẠT nhưng phải giảm worker xuống {result.get('recommended_workers')}\033[0m",
           1: '\033[31mPREFLIGHT KHÔNG ĐẠT - sửa các mục ✗ ở trên trước khi chạy\033[0m'}[code]
    print(' ' + msg)
    print('=' * 80)
    return code


def get_parser():
    p = argparse.ArgumentParser(description='Kiểm tra máy GPU trước khi chạy tấn công')
    p.add_argument('--weights', default='weights/yolov8_best.pt')
    p.add_argument('--data', default='data/tt100k_fog.yaml')
    p.add_argument('--task', default='val')
    p.add_argument('--img-list', default='')
    p.add_argument('--img-size', type=int, default=2048)
    p.add_argument('--attack-freq', default='low', choices=['low', 'mid', 'high', 'all'])
    p.add_argument('--conf-thres', type=float, default=0.001)
    p.add_argument('--iou-thres', type=float, default=0.65)
    p.add_argument('--workers', type=int, default=1, help='Số thực nghiệm muốn chạy song song')
    p.add_argument('--num-images', type=int, default=500)
    p.add_argument('--num-configs', type=int, default=1)
    p.add_argument('--iter-atk', type=int, default=2000)
    p.add_argument('--probe-iters', type=int, default=10, help='Số vòng tấn công chạy thử')
    p.add_argument('--probe-timeout', type=int, default=900)
    p.add_argument('--safety', type=float, default=1.25, help='Hệ số an toàn nhân vào VRAM đỉnh đo được')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--out-dir', default='experiments')
    p.add_argument('--no-perceptual', action='store_true')
    p.add_argument('--skip-data', action='store_true', help='Chưa có dataset: chỉ cảnh báo, chạy thử bằng ảnh ngẫu nhiên')
    p.add_argument('--force-probe', action='store_true')
    p.add_argument('--allow-cpu', action='store_true', help='Chỉ để kiểm thử logic trên máy không có GPU')
    p.add_argument('--json-out', default='')
    p.add_argument('--_probe', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--baseline-used-mb', type=float, default=None, help=argparse.SUPPRESS)
    return p


if __name__ == '__main__':
    opt = get_parser().parse_args()
    if opt._probe:
        try:
            out = probe(opt)
        except Exception as e:
            import traceback
            traceback.print_exc()
            msg = str(e)
            out = {'ok': False, 'oom': 'out of memory' in msg.lower(), 'error': f'{type(e).__name__}: {msg[:300]}'}
        print('PROBE_JSON:' + json.dumps(out, default=str))
        sys.exit(0)
    sys.exit(main(opt))
