"""
Chạy tự động nhiều thực nghiệm (epsilon, alpha).

Quy trình:
  1. PREFLIGHT  : chạy thử thật trên GPU -> đảm bảo không OOM, tự giảm số worker nếu cần (preflight.py)
  2. LỌC ẢNH    : lấy đúng N ảnh có mAP gốc > 0, cache lại, mọi cấu hình dùng chung (filter_images.py)
  3. CHẠY       : mỗi cấu hình là 1 tiến trình test.py
       - mỗi ảnh xong   -> 1 dòng vào <cấu hình>/results/attack_summary.csv
                         + cập nhật trung bình chạy ở <cấu hình>/results/config_summary.csv
       - mỗi cấu hình xong -> append NGAY 1 dòng vào experiments/<run>/overall_summary.csv
  4. Cấu hình lỗi (vd OOM khi chạy song song) được chạy lại 1 lần, tuần tự.

Cách dùng:
  python auto_attack.py                      # chạy tuần tự (1 worker)
  python auto_attack.py --workers 2          # chạy song song 2 cấu hình (preflight sẽ kiểm tra có vừa VRAM không)
  python auto_attack.py --resume experiments/20261207_101500   # chạy tiếp, bỏ qua cấu hình đã xong
  python auto_attack.py --models weights/yolo26.pt              # chỉ chạy model chỉ định (mặc định: MODELS)
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from attack_stats import append_row, cuda_env, summarize_csv

# ======================================================================================================================
# CẤU HÌNH - sửa ở đây
# ======================================================================================================================
# Các model sẽ chạy lần lượt (setup_env.sh tải sẵn vào weights/). Bỏ bớt dòng nếu không cần.
MODELS = [
    'weights/yolov8_best.pt',   # YOLOv8 (ultralytics)
    'weights/yolo26.pt',        # YOLO26 (ultralytics, tự chuyển head end2end -> one2many để có gradient)
    'weights/yolov5_best.pt',   # YOLOv5 (repo ultralytics/yolov5)
    'weights/yoloCCA.pt',       # YOLO-CCA (code trong yolocca/)
]

# Kích thước ảnh riêng cho từng loại model (ghi đè BASE_CONFIG['img_size']).
# YOLO-CCA: TransformerBlock tính attention trên toàn bộ pixel feature map -> VRAM ~ (H*W)^2,
# img_size 2048 cần ~68 GB cho 1 lớp attention ở P3 -> bắt buộc dùng ảnh nhỏ.
IMG_SIZE_BY_FORMAT = {
    'yolocca': 2048,
}

BASE_CONFIG = {
    'data': 'data/tt100k_fog.yaml',   # ảnh sương mù (prepare_fog.py); ảnh gốc: data/tt100k.yaml
    'img_size': 2048,
    'num_images': 500,          # số ảnh tấn công cho MỖI cấu hình
    'filter_images': True,      # True: chỉ lấy ảnh có mAP gốc > min_map (lọc trước, dùng chung)
    'min_map': 0.0,
    'conf_thres': 0.001,
    'iou_thres': 0.65,
    'iter_atk': 2000,
    'attack_freq': 'low',
    'target_map_reduction': 1.0,
    'perceptual_metrics': True,  # tính SSIM/LPIPS ngay sau mỗi ảnh
    'max_errors': 5,            # số ảnh lỗi (OOM...) tối đa trước khi dừng 1 cấu hình
}

PARAM_PAIRS = [  # (epsilon, alpha)
    (0.9, 0.2),
    (0.7, 0.15),
    (0.5, 0.15),
    (0.5, 0.1),
    (0.3, 0.1),
    (0.2, 0.05),
    (0.1, 0.05),
    (0.05, 0.01),
]

NUM_WORKERS = 1
# ======================================================================================================================


def exp_name_of(eps, alpha):
    return f"eps_{eps}_alpha_{alpha}".replace('.', '_')


class ExperimentRunner:
    def __init__(self, cfg, param_pairs, models, num_workers=1, resume=None, skip_preflight=False, gpu=0):
        self.cfg = cfg
        self.base_cfg = dict(cfg)
        self.param_pairs = list(param_pairs)
        self.models = list(models)
        self.requested_workers = max(1, min(num_workers, len(self.param_pairs)))
        self.num_workers = self.requested_workers
        self.weights = None
        self.model_dir = None
        self.skip_preflight = skip_preflight
        self.gpu = gpu
        self.results_dir = Path(resume) if resume else Path('experiments') / datetime.now().strftime('%Y%m%d_%H%M%S')
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.overall_csv = self.results_dir / 'overall_summary.csv'
        self.lock = threading.Lock()
        self.img_list = ''
        self.n_images = cfg['num_images']
        (self.results_dir / 'run_config.json').write_text(json.dumps(
            {'models': self.models, 'base_config': cfg, 'param_pairs': self.param_pairs, 'num_workers': num_workers,
             'started_at': datetime.now().isoformat(timespec='seconds')}, indent=2, ensure_ascii=False), encoding='utf-8')

    # ------------------------------------------------------------------------------------------------------------------
    def preflight(self):
        if self.skip_preflight:
            print('!! Bỏ qua preflight (--skip-preflight)')
            return True
        c = self.cfg
        cmd = [sys.executable, 'preflight.py', '--weights', self.weights, '--data', c['data'],
               '--img-size', str(c['img_size']), '--attack-freq', c['attack_freq'],
               '--conf-thres', str(c['conf_thres']), '--iou-thres', str(c['iou_thres']),
               '--workers', str(self.num_workers), '--num-images', str(self.n_images),
               '--num-configs', str(len(self.param_pairs)), '--iter-atk', str(c['iter_atk']),
               '--gpu', str(self.gpu), '--out-dir', str(self.model_dir),
               '--json-out', str(self.model_dir / 'preflight.json')]
        if self.img_list:
            cmd += ['--img-list', self.img_list]
        if not c['perceptual_metrics']:
            cmd += ['--no-perceptual']
        code = subprocess.run(cmd).returncode
        if code == 1:
            print('\nBỏ qua model này: preflight không đạt. Chi tiết:', self.model_dir / 'preflight.json')
            return False
        if code == 2:
            rec = json.loads((self.model_dir / 'preflight.json').read_text())['recommended_workers']
            print(f'\n>> Tự giảm số worker {self.num_workers} -> {rec} để không bị OOM')
            self.num_workers = rec
        return True

    def prepare_images(self):
        c = self.cfg
        if not c['filter_images']:
            return True
        from filter_images import default_list_name
        name = default_list_name(self.weights, c['img_size'], c['conf_thres'], c['iou_thres'], c['min_map'],
                                 c['num_images'], c['data'])
        txt = Path('data/filtered') / f'{name}.txt'
        if txt.exists():
            print(f'\n>> Dùng lại danh sách ảnh đã lọc: {txt}')
        else:
            print(f"\n>> Lọc {c['num_images']} ảnh có mAP gốc > {c['min_map']} ...")
            cmd = [sys.executable, 'filter_images.py', '--weights', self.weights, '--data', c['data'],
                   '--img-size', str(c['img_size']), '--conf-thres', str(c['conf_thres']),
                   '--iou-thres', str(c['iou_thres']), '--num', str(c['num_images']), '--min-map', str(c['min_map'])]
            if subprocess.run(cmd, env=cuda_env(self.gpu)).returncode != 0 or not txt.exists():
                print('Dừng: lọc ảnh thất bại')
                return False
        n = len([l for l in txt.read_text().splitlines() if l.strip()])
        if n == 0:
            print('Dừng: không có ảnh nào đạt yêu cầu lọc')
            return False
        if n < c['num_images']:
            print(f'!! Chỉ có {n}/{c["num_images"]} ảnh đạt yêu cầu -> chạy với {n} ảnh')
        self.img_list, self.n_images = str(txt.resolve()), n
        return True

    # ------------------------------------------------------------------------------------------------------------------
    def done_configs(self):
        if not self.overall_csv.exists():
            return set()
        df = pd.read_csv(self.overall_csv)
        if 'model' not in df.columns:
            return set()
        d = df[df['status'] == 'done']
        return set(d['model'].astype(str) + '/' + d['exp_name'].astype(str))

    def run_single(self, eps, alpha, position):
        c = self.cfg
        name = exp_name_of(eps, alpha)
        exp_dir = self.model_dir / name
        res_dir = exp_dir / 'results'
        exp_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, 'test.py', '--weights', self.weights, '--data', c['data'],
               '--img-size', str(c['img_size']), '--batch-size', '1', '--attack_imgs', str(self.n_images),
               '--conf-thres', str(c['conf_thres']), '--iou-thres', str(c['iou_thres']),
               '--iter-atk', str(c['iter_atk']), '--attack_freq', c['attack_freq'],
               '--target_map_reduction', str(c['target_map_reduction']), '--epsilon', str(eps), '--alpha', str(alpha),
               '--max-errors', str(c['max_errors']), '--attack', '--project', str(exp_dir), '--name', 'results',
               '--exist-ok']
        if self.img_list:
            cmd += ['--img-list', self.img_list]
        if not c['perceptual_metrics']:
            cmd += ['--no-perceptual']

        pbar = tqdm(total=self.n_images, desc=f'ε={eps:<6} α={alpha:<6}', position=position, leave=True,
                    ncols=110, colour='cyan')
        t0 = time.time()
        with open(exp_dir / 'run.log', 'w', encoding='utf-8') as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=cuda_env(self.gpu))
            while proc.poll() is None:
                time.sleep(3)
                self._update_bar(pbar, res_dir)
            self._update_bar(pbar, res_dir)
        code = proc.returncode
        pbar.colour = 'green' if code == 0 else 'red'
        pbar.set_description(f"{'✓' if code == 0 else '✗'} ε={eps:<6} α={alpha:<6}")
        pbar.close()

        # ---- Ghi NGAY dòng tổng hợp của cấu hình vào overall_summary.csv ----
        stats = summarize_csv(res_dir / 'attack_summary.csv')
        extra = {}
        cfg_csv = res_dir / 'config_summary.csv'
        if cfg_csv.exists():
            try:
                cs = pd.read_csv(cfg_csv).iloc[0].to_dict()
                extra = {k: cs.get(k) for k in ('dataset_map_clean', 'dataset_map_adv', 'dataset_map_reduction',
                                                   'dataset_map50_clean', 'dataset_map50_adv', 'dataset_map50_reduction',
                                                   'fail_reason') if k in cs}
            except Exception:
                pass
        log_txt = (exp_dir / 'run.log').read_text(encoding='utf-8', errors='ignore')[-20000:].lower()
        status = 'done' if code == 0 else ('oom' if 'out of memory' in log_txt else f'failed(code={code})')
        row = {'model': Path(self.weights).stem, 'exp_name': name, 'epsilon': eps, 'alpha': alpha, 'attack_freq': c['attack_freq'],
               'iter_atk': c['iter_atk'], 'img_size': c['img_size'], 'n_target': self.n_images, **stats, **extra,
               'status': status, 'wall_time_min': round((time.time() - t0) / 60, 2),
               'finished_at': datetime.now().isoformat(timespec='seconds')}
        with self.lock:
            append_row(self.overall_csv, row)
        tqdm.write(f"   -> {Path(self.weights).stem}/{name}: {status} | ảnh {stats.get('n_done')}/{self.n_images} | "
                   f"success {stats.get('success_rate')}% | giảm mAP TB {stats.get('avg_map_reduction')}% | "
                   f"giảm mAP gộp {extra.get('dataset_map_reduction')}% | "
                   f"SSIM {stats.get('avg_ssim')} | LPIPS {stats.get('avg_lpips')}  (đã ghi {self.overall_csv.name})")
        return name, status

    @staticmethod
    def _update_bar(pbar, res_dir):
        p = res_dir / 'config_summary.csv'
        if not p.exists():
            return
        try:
            row = pd.read_csv(p).iloc[0]
            n = int(row.get('n_done', 0) or 0) + int(row.get('n_errors', 0) or 0)
            if n > pbar.n:
                pbar.update(n - pbar.n)
            pbar.set_postfix_str(f"succ {row.get('success_rate')}% | red {row.get('avg_map_reduction')}% | "
                                 f"eta {row.get('eta_min')}m")
        except Exception:
            pass

    # ------------------------------------------------------------------------------------------------------------------
    def run(self):
        print('=' * 80)
        print(f' Kết quả sẽ lưu tại: {self.results_dir}')
        print(f' Model: {[Path(m).stem for m in self.models]}')
        print('=' * 80)
        skipped = []
        for weights in self.models:
            print('\n' + '#' * 80 + f'\n# MODEL: {weights}\n' + '#' * 80)
            if not Path(weights).exists():
                print(f'!! Không thấy {weights} -> bỏ qua')
                skipped.append((weights, 'không có file'))
                continue
            self.weights = weights
            self.cfg = self.cfg_for(weights)
            self.model_dir = self.results_dir / Path(weights).stem
            self.model_dir.mkdir(parents=True, exist_ok=True)
            self.num_workers = self.requested_workers
            self.img_list, self.n_images = '', self.cfg['num_images']
            if not self.preflight() or not self.prepare_images():
                skipped.append((weights, 'preflight / lọc ảnh không đạt'))
                continue
            self.run_model()

        self.print_summary()
        if skipped:
            print('\nModel bị bỏ qua:')
            for w, why in skipped:
                print(f'  - {w}: {why}')
        return 1 if len(skipped) == len(self.models) else 0

    def cfg_for(self, weights):
        """Cấu hình cho 1 model: BASE_CONFIG + ghi đè img_size theo loại model (vd YOLO-CCA)."""
        cfg = dict(self.base_cfg)
        try:
            from model_loader import detect_format
            fmt = detect_format(weights)
        except Exception:
            fmt = None
        size = IMG_SIZE_BY_FORMAT.get(fmt)
        if size and size != cfg['img_size']:
            print(f'>> {Path(weights).name}: định dạng {fmt} -> img_size {cfg["img_size"]} -> {size} '
                  f'(xem IMG_SIZE_BY_FORMAT)')
            cfg['img_size'] = size
        return cfg

    def run_model(self):
        stem = Path(self.weights).stem
        done = self.done_configs()
        todo = [(e, a) for e, a in self.param_pairs if f'{stem}/{exp_name_of(e, a)}' not in done]
        if len(todo) < len(self.param_pairs):
            print(f'>> Resume: bỏ qua {len(self.param_pairs) - len(todo)} cấu hình đã xong')
        print(f'\n>> {stem}: chạy {len(todo)} cấu hình x {self.n_images} ảnh, {self.num_workers} worker song song\n')

        failed = []
        with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
            futs = {ex.submit(self.run_single, e, a, i): (e, a) for i, (e, a) in enumerate(todo)}
            for f in as_completed(futs):
                name, status = f.result()
                if status != 'done':
                    failed.append(futs[f])

        if failed:
            print(f'\n>> Chạy lại tuần tự {len(failed)} cấu hình lỗi: {[exp_name_of(*p) for p in failed]}')
            for i, (e, a) in enumerate(failed):
                self.run_single(e, a, i)

    def print_summary(self):
        if not self.overall_csv.exists():
            print('Không có kết quả nào')
            return
        df = pd.read_csv(self.overall_csv)
        # Giữ dòng mới nhất cho mỗi cấu hình (sau khi chạy lại)
        keys = ['model', 'exp_name'] if 'model' in df.columns else ['exp_name']
        df = df.drop_duplicates(keys, keep='last')
        cols = [c for c in ['model', 'exp_name', 'status', 'n_done', 'success_rate', 'avg_map_reduction', 'dataset_map_reduction', 'avg_original_map',
                            'avg_adversarial_map', 'avg_ssim', 'avg_lpips', 'avg_attack_time'] if c in df.columns]
        pd.set_option('display.width', 200)
        print('\n' + '=' * 80 + '\n KẾT QUẢ TỔNG HỢP\n' + '=' * 80)
        print(df[cols].to_string(index=False))
        print(f'\nFile tổng: {self.overall_csv}')


def main(default_workers=NUM_WORKERS):
    ap = argparse.ArgumentParser(description='Chạy tự động nhiều thực nghiệm tấn công')
    ap.add_argument('--workers', type=int, default=default_workers, help='Số cấu hình chạy song song')
    ap.add_argument('--models', nargs='+', default=None, help='Chỉ chạy các model này (mặc định: MODELS)')
    ap.add_argument('--resume', default='', help='Thư mục experiments/<run> để chạy tiếp')
    ap.add_argument('--num-images', type=int, default=None)
    ap.add_argument('--data', default=None, help='Đổi dataset, vd data/tt100k.yaml (ảnh gốc)')
    ap.add_argument('--no-filter', action='store_true', help='Không lọc ảnh mAP=0')
    ap.add_argument('--skip-preflight', action='store_true')
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()

    cfg = dict(BASE_CONFIG)
    if args.data:
        cfg['data'] = args.data
    if args.num_images:
        cfg['num_images'] = args.num_images
    if args.no_filter:
        cfg['filter_images'] = False
    models = args.models or MODELS
    runner = ExperimentRunner(cfg, PARAM_PAIRS, models, num_workers=args.workers, resume=args.resume or None,
                              skip_preflight=args.skip_preflight, gpu=args.gpu)
    sys.exit(runner.run())


if __name__ == '__main__':
    main()
