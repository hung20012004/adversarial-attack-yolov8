#!/usr/bin/env python3
"""Đo thử các cặp NẶNG NHẤT (mặc định ε = 0.001 và 0.003, alpha 0.005) trên một mẫu nhỏ ảnh,
để ước tính thời gian chạy đủ 500 ảnh cho từng (mô hình, dải tần) trên máy này.

Gọi test.py với ĐÚNG tham số như auto_attack.py (img 2048, conf 0.001, iou 0.65, iter_atk 1000,
target_map_reduction 1.0, max_errors 5), chỉ khác: chạy trên K ảnh rải đều trong danh sách 500 ảnh
của mô hình (data/filtered/..._n500.txt). Chưa có danh sách thì tự lọc giống hệt auto_attack.py.

    python bench_heavy.py                                  # 4 mô hình x 3 dải x 2 ε, K=6 ảnh
    python bench_heavy.py --models yolo26 yolov5 --k 8     # chỉ vài mô hình
    python bench_heavy.py --freqs low                      # chỉ dải low
    python bench_heavy.py --dry-run                        # chỉ in việc sẽ làm
    python bench_heavy.py --report                         # in bảng ước tính từ kết quả đã có

Chạy lại lệnh cũ thì phần đã đo xong được bỏ qua. Kết quả: bench/bench_results.csv
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

WEIGHTS = {'yolov8': 'weights/yolov8_best.pt', 'yolo26': 'weights/yolo26.pt',
           'yolov5': 'weights/yolov5_best.pt', 'yoloCCA': 'weights/yoloCCA.pt'}
DATA, IMG, CONF, IOU, NUM, MIN_MAP = 'data/tt100k_fog.yaml', 2048, 0.001, 0.65, 500, 0.0
ITER, TARGET, ALPHA, MAX_ERR = 1000, 1.0, 0.005, 5
MIN_VRAM_GB = {'yolo26': 20}
COLS = ['model', 'freq', 'epsilon', 'alpha', 'k', 'n_done', 'n_errors', 'success_rate', 'avg_iterations',
        'pct_hit_cap', 'sec_per_img', 'sec_per_iter', 'est_hours_500', 'max_hours_500', 'wall_s', 'gpu']


def exp_name(eps, alpha):
    return f'eps_{eps}_alpha_{alpha}'.replace('.', '_')


def ensure_list(weights, dry):
    from filter_images import default_list_name
    txt = Path('data/filtered') / f'{default_list_name(weights, IMG, CONF, IOU, MIN_MAP, NUM, DATA)}.txt'
    if txt.exists():
        return txt
    print(f'>> Chưa có {txt} -> lọc {NUM} ảnh (giống auto_attack.py)', flush=True)
    if dry:
        return txt
    cmd = [sys.executable, 'filter_images.py', '--weights', weights, '--data', DATA, '--img-size', str(IMG),
           '--conf-thres', str(CONF), '--iou-thres', str(IOU), '--num', str(NUM), '--min-map', str(MIN_MAP)]
    if subprocess.run(cmd).returncode != 0 or not txt.exists():
        sys.exit(f'Lọc ảnh cho {weights} thất bại')
    return txt


def make_sample(txt, k, out_dir, stem):
    lines = [l for l in txt.read_text().splitlines() if l.strip()]
    idx = sorted({min(len(lines) - 1, int((i + 0.5) * len(lines) / k)) for i in range(k)})
    sample = out_dir / f'{stem}_sample_k{k}.txt'
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text('\n'.join(lines[i] for i in idx) + '\n')
    return sample, len(idx)


def summarize(csv_path):
    d = pd.read_csv(csv_path)
    err = d['error'].notna() & (d['error'].astype(str).str.strip() != '') if 'error' in d else pd.Series(False, index=d.index)
    ok = d[~err]
    it = ok['iterations_ran'].sum()
    return dict(n_done=len(ok), n_errors=int(err.sum()),
                success_rate=round(100 * ok['success'].astype(str).str.lower().eq('true').mean(), 1) if len(ok) else None,
                avg_iterations=round(ok['iterations_ran'].mean(), 1) if len(ok) else None,
                pct_hit_cap=round(100 * (ok['iterations_ran'] >= ITER).mean(), 1) if len(ok) else None,
                sec_per_img=round(ok['attack_time_s'].mean(), 2) if len(ok) else None,
                sec_per_iter=round(ok['attack_time_s'].sum() / it, 4) if it else None)


def report(res_csv):
    if not res_csv.exists():
        print('Chưa có kết quả nào'); return
    d = pd.read_csv(res_csv).drop_duplicates(['model', 'freq', 'epsilon'], keep='last')
    pd.set_option('display.width', 200)
    print('\n' + '=' * 100 + '\n ƯỚC TÍNH THỜI GIAN 1 CẤU HÌNH (500 ảnh, 1 worker) TRÊN MÁY NÀY\n' + '=' * 100)
    print(d[['model', 'freq', 'epsilon', 'n_done', 'n_errors', 'success_rate', 'avg_iterations', 'pct_hit_cap',
             'sec_per_img', 'sec_per_iter', 'est_hours_500', 'max_hours_500']].to_string(index=False))
    t = d.groupby(['model', 'freq'])['est_hours_500'].sum().unstack('freq')
    print('\nTổng giờ của các cặp đã đo, theo (mô hình x dải):')
    print(t.round(1).to_string())
    print(f"\nGPU: {d['gpu'].iloc[-1]} | Ước tính = sec_per_img x 500 / 3600 (+3% chi phí đánh giá/ghi file). "
          'max_hours_500 = trần khi mọi ảnh chạy đủ 1000 vòng.')
    print(f'File: {res_csv}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', default=list(WEIGHTS), choices=list(WEIGHTS))
    ap.add_argument('--freqs', nargs='+', default=['low', 'mid', 'high'], choices=['low', 'mid', 'high'])
    ap.add_argument('--eps', nargs='+', type=float, default=[0.001, 0.003])
    ap.add_argument('--k', type=int, default=6, help='Số ảnh đo cho mỗi cấu hình (mặc định 6)')
    ap.add_argument('--out', default='bench')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args()
    out = Path(a.out); res_csv = out / 'bench_results.csv'
    if a.report:
        report(res_csv); return

    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
    print(f'GPU: {gpu} ({vram:.1f} GB)')
    models = []
    for m in a.models:
        if vram < MIN_VRAM_GB.get(m, 0):
            print(f'!! Bỏ qua {m}: cần >= {MIN_VRAM_GB[m]} GB VRAM, máy này {vram:.1f} GB')
        else:
            models.append(m)

    samples = {}
    for m in models:
        txt = ensure_list(WEIGHTS[m], a.dry_run)
        samples[m] = make_sample(txt, a.k, out, Path(WEIGHTS[m]).stem) if txt.exists() else (None, a.k)

    done = set()
    if res_csv.exists():
        r = pd.read_csv(res_csv)
        done = set(zip(r.model, r.freq, r.epsilon.round(6), r.k))
    jobs = [(f, m, e) for f in a.freqs for m in models for e in a.eps if (m, f, round(e, 6), a.k) not in done]
    print(f'>> {len(jobs)} lần đo x {a.k} ảnh (thứ tự: dải {a.freqs}, ε {a.eps})')
    for i, (f, m, e) in enumerate(jobs, 1):
        print(f'   {i:2d}. {m:8s} {f:4s} ε={e}')
    if a.dry_run:
        return

    for i, (f, m, e) in enumerate(jobs, 1):
        w = WEIGHTS[m]; sample, k = samples[m]
        exp_dir = out / Path(w).stem / f / exp_name(e, ALPHA)
        exp_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, 'test.py', '--weights', w, '--data', DATA, '--img-size', str(IMG), '--batch-size', '1',
               '--attack_imgs', str(k), '--conf-thres', str(CONF), '--iou-thres', str(IOU), '--iter-atk', str(ITER),
               '--attack_freq', f, '--target_map_reduction', str(TARGET), '--epsilon', str(e), '--alpha', str(ALPHA),
               '--max-errors', str(MAX_ERR), '--attack', '--project', str(exp_dir), '--name', 'results', '--exist-ok',
               '--img-list', str(sample)]
        print(f'\n[{i}/{len(jobs)}] {time.strftime("%H:%M:%S")} {m} {f} ε={e} ({k} ảnh) ...', flush=True)
        t0 = time.time()
        with open(exp_dir / 'run.log', 'w', encoding='utf-8') as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        wall = time.time() - t0
        csv_path = exp_dir / 'results' / 'attack_summary.csv'
        if code != 0 or not csv_path.exists():
            print(f'   !! lỗi (mã {code}), xem {exp_dir / "run.log"}'); continue
        s = summarize(csv_path)
        spi = s['sec_per_iter'] or 0
        row = dict(model=m, freq=f, epsilon=e, alpha=ALPHA, k=k, **s, gpu=gpu, wall_s=round(wall, 1),
                   est_hours_500=round((s['sec_per_img'] or 0) * NUM * 1.03 / 3600, 1),
                   max_hours_500=round(spi * ITER * NUM * 1.03 / 3600, 1))
        pd.DataFrame([row])[COLS].to_csv(res_csv, mode='a', header=not res_csv.exists(), index=False)
        print(f"   xong {wall / 60:.1f} phút | SR {s['success_rate']}% | {s['avg_iterations']} vòng/ảnh | "
              f"{s['sec_per_img']} s/ảnh -> ~{row['est_hours_500']} giờ cho 500 ảnh (trần {row['max_hours_500']} giờ)")
    report(res_csv)


if __name__ == '__main__':
    main()
