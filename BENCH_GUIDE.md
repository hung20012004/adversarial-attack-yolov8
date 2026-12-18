# Đo thử để ước tính thời gian: hướng dẫn và số liệu cần gửi lại

**Mục đích:** đo trên máy mới thuê (GPU 24 GB) xem mỗi cấu hình 500 ảnh mất bao lâu với **từng mô hình × dải**, để chia
việc cho các máy thuê sau cho chính xác. Đây **không phải** lần chạy thực nghiệm thật: kết quả đo chỉ để ước tính,
không đẩy vào các thư mục `adv_*_fog/` trên Drive.

**Tổng thời gian trên RTX 4090:** khoảng 30 phút cài đặt, 10 phút preflight, 5–8 giờ đo các cặp nặng, và thêm khoảng 1–1.5 giờ
nếu đo các cặp nhẹ (tuỳ chọn).

**Cần gửi lại:** toàn bộ nội dung file `bench/BAO_CAO.txt` (tạo ở bước 5), cùng **giá thuê theo giờ** của máy (xem trên trang Vast).

---

## Bước 1. Cài đặt (giống RUN_GUIDE mục 3–4)

```bash
cd /workspace
git clone -b feat/email-notify https://github.com/kiendt04/adversarial-attack-yolov8.git
cd /workspace/adversarial-attack-yolov8
SKIP_PREFLIGHT=1 DOWNLOAD_DATA=1 ORIG_LABELS_ONLY=1 bash setup_env.sh 2>&1 | tee logs_setup.txt
source .venv/bin/activate
for w in weights/*.pt; do python model_loader.py $w 2>&1 | tail -1; done      # 4 model đều load được
ls data/fog/images | wc -l; ls data/fog/labels | wc -l                          # 1048 / 1048
```

Clone **đúng vào `/workspace/adversarial-attack-yolov8`**, vì danh sách ảnh lưu đường dẫn tuyệt đối theo thư mục này.

## Bước 2. Tạo `bench_heavy.py` (nếu repo chưa có)

```bash
cd /workspace/adversarial-attack-yolov8
ls bench_heavy.py 2>/dev/null && echo "đã có, bỏ qua bước này"
```

Nếu chưa có thì chạy nguyên khối dưới đây để tạo file:

```bash
cd /workspace/adversarial-attack-yolov8
cat > bench_heavy.py <<'PYEOF'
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
PYEOF
source .venv/bin/activate && python bench_heavy.py --dry-run
```

`--dry-run` phải in ra GPU và danh sách việc sẽ đo (24 dòng nếu GPU ≥ 20 GB).

## Bước 3. Preflight 4 mô hình (đo VRAM và tốc độ, khoảng 10 phút)

Kiểm tra xem máy chạy được 1 hay 2 worker với từng mô hình. Bước này chưa cần danh sách ảnh.

```bash
cd /workspace/adversarial-attack-yolov8 && source .venv/bin/activate && mkdir -p bench
for w in yolov8_best yolo26 yolov5_best yoloCCA; do
  echo "===== $w ====="
  python preflight.py --weights weights/$w.pt --attack-freq low --workers 2 --num-configs 1 --iter-atk 1000 2>&1 \
    | sed 's/\x1b\[[0-9;]*m//g' | grep -E 'nvidia-smi|VRAM đỉnh|worker|Tốc độ|PREFLIGHT'
done 2>&1 | tee bench/preflight_4models.txt
```

## Bước 4. Đo thử (chạy nền trong tmux)

**Pha 1, bắt buộc: các cặp nặng** (ε = 0.001, 0.003). Đo 4 mô hình × 3 dải × 2 ε = 24 lần, mỗi lần 6 ảnh, theo thứ tự low → mid → high:

```bash
cd /workspace/adversarial-attack-yolov8
tmux new -d -s bench "cd $PWD && source .venv/bin/activate && python bench_heavy.py --k 6 2>&1 | tee -a logs_bench.txt; exec bash"
```

**Pha 2, tuỳ chọn nhưng nên làm: các cặp nhẹ**, dùng để ước tính 5 cặp ε còn lại. Chạy sau khi pha 1 xong (khoảng 1–1.5 giờ):

```bash
cd /workspace/adversarial-attack-yolov8
tmux new -d -s bench2 "cd $PWD && source .venv/bin/activate && python bench_heavy.py --eps 0.005 0.01 --freqs low high --k 4 2>&1 | tee -a logs_bench.txt; exec bash"
```

Theo dõi tiến độ mà không cần vào tmux:

```bash
cd /workspace/adversarial-attack-yolov8
grep -E '^\[|xong|lỗi' logs_bench.txt | tail -6          # lần đo nào đang chạy / vừa xong
source .venv/bin/activate && python bench_heavy.py --report   # bảng ước tính tạm thời
```

Lưu ý:
- **Không chạy thực nghiệm thật cùng lúc** trên GPU này, vì số đo sẽ bị sai.
- Bị ngắt (máy tắt, Ctrl+C) thì chạy lại đúng lệnh cũ. Phần đã đo xong được bỏ qua.
- Cần kết quả gấp: xem `--report` sau khi xong khoảng 6–8 lần đo đầu (dải low). Đó là phần quan trọng nhất.
- Máy Vast mở sẵn session tmux `ssh_tmux`. Muốn xem màn hình đo thì dùng `tmux switch-client -t bench`
  (không dùng `tmux attach`). **Không bấm Ctrl+C trong đó.**

## Bước 5. Thu thập số liệu và gửi lại

Chạy khi đã đo xong, hoặc bất cứ lúc nào nếu muốn gửi kết quả tạm:

```bash
cd /workspace/adversarial-attack-yolov8 && source .venv/bin/activate
{
  echo "=== THỜI ĐIỂM: $(date -u '+%Y-%m-%d %H:%M UTC')"
  echo "=== GPU"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  echo "=== CPU/RAM/DISK"; nproc; free -g | sed -n 2p; df -h / | tail -1
  echo "=== TORCH"; python -c "import torch; print(torch.__version__, torch.version.cuda)"
  echo "=== PREFLIGHT"; cat bench/preflight_4models.txt
  echo "=== DANH SÁCH ẢNH (md5)"; md5sum data/filtered/*_n500.txt
  python bench_heavy.py --report
  echo "=== bench_results.csv"; cat bench/bench_results.csv
  echo "=== LỖI (nếu có)"; grep -E 'lỗi|Traceback|out of memory' logs_bench.txt | tail -5
} 2>&1 | tee bench/BAO_CAO.txt
```

**Gửi lại:** toàn bộ nội dung in ra (cũng lưu ở `bench/BAO_CAO.txt`), kèm **giá thuê/giờ** của máy. Các số liệu này dùng để:

| Số liệu | Dùng để |
|---|---|
| GPU, `sec_per_iter`, `Tốc độ` của preflight | Quy đổi tốc độ máy này so với A4000 (máy 1, máy 2) và các loại GPU khác |
| `VRAM đỉnh / worker`, số worker tối đa | Chọn loại GPU tối thiểu cho từng mô hình |
| `est_hours_500` của ε 0.001 / 0.003 theo mô hình × dải | Thời gian các cấu hình nặng, quyết định số máy và thời điểm xong |
| `avg_iterations`, `pct_hit_cap`, `success_rate` | Mô hình/dải nào khó tấn công; độ tin cậy của ước tính |
| Pha 2 (ε 0.005, 0.01) | Ước tính 5 cặp ε nhẹ còn lại, không cần đo hết |
| md5 danh sách ảnh | Đưa lên Drive làm danh sách chung cho mọi máy (RUN_GUIDE mục 7) |

## Sau khi đo xong

- Nếu máy này sẽ chạy thực nghiệm thật luôn thì giữ máy, làm tiếp từ RUN_GUIDE mục 5. Các danh sách 500 ảnh vừa lọc trong
  `data/filtered/` dùng luôn được.
- Có thể xoá kết quả đo để lấy lại ổ đĩa: `rm -rf bench/*/` (giữ lại `bench/bench_results.csv`, `bench/BAO_CAO.txt`).
- Nếu có rclone (RUN_GUIDE mục 5), đẩy các danh sách ảnh mới lên Drive cho các máy khác dùng chung:
  `rclone copy --ignore-existing data/filtered/ foggy4:adv_image_lists/ --include '*_n500.txt'`

---

### Câu lệnh mẫu giao cho Claude trên máy này

```text
Làm theo /workspace/adversarial-attack-yolov8/BENCH_GUIDE.md (chưa có repo thì clone theo bước 1 trước).
Mục đích: đo thử để ước tính thời gian, không phải chạy thực nghiệm thật. Không đổi tham số nào trong bench_heavy.py.
Làm bước 1–4 (pha 1 rồi pha 2), xong thì làm bước 5 và đưa tôi toàn bộ nội dung bench/BAO_CAO.txt.
Không tự cấu hình rclone/email, không commit/push git.
