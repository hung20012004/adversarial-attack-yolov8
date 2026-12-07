"""
Lọc trước ảnh cho thực nghiệm: chỉ giữ ảnh mà mô hình phát hiện được trên ảnh SẠCH (mAP gốc > --min-map).

Lý do: ảnh có mAP gốc = 0 thì target_map = 0 nên attacker coi là "thành công" ngay vòng đầu,
làm sai lệch success_rate / map_reduction. Lọc 1 lần, mọi cấu hình (eps, alpha) dùng chung
đúng cùng một tập ảnh -> so sánh công bằng.

mAP được tính bằng CHÍNH hàm DCT4OD_mAP.compute_map, cùng tiền xử lý, cùng fp32 như test.py,
nên giá trị original_map ở đây khớp với original_map lúc tấn công.

Đầu ra:
    data/filtered/<tên>.txt   danh sách đường dẫn tuyệt đối (truyền vào test.py --img-list)
    data/filtered/<tên>.csv   mAP gốc của từng ảnh đã quét (kept = 1 nếu được chọn)
    data/filtered/<tên>.json  tham số dùng để lọc

Ví dụ:
    python filter_images.py --weights yolov8_best.pt --num 500
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from dct_attack import DCT4OD_mAP, set_seed
from model_loader import load_model
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.utils import DEFAULT_CFG


def default_list_name(weights, img_size, conf, iou, min_map, num, data='data/tt100k_fog.yaml'):
    return f"{Path(data).stem}_{Path(weights).stem}_img{img_size}_conf{conf}_iou{iou}_min{min_map}_n{num}"


def main(opt):
    set_seed(0)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model = load_model(opt.weights, device)
    with open(opt.data) as f:
        data_dict = yaml.load(f, Loader=yaml.SafeLoader)
    src = opt.img_list or data_dict[opt.task]
    names = model.names if hasattr(model, 'names') else {i: f'class{i}' for i in range(int(data_dict['nc']))}

    gs = max(int(model.stride.max()), 32) if hasattr(model, 'stride') else 32
    cfg = get_cfg(DEFAULT_CFG)
    cfg.imgsz, cfg.rect, cfg.cache, cfg.single_cls = opt.img_size, False, False, False
    cfg.task, cfg.classes, cfg.fraction = 'detect', None, 1.0
    dataset = build_yolo_dataset(cfg, src, 1, data_dict, mode='val', rect=False, stride=gs)
    dataloader = build_dataloader(dataset, 1, 0, shuffle=False, rank=-1, drop_last=False, pin_memory=True)

    # Chỉ dùng compute_map của attacker (freq/eps không ảnh hưởng)
    attacker = DCT4OD_mAP(model=model, epsilon=0.1, max_iter=1, step_size=0.01, target_map_reduction=1.0,
                          conf_thres=opt.conf_thres, iou_thres=opt.iou_thres, img_size=opt.img_size,
                          names=names, freq_type='all')

    out_dir = Path(opt.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = opt.name or default_list_name(opt.weights, opt.img_size, opt.conf_thres, opt.iou_thres, opt.min_map, opt.num,
                                           opt.data)
    txt_path, csv_path, meta_path = out_dir / f'{name}.txt', out_dir / f'{name}.csv', out_dir / f'{name}.json'

    kept, scanned, no_label = [], 0, 0
    t0 = time.time()
    with open(csv_path, 'w', newline='', encoding='utf-8') as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=['image_path', 'n_labels', 'original_map', 'original_map50', 'kept'])
        w.writeheader()
        pbar = tqdm(dataloader, desc='Lọc ảnh', total=len(dataloader))
        for batch in pbar:
            scanned += 1
            img = batch['img'].to(device).float() / 255.0
            _, _, height, width = img.shape
            targets = torch.cat([batch['batch_idx'].view(-1, 1), batch['cls'].view(-1, 1), batch['bboxes']], 1).to(device)
            path = os.path.abspath(batch['im_file'][0])
            if len(targets) == 0:
                no_label += 1
                w.writerow({'image_path': path, 'n_labels': 0, 'original_map': 0, 'original_map50': 0, 'kept': 0})
                continue

            shapes = []
            for ori, pad in zip(batch['ori_shape'], batch['ratio_pad']):
                ori = ori.cpu().numpy() if isinstance(ori, torch.Tensor) else ori
                pad = pad.cpu().numpy() if isinstance(pad, torch.Tensor) else pad
                shapes.append((ori, pad))

            # Giống hệt DCT4OD_mAP.run(): scale targets về pixel rồi compute_map
            ts = targets.clone()
            ts[:, 2:6] *= torch.tensor([width, height, width, height], device=device, dtype=ts.dtype)
            with torch.no_grad():
                preds = attacker._extract_predictions(model(img))
                m = attacker.compute_map(preds, ts, img, shapes)

            keep = m['map'] > opt.min_map
            if keep:
                kept.append(path)
            w.writerow({'image_path': path, 'n_labels': len(targets), 'original_map': round(m['map'], 6),
                        'original_map50': round(m['map50'], 6), 'kept': int(keep)})
            fcsv.flush()
            pbar.set_postfix(kept=f'{len(kept)}/{opt.num}', ratio=f'{len(kept) / scanned:.0%}')
            if len(kept) >= opt.num:
                break

    # Ghi .txt cuối cùng (atomic) -> chỉ tồn tại khi lọc xong, dùng làm cache
    tmp = txt_path.with_suffix('.txt.tmp')
    tmp.write_text('\n'.join(kept) + '\n', encoding='utf-8')
    os.replace(tmp, txt_path)
    meta = {**vars(opt), 'source': str(src), 'scanned': scanned, 'no_label': no_label, 'kept': len(kept),
            'seconds': round(time.time() - t0, 1)}
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f"\nĐã quét {scanned} ảnh, giữ {len(kept)} ảnh có mAP gốc > {opt.min_map} (bỏ {no_label} ảnh không nhãn)")
    print(f"Danh sách: {txt_path}")
    if len(kept) < opt.num:
        print(f"CẢNH BÁO: chỉ tìm được {len(kept)}/{opt.num} ảnh đạt yêu cầu trong tập dữ liệu.")
    return txt_path, len(kept)


def get_parser():
    p = argparse.ArgumentParser(description='Lọc ảnh có mAP gốc > ngưỡng trước khi tấn công')
    p.add_argument('--weights', default='weights/yolov8_best.pt')
    p.add_argument('--data', default='data/tt100k_fog.yaml')
    p.add_argument('--task', default='val')
    p.add_argument('--img-list', default='', help='Lọc từ file .txt thay vì từ yaml')
    p.add_argument('--img-size', type=int, default=2048)
    p.add_argument('--conf-thres', type=float, default=0.001)
    p.add_argument('--iou-thres', type=float, default=0.65)
    p.add_argument('--num', type=int, default=500, help='Số ảnh cần lấy')
    p.add_argument('--min-map', type=float, default=0.0, help='Giữ ảnh có mAP@.5:.95 gốc > giá trị này')
    p.add_argument('--out-dir', default='data/filtered')
    p.add_argument('--name', default='', help='Tên file đầu ra (mặc định tự sinh theo tham số)')
    return p


if __name__ == '__main__':
    main(get_parser().parse_args())
