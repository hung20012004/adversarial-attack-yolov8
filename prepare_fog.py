"""
Ghép ảnh SƯƠNG MÙ (output_fog_4.zip: 1048 ảnh PNG 2048x2048, không có nhãn) với nhãn của dataset GỐC
(datatt100k/labels/{val,train}) để tạo dataset YOLO dùng cho thực nghiệm:

    data/fog/images/<tên>.png
    data/fog/labels/<tên>.txt
    data/tt100k_fog.yaml        (val = data/fog/images)

Ảnh sương mù giữ nguyên kích thước ảnh gốc nên nhãn YOLO (toạ độ chuẩn hoá) dùng lại được nguyên vẹn.
Tên trùng ở cả train và val (14 ảnh): ưu tiên nhãn val, báo nếu nhãn train khác.

    python prepare_fog.py --fog-dir data/output_fog_4 --labels-root data/datatt100k/labels
"""
import argparse
import os
import shutil
from pathlib import Path

NAMES = ['i2', 'i4', 'i5', 'il100', 'il60', 'il80', 'io', 'ip', 'p10', 'p11', 'p12', 'p19', 'p23', 'p26',
         'p27', 'p3', 'p5', 'p6', 'pg', 'ph4', 'ph4.5', 'ph5', 'pl100', 'pl120', 'pl20', 'pl30',
         'pl40', 'pl5', 'pl50', 'pl60', 'pl70', 'pl80', 'pm20', 'pm30', 'pm55', 'pn', 'pne', 'po', 'pr40', 'w13', 'w32',
         'w55', 'w57', 'w59', 'wo']
IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp'}


def main(opt):
    fog_dir, labels_root, out = Path(opt.fog_dir), Path(opt.labels_root), Path(opt.out)
    if not fog_dir.is_dir():
        raise SystemExit(f'Không thấy thư mục ảnh sương mù: {fog_dir}')
    splits = [s for s in opt.splits.split(',') if (labels_root / s).is_dir()]
    if not splits:
        raise SystemExit(f'Không thấy nhãn gốc trong {labels_root}/{{{opt.splits}}} -> cần giải nén dataset gốc '
                         f'(ít nhất phần labels)')

    img_out, lab_out = out / 'images', out / 'labels'
    img_out.mkdir(parents=True, exist_ok=True)
    lab_out.mkdir(parents=True, exist_ok=True)

    imgs = sorted(p for p in fog_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    n_ok, missing, conflict = 0, [], []
    for p in imgs:
        found = [labels_root / s / f'{p.stem}.txt' for s in splits if (labels_root / s / f'{p.stem}.txt').exists()]
        if not found:
            missing.append(p.name)
            continue
        label = found[0]  # thứ tự splits: val trước
        if len(found) > 1 and any(f.read_text().split() != label.read_text().split() for f in found[1:]):
            conflict.append(p.stem)
        dst = img_out / p.name
        if not dst.exists():
            if opt.mode == 'move':
                shutil.move(str(p), dst)
            elif opt.mode == 'link':
                os.symlink(p.resolve(), dst)
            else:
                shutil.copy2(p, dst)
        shutil.copyfile(label, lab_out / f'{p.stem}.txt')
        n_ok += 1

    yaml_path = Path(opt.yaml)
    yaml_path.write_text(
        f"# Ảnh sương mù (output_fog_4) + nhãn gốc TT100K\n"
        f"train: {img_out.resolve()}\nval: {img_out.resolve()}\n\nnc: {len(NAMES)}\n"
        f"names: {NAMES}\n", encoding='utf-8')

    print(f'Ảnh sương mù: {len(imgs)} | ghép được nhãn: {n_ok} | không có nhãn (bỏ qua): {len(missing)}')
    if missing:
        print('  vd thiếu nhãn:', missing[:5])
    if conflict:
        print(f'  {len(conflict)} ảnh có nhãn train KHÁC nhãn val (đã dùng nhãn val): {conflict[:10]}')
    print(f'Dataset: {out}/images + {out}/labels  |  yaml: {yaml_path}')
    if n_ok == 0:
        raise SystemExit(1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Ghép ảnh sương mù với nhãn gốc TT100K')
    ap.add_argument('--fog-dir', default='data/output_fog_4')
    ap.add_argument('--labels-root', default='data/datatt100k/labels')
    ap.add_argument('--splits', default='val,train', help='Thứ tự ưu tiên tìm nhãn')
    ap.add_argument('--out', default='data/fog')
    ap.add_argument('--yaml', default='data/tt100k_fog.yaml')
    ap.add_argument('--mode', default='move', choices=['move', 'copy', 'link'],
                    help='move: chuyển ảnh sang data/fog/images (mặc định, không tốn thêm ổ đĩa)')
    main(ap.parse_args())
