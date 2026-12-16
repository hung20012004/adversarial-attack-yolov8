import argparse
import csv
import sys
import time
import yaml
import cv2  
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from model_loader import load_model
from ultralytics.utils import ops
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.metrics import ConfusionMatrix, box_iou
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG

from attack_stats import IMAGE_FIELDS, PerceptualMetrics, summarize_csv, write_row_atomic

if Path('dct_attack.py').exists():
    from dct_attack import DCT4OD_mAP, set_seed
    set_seed(0)
else:
    print("WARNING: dct_attack.py not found")

def xywh2xyxy(x):
    """Convert [x, y, w, h] to [x1, y1, x2, y2]"""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y

def scale_boxes(img1_shape, boxes, img0_shape, ratio_pad=None):
    """Rescale boxes from img1_shape to img0_shape"""
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]
    boxes[..., [0, 2]] -= pad[0]
    boxes[..., [1, 3]] -= pad[1]
    boxes[..., :4] /= gain
    boxes[..., [0, 2]] = boxes[..., [0, 2]].clamp(0, img0_shape[1])
    boxes[..., [1, 3]] = boxes[..., [1, 3]].clamp(0, img0_shape[0])
    return boxes

def compute_ap(recall, precision):
    """Compute AP from recall and precision"""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    try:
        ap = np.trapezoid(np.interp(x, mrec, mpre), x)
    except AttributeError:
        ap = np.trapz(np.interp(x, mrec, mpre), x)
    return ap, mpre, mrec

def ap_per_class(tp, conf, pred_cls, target_cls, plot=False, save_dir=Path(), names=(), eps=1e-16):
    """Compute AP per class"""
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]
    unique_classes, nt = np.unique(target_cls, return_counts=True)
    nc = unique_classes.shape[0]
    px, py = np.linspace(0, 1, 1000), []
    ap, p, r = np.zeros((nc, tp.shape[1])), np.zeros((nc, 1000)), np.zeros((nc, 1000))
    
    for ci, c in enumerate(unique_classes):
        i = pred_cls == c
        n_l, n_p = nt[ci], i.sum()
        if n_p == 0 or n_l == 0:
            continue
        fpc = (1 - tp[i]).cumsum(0)
        tpc = tp[i].cumsum(0)
        recall = tpc / (n_l + eps)
        r[ci] = np.interp(-px, -conf[i], recall[:, 0], left=0)
        precision = tpc / (tpc + fpc)
        p[ci] = np.interp(-px, -conf[i], precision[:, 0], left=1)
        for j in range(tp.shape[1]):
            ap[ci, j], mpre, mrec = compute_ap(recall[:, j], precision[:, j])
    
    f1 = 2 * p * r / (p + r + eps)
    i = f1.mean(0).argmax()
    p, r, f1 = p[:, i], r[:, i], f1[:, i]
    tp = (r * nt.reshape((-1, 1))).round()
    return tp, fpc, p, r, f1, ap, unique_classes.astype(int)

def colorstr(*args):
    colors = {'test': '\033[34m', 'Attack': '\033[31m'}
    string = ' '.join([str(x) for x in args])
    for key, value in colors.items():
        if key in string:
            return f"{value}{string}\033[0m"
    return string

def test(data, weights=None, batch_size=32, imgsz=640, conf_thres=0.001, iou_thres=0.6,
         save_json=False, single_cls=False, augment=False, verbose=False, model=None, dataloader=None,
         save_dir=Path(''), save_txt=False, save_hybrid=False, save_conf=False, plots=False,
         wandb_logger=None, compute_loss=None, half_precision=True, trace=False, is_coco=False, v5_metric=False):

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    save_dir = Path(opt.project) / opt.name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    model = load_model(weights, device)  # hỗ trợ YOLOv8/YOLO26/YOLOv5/YOLOv7/YOLO-CCA
    if getattr(model, 'weights_format', '') == 'yolocca':
        from model_loader import CCA_MAX_IMG_SIZE
        print(f"{colorstr('YOLO-CCA:')} model có module CCA (attention trên toàn bộ feature map)")
        if imgsz > CCA_MAX_IMG_SIZE:
            print(f"{colorstr('YOLO-CCA:')} CẢNH BÁO img_size={imgsz} > {CCA_MAX_IMG_SIZE}: attention ở P3 cần "
                  f"~{(imgsz // 8) ** 4 * 16 / 2**30:.0f} GB/lớp -> gần như chắc chắn OOM, nên dùng --img-size 640")
    
    half = device.type != 'cpu' and half_precision and not opt.attack
    if half:
        model.half()
    model.eval()
    with open(data) as f:
        data_dict = yaml.load(f, Loader=yaml.SafeLoader)
    
    nc = 1 if single_cls else int(data_dict['nc'])
    task = opt.task if opt.task in ('train', 'val', 'test') else 'val'
    
    if opt.attack:
        batch_size = 1
        print(f"{colorstr('Attack:')} Forcing batch_size=1 for attack mode")
    dataset_path = opt.img_list if opt.img_list else data_dict[task]
    gs = max(int(model.stride.max()), 32) if hasattr(model, 'stride') else 32
    
    cfg = get_cfg(DEFAULT_CFG)
    cfg.imgsz = imgsz
    cfg.rect = False
    cfg.cache = False
    cfg.single_cls = single_cls
    cfg.task = 'detect'
    cfg.classes = None
    cfg.fraction = 1.0
    
    dataset = build_yolo_dataset(cfg, dataset_path, batch_size, data_dict, mode='val', rect=False, stride=gs)
    dataloader = build_dataloader(dataset, batch_size, 0, shuffle=False, rank=-1, drop_last=False, pin_memory=True)
    
    print(f"\n{'='*80}")
    print(f"DATALOADER DEBUG:")
    print(f"  Dataset path: {dataset_path}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {imgsz}")
    print(f"{'='*80}\n")

    seen = 0
    names = model.names if hasattr(model, 'names') else {i: f'class{i}' for i in range(nc)}
    confusion_matrix = ConfusionMatrix(names=names)

    s = ('%20s' + '%12s' * 6) % ('Class', 'Images', 'Labels', 'P', 'R', 'mAP@.5', 'mAP@.5:.95')
    p, r, f1, mp, mr, map50, map_val, t0, t1 = 0., 0., 0., 0., 0., 0., 0., 0., 0.
    loss = torch.zeros(3, device=device)
    stats, ap, ap_class = [], [], []
    attack_stats_list = []
    
    attacker = None
    summary_file = None
    summary_writer = None
    metrics = None
    run_start = time.time()
    total_to_attack = min(opt.attack_imgs, len(dataset)) if opt.attack else 0
    config_info = {
        'epsilon': opt.epsilon, 'alpha': opt.alpha, 'attack_freq': opt.attack_freq,
        'iter_atk': opt.max_iter, 'img_size': imgsz, 'target_map_reduction': opt.target_map_reduction,
        'weights': weights, 'img_list': opt.img_list or '',
    }

    def write_config_summary(status, extra=None):
        """Ghi đè config_summary.csv: trung bình chạy của tất cả ảnh đã xong."""
        row = dict(config_info)
        row.update(summarize_csv(save_dir / 'attack_summary.csv'))
        elapsed = time.time() - run_start
        done = row.get('n_done', 0) + row.get('n_errors', 0)
        row['n_target'] = total_to_attack
        row['elapsed_min'] = round(elapsed / 60, 2)
        row['eta_min'] = round(elapsed / done * (total_to_attack - done) / 60, 2) if done else None
        row['status'] = status
        if extra:
            row.update(extra)
        write_row_atomic(save_dir / 'config_summary.csv', row)
    
    if opt.attack:
        print(f"\n{colorstr('Attack:')} Initializing DCT4OD_mAP attacker...")
        attacker = DCT4OD_mAP(
            model=model,
            epsilon=opt.epsilon,
            max_iter=opt.max_iter,
            step_size=opt.step_size,
            target_map_reduction=opt.target_map_reduction,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            img_size=imgsz,
            names=names,
            freq_type=opt.attack_freq
        )
        summary_path = save_dir / 'attack_summary.csv'
        summary_file = open(summary_path, 'w', newline='', encoding='utf-8', buffering=1)
        summary_writer = csv.DictWriter(summary_file, fieldnames=IMAGE_FIELDS, extrasaction='ignore')
        summary_writer.writeheader()
        summary_file.flush()
        metrics = PerceptualMetrics(device, enable=not opt.no_perceptual)
        write_config_summary('running')

    # Thống kê của ẢNH GỐC (chưa tấn công) để sau khi chạy xong tính mAP gộp gốc -> % giảm mAP toàn bộ
    stats_clean = []

    def eval_batch(im, targets, paths, shapes):
        """Chạy model + NMS trên batch ảnh, trả về list (correct, conf, pred_cls, tcls) cho từng ảnh."""
        _, _, height, width = im.shape
        with torch.no_grad():
            out = model(im, augment=augment)
            if isinstance(out, tuple):
                out = out[0]
            out = non_max_suppression(out, conf_thres=conf_thres, iou_thres=iou_thres, multi_label=True)

        res = []
        iouv = torch.linspace(0.5, 0.95, 10).to(device)
        for si, pred in enumerate(out):
            labels = targets[targets[:, 0] == si, 1:]
            nl = len(labels)
            tcls = labels[:, 0].tolist() if nl else []

            if len(pred) == 0:
                if nl:
                    res.append((torch.zeros(0, 10, dtype=torch.bool), torch.Tensor(), torch.Tensor(), tcls))
                continue

            predn = pred.clone()
            scale_boxes(im[si].shape[1:], predn[:, :4], shapes[si][0], shapes[si][1])

            correct = torch.zeros(pred.shape[0], 10, dtype=torch.bool, device=device)
            if nl:
                detected = []
                tcls_tensor = labels[:, 0]
                tbox = xywh2xyxy(labels[:, 1:5])
                tbox[:, [0, 2]] *= width
                tbox[:, [1, 3]] *= height
                scale_boxes(im[si].shape[1:], tbox, shapes[si][0], shapes[si][1])
                for c in torch.unique(tcls_tensor):
                    ti = (c == tcls_tensor).nonzero(as_tuple=False).view(-1)
                    pi = (c == pred[:, 5]).nonzero(as_tuple=False).view(-1)
                    if pi.shape[0]:
                        ious, i = box_iou(predn[pi, :4], tbox[ti]).max(1)
                        detected_set = set()
                        for j in (ious > iouv[0]).nonzero(as_tuple=False):
                            d = ti[i[j]]
                            if d.item() not in detected_set:
                                detected_set.add(d.item())
                                detected.append(d)
                                correct[pi[j]] = ious[j] > iouv
                                if len(detected) == nl:
                                    break
            res.append((correct.cpu(), pred[:, 4].cpu(), pred[:, 5].cpu(), tcls))
        return res

    def dataset_map(stats_list):
        """mAP gộp toàn bộ ảnh từ list thống kê -> (P, R, mAP@.5, mAP@.5:.95)."""
        if not stats_list:
            return 0., 0., 0., 0.
        st = [np.concatenate(x, 0) for x in zip(*stats_list)]
        if not (len(st) and st[0].any()):
            return 0., 0., 0., 0.
        _, _, p_, r_, _, ap_, _ = ap_per_class(*st, plot=False, names=names)
        return float(p_.mean()), float(r_.mean()), float(ap_[:, 0].mean()), float(ap_.mean(1).mean())

    for batch_i, batch in enumerate(tqdm(dataloader, desc=s)):
        img = batch['img'].to(device, non_blocking=True)
        img = img.half() if half else img.float()
        img /= 255.0
        batch_idx = batch['batch_idx'].to(device)
        cls = batch['cls'].to(device)
        bboxes = batch['bboxes'].to(device)
        targets = torch.cat([batch_idx.view(-1, 1), cls.view(-1, 1), bboxes], dim=1)
        
        paths = batch['im_file']
        ori_shape = batch['ori_shape']
        ratio_pad = batch['ratio_pad']
        shapes = []
        for i in range(len(paths)):
            ori = ori_shape[i]
            pad = ratio_pad[i]
            if isinstance(ori, torch.Tensor):
                ori = ori.cpu().numpy()
            if isinstance(pad, torch.Tensor):
                pad = pad.cpu().numpy()
            shapes.append((ori, pad))
        
        nb, _, height, width = img.shape
        img_clean = None

        if attacker and batch_i < opt.attack_imgs:
            img_clean = img.clone()  # giữ ảnh gốc (img sẽ bị thay bằng ảnh tấn công)
            input_dtype = img.dtype
            image_name = Path(paths[0]).name
            summary_item = {'image_name': image_name, 'error': ''}
            try:
                attack_results = attacker.run(
                    original_image=img.clone(),
                    targets=targets,
                    shapes=shapes,
                    image_path=paths[0],
                    save_dir=save_dir
                )

                attack_results['image_name'] = image_name
                adv_img = attack_results.pop('adversarial_image', None)
                attack_stats_list.append(attack_results)

                summary_item.update({
                    'success': bool(attack_results.get('success')),
                    'attack_time_s': round(attack_results.get('attack_time', 0), 2),
                    'iterations_ran': attack_results.get('iterations_ran'),
                    'map_reduction_percent': round(attack_results.get('map_reduction_percent', 0), 2),
                    'original_map': round(attack_results.get('original_metrics', {}).get('map', 0), 4),
                    'adversarial_map': round(attack_results.get('adversarial_metrics', {}).get('map', 0), 4),
                    'original_map50': round(attack_results.get('original_metrics', {}).get('map50', 0), 4),
                })

                if adv_img is not None:
                    summary_item.update(metrics.compute(img.float(), adv_img, shapes[0]))
                    adv_np = adv_img.squeeze(0).permute(1, 2, 0).cpu().detach().numpy() * 255
                    adv_np = adv_np.astype(np.uint8)[:, :, ::-1]
                    save_final_path = save_dir / f"{Path(paths[0]).stem}_adv_FINAL.png"
                    cv2.imwrite(str(save_final_path), adv_np)
                    img = adv_img.to(dtype=input_dtype)
                    del adv_img

            except getattr(torch.cuda, 'OutOfMemoryError', MemoryError) as e:
                summary_item['error'] = 'CUDA_OOM'
                print(f"\nCUDA OUT OF MEMORY tại ảnh {paths[0]}: {e}")
            except Exception as e:
                summary_item['error'] = f"{type(e).__name__}: {e}"[:200]
                print(f"\nError attacking image {paths[0]}: {e}")
                import traceback
                traceback.print_exc()
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Ghi ngay kết quả của ảnh này + cập nhật trung bình chạy của cấu hình
            summary_writer.writerow(summary_item)
            summary_file.flush()
            write_config_summary('running')

            if opt.max_errors and summary_item['error']:
                n_err = summarize_csv(save_dir / 'attack_summary.csv').get('n_errors', 0)
                if n_err >= opt.max_errors:
                    summary_file.close()
                    write_config_summary('failed', {'fail_reason': f'{n_err} ảnh lỗi (>= --max-errors)'})
                    print(f"\n{colorstr('Attack:')} Quá nhiều lỗi ({n_err}), dừng cấu hình này.")
                    sys.exit(3)

        # Ảnh sau tấn công (hoặc ảnh gốc nếu không tấn công)
        t = time.time()
        stats.extend(eval_batch(img, targets, paths, shapes))
        t0 += time.time() - t
        t1 += time.time() - t
        seen += nb

        # Ảnh gốc của chính những ảnh đã tấn công -> dùng tính mAP gộp ban đầu
        if attacker and img_clean is not None:
            stats_clean.extend(eval_batch(img_clean, targets, paths, shapes))

        if opt.attack and batch_i + 1 >= opt.attack_imgs:
            print(f"\n{colorstr('Attack:')} Reached limit of {opt.attack_imgs} images. Stopping.")
            break

    stats = [np.concatenate(x, 0) for x in zip(*stats)]
    if len(stats) and stats[0].any():
        tp, fp, p, r, f1, ap, ap_class = ap_per_class(*stats, plot=plots, save_dir=save_dir, names=names)
        ap50, ap = ap[:, 0], ap.mean(1)
        mp, mr, map50, map_val = p.mean(), r.mean(), ap50.mean(), ap.mean()
        nt = np.bincount(stats[3].astype(np.int64), minlength=nc)
    else:
        nt = torch.zeros(1)

    pf = '%20s' + '%12i' * 2 + '%12.3g' * 4
    print(pf % ('all', seen, nt.sum(), mp, mr, map50, map_val))
    
    if verbose and nc > 1 and len(stats):
        for i, c in enumerate(ap_class):
            print(pf % (names[c], seen, nt[c], p[i], r[i], ap50[i], ap[i]))

    if opt.attack and summary_file:
        summary_file.close()
        # mAP gộp ban đầu (trên đúng các ảnh đã tấn công) và % giảm tính SAU KHI chạy xong
        cp, cr, cmap50, cmap = dataset_map(stats_clean)
        red = (cmap - float(map_val)) / cmap * 100 if cmap > 0 else None
        red50 = (cmap50 - float(map50)) / cmap50 * 100 if cmap50 > 0 else None
        write_config_summary('done', {
            'dataset_P_adv': round(float(mp), 6), 'dataset_R_adv': round(float(mr), 6),
            'dataset_map50_adv': round(float(map50), 6), 'dataset_map_adv': round(float(map_val), 6),
            'dataset_P_clean': round(cp, 6), 'dataset_R_clean': round(cr, 6),
            'dataset_map50_clean': round(cmap50, 6), 'dataset_map_clean': round(cmap, 6),
            'dataset_map_reduction': round(red, 4) if red is not None else None,
            'dataset_map50_reduction': round(red50, 4) if red50 is not None else None,
        })
        print("\n" + "="*80)
        print(" ADVERSARIAL ATTACK SUMMARY")
        print("="*80)
        print(f"Results saved to: {save_dir}")
        print(f"Summary CSV: {summary_path}")
        if attack_stats_list:
             num = len(attack_stats_list)
             success_rate = sum(1 for x in attack_stats_list if x.get('success')) / num
             print(f"Total images attacked: {num}")
             print(f"Success rate: {success_rate:.2%}")
        print(f"mAP@.5:.95 gộp: gốc {cmap:.4f} -> sau {float(map_val):.4f} | giảm "
              f"{red:.2f}%" if red is not None else "mAP gốc = 0, không tính được % giảm")
        print(f"mAP@.5     gộp: gốc {cmap50:.4f} -> sau {float(map50):.4f} | giảm "
              f"{red50:.2f}%" if red50 is not None else "mAP@.5 gốc = 0")
        print("="*80)

    model.float()
    return (mp, mr, map50, map_val, *(loss.cpu() / len(dataloader)).tolist()), np.zeros(nc), (t0, t1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(prog='test.py')
    parser.add_argument('--weights', type=str, default='weights/yolov8_best.pt')
    parser.add_argument('--data', type=str, default='data/tt100k_fog.yaml')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--img-size', type=int, default=2048)
    parser.add_argument('--conf-thres', type=float, default=0.001)
    parser.add_argument('--iou-thres', type=float, default=0.65)
    parser.add_argument('--task', default='val')
    parser.add_argument('--device', default='')
    parser.add_argument('--single-cls', action='store_true')
    parser.add_argument('--augment', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--save-txt', action='store_true')
    parser.add_argument('--save-hybrid', action='store_true')
    parser.add_argument('--save-conf', action='store_true')
    parser.add_argument('--save-json', action='store_true')
    parser.add_argument('--project', default='runs/test')
    parser.add_argument('--name', default='exp')
    parser.add_argument('--exist-ok', action='store_true')
    parser.add_argument('--no-trace', action='store_true')
    parser.add_argument('--v5-metric', action='store_true')
    parser.add_argument('--attack', action='store_true')
    parser.add_argument('--attack_freq', type=str, default='high', choices=['low', 'mid', 'high', 'all'])
    parser.add_argument('--attack_imgs', type=int, default=100)
    parser.add_argument('--epsilon', type=float, default=0.2)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--iter-atk', type=int, default=1000)
    parser.add_argument('--target_map_reduction', type=float, default=1)
    parser.add_argument('--img-list', type=str, default='',
                        help='File .txt chứa danh sách ảnh (từ filter_images.py) thay cho val trong yaml')
    parser.add_argument('--no-perceptual', action='store_true', help='Không tính SSIM/LPIPS')
    parser.add_argument('--max-errors', type=int, default=5,
                        help='Dừng cấu hình nếu số ảnh lỗi (OOM...) đạt ngưỡng này (0 = không dừng)')

    opt = parser.parse_args()
    opt.max_iter = opt.iter_atk 
    opt.step_size = opt.alpha

    print(colorstr('test: ') + ', '.join(f'{k}={v}' for k, v in vars(opt).items()))

    if opt.task in ('train', 'val', 'test'):
        test(opt.data, opt.weights, opt.batch_size, opt.img_size, opt.conf_thres, opt.iou_thres,
             opt.save_json, opt.single_cls, opt.augment, opt.verbose,
             save_txt=opt.save_txt | opt.save_hybrid, save_hybrid=opt.save_hybrid,
             save_conf=opt.save_conf, trace=not opt.no_trace, v5_metric=opt.v5_metric)