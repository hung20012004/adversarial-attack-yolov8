# Tấn công đối nghịch miền tần số (DCT) lên YOLO — TT100K

## Quy trình nhanh

```bash
bash setup_env.sh                      # 1. cài toàn bộ + tải 4 model + kiểm tra GPU
DOWNLOAD_DATA=1 bash setup_env.sh      # 2. tải ảnh sương mù + nhãn từ dataset gốc -> data/fog/ (hoặc làm tay, xem mục 2)
source .venv/bin/activate
python preflight.py --weights weights/yolov8_best.pt --workers 2 --num-configs 8   # 3. kiểm tra lại với dữ liệu thật
python auto_attack.py                  # 4. chạy tất cả model x tất cả cấu hình trên ẢNH SƯƠNG MÙ
```

Dữ liệu chạy chính là **ảnh sương mù**; ảnh gốc chủ yếu để test (`--data data/tt100k.yaml`) và để lấy nhãn — xem mục 2.

## 1. Cài đặt — `setup_env.sh`

Yêu cầu: Linux, driver NVIDIA (`nvidia-smi` chạy được), Python ≥ 3.9, `git`, internet.

Script làm lần lượt (chạy lại nhiều lần vẫn an toàn, bước nào xong rồi sẽ bỏ qua):

| Bước | Việc |
|---|---|
| 1 | Đọc phiên bản CUDA mà driver hỗ trợ, chọn bản PyTorch tương ứng (cu118 → cu128; GPU RTX 50xx cần cu128) |
| 2 | Tạo `.venv` |
| 3 | Cài PyTorch đúng bản CUDA, kiểm tra chạy được kernel thật trên GPU |
| 4 | Cài `requirements.txt`; nếu opencv lỗi `libGL.so.1` (hay gặp trên server) thì tự chuyển sang `opencv-python-headless` |
| 5 | Tải sẵn trọng số AlexNet cho LPIPS (lúc chạy không cần internet) |
| 6 | Clone code yolov5 + yolov7 (ghim commit) vào `third_party/` — cần để load `yolov5_best.pt` (`yoloCCA.pt` dùng code có sẵn trong `yolocca/`) |
| 6b | Tải **tất cả** model trong [thư mục Drive](https://drive.google.com/drive/folders/1kx-Uk4pi5vJPJFssoh5nIDTigEoADlEe) vào `weights/`, rồi thử load từng model |
| 7 | (nếu `DOWNLOAD_DATA=1`) tải ảnh sương mù + dataset gốc, ghép ảnh sương mù với nhãn gốc (`prepare_fog.py`) → `data/fog/` + `data/tt100k_fog.yaml`; tạo `data/tt100k.yaml` (ảnh gốc) |
| 8 | Chạy `preflight.py` cho từng model |

Biến tuỳ chọn:

```bash
USE_CURRENT_ENV=1 bash setup_env.sh   # cài vào env đang dùng (docker / conda), không tạo .venv
TORCH_CUDA=cu124  bash setup_env.sh   # ép bản CUDA của torch
PYTHON=python3.11 bash setup_env.sh   # chọn trình thông dịch
SKIP_PREFLIGHT=1  bash setup_env.sh   # bỏ bước 8
DOWNLOAD_DATA=1   bash setup_env.sh   # tải dữ liệu (cần ~40 GB trống); thêm KEEP_ZIP=1 để giữ file zip
DOWNLOAD_DATA=1 ORIG_LABELS_ONLY=1 bash setup_env.sh   # từ bộ gốc chỉ giải nén nhãn (đủ cho thực nghiệm sương mù, ~20 GB trống)
WEIGHTS_FOLDER=<url thư mục Drive> bash setup_env.sh
```

Cài tay (nếu không dùng script): cài PyTorch theo https://pytorch.org/get-started/locally/ → `pip install -r requirements.txt`
→ clone `ultralytics/yolov5` và `WongKinYiu/yolov7` vào `third_party/` (commit ghi trong `setup_env.sh`)
→ tải model vào `weights/` → chuẩn bị dữ liệu như mục 2.

## 2. Dữ liệu

> **Ảnh cần chạy thực nghiệm là ẢNH SƯƠNG MÙ.**
> Ảnh gốc chủ yếu để test (chạy thử, đối chiếu), và để lấy nhãn cho ảnh sương mù.

| | Ảnh sương mù — **dữ liệu chạy chính** | Ảnh gốc — **để test** |
|---|---|---|
| Link | [output_fog_4.zip](https://drive.google.com/file/d/1X5pdPAgznM4GvHiBDHtk-wAuz_RUY94t/view?usp=sharing) (~2.4 GB) | [datatt100k.zip](https://drive.google.com/file/d/1Fmbph1NbTFhbXw3D3wCsXagcW6kxAOpq/view?usp=sharing) (~15.7 GB) |
| Nội dung | 1.048 ảnh PNG 2048×2048, **không kèm nhãn** | TT100K: 18.517 ảnh train + 3.284 ảnh val, có nhãn, 45 lớp (id 0–44) |
| Sau khi chuẩn bị | `data/fog/images` + `data/fog/labels` | `data/datatt100k/images/{train,val}` + `labels/{train,val}` |
| File yaml | `data/tt100k_fog.yaml` — **mặc định** của mọi script | `data/tt100k.yaml` — chỉ dùng khi truyền `--data data/tt100k.yaml` |

Model: [thư mục Google Drive](https://drive.google.com/drive/folders/1kx-Uk4pi5vJPJFssoh5nIDTigEoADlEe) (4 model, xem mục 3);
`setup_env.sh` tự tải vào `weights/`.

**Nhãn của ảnh sương mù:** ảnh sương mù giữ nguyên tên file và kích thước 2048×2048 của ảnh gốc, nên `prepare_fog.py` lấy
nhãn YOLO từ bộ gốc theo tên file. Cả 1.048 ảnh đều có nhãn: 1.034 ảnh chỉ có ở `val`, 14 ảnh có tên ở cả `train` và `val`
(dùng nhãn `val`, có báo nếu nhãn train khác). Vì vậy **vẫn cần bộ gốc**, ít nhất là phần `labels/`.

### Chuẩn bị

Tự động:

```bash
DOWNLOAD_DATA=1 bash setup_env.sh                      # tải cả 2 bộ (cần ~40 GB trống)
DOWNLOAD_DATA=1 ORIG_LABELS_ONLY=1 bash setup_env.sh   # chỉ chạy ảnh sương mù: bộ gốc chỉ giải nén nhãn (~20 GB trống)
```

Làm tay:

```bash
unzip output_fog_4.zip -d data/                        # ảnh sương mù -> data/output_fog_4/
unzip datatt100k.zip -d data/                          # ảnh gốc (hoặc chỉ nhãn: unzip datatt100k.zip 'datatt100k/labels/*' -d data/)
python prepare_fog.py --fog-dir data/output_fog_4 --labels-root data/datatt100k/labels
# -> data/fog/images, data/fog/labels, data/tt100k_fog.yaml
```

### Chạy

```bash
python auto_attack.py                                  # ảnh sương mù (mặc định)
python auto_attack.py --data data/tt100k.yaml          # test trên ảnh gốc
```

`data/tt100k.yaml` (ảnh gốc) do `setup_env.sh` tạo. Nếu tạo tay thì sửa đường dẫn cho đúng máy:

```yaml
train: /đường/dẫn/tới/repo/data/datatt100k/images/train
val:   /đường/dẫn/tới/repo/data/datatt100k/images/val
nc: 45
names: ['i2','i4','i5','il100','il60','il80','io','ip','p10','p11','p12','p19','p23','p26',
        'p27','p3','p5','p6','pg','ph4','ph4.5','ph5','pl100','pl120','pl20','pl30',
        'pl40','pl5','pl50','pl60','pl70','pl80','pm20','pm30','pm55','pn','pne','po','pr40','w13','w32',
        'w55','w57','w59','wo']
```

Ảnh sương mù làm model phát hiện kém hơn, nên trong 1.048 ảnh có thể **không đủ 500 ảnh có mAP gốc > 0**. Khi đó
runner báo số ảnh lọc được và chạy với đúng số ảnh đó.

## 3. Các model hỗ trợ

`model_loader.py` tự nhận ra loại checkpoint (đọc file, không cần khai báo) và đưa tất cả về cùng một dạng đầu ra như YOLOv8.

| File trong `weights/` | Kiến trúc / nguồn | Cách xử lý khi tấn công |
|---|---|---|
| `yolov8_best.pt` | YOLOv8 (ultralytics) | dùng trực tiếp |
| `yolo26.pt` | YOLO26 (ultralytics) | head end-to-end tính trên feature đã `detach()` nên **không có gradient về ảnh** → tự chuyển sang nhánh one2many + NMS (giống YOLOv8) |
| `yolov5_best.pt` | **YOLOv5x** (depth 1.33, width 1.25), repo `ultralytics/yolov5` commit `eed9bc19` (đúng commit lúc train, đã ghim trong `setup_env.sh`), fine-tune từ `yolov5x.pt` | code ở `third_party/yolov5`; điểm = objectness × class (đúng như NMS gốc của YOLOv5) |
| `yoloCCA.pt` | **YOLO-CCA**: YOLOv7 + CCA, train bằng `yolov7-cca.yaml` (4 khối ELAN ở head → `CCA`: ngữ cảnh cục bộ + toàn cục + TransformerBlock) | code nhóm ở `yolocca/`, tự nhận diện khi checkpoint có lớp `CCA`; `IDetect` gán in-place lên output sigmoid nên điểm được tính lại từ logits; attention trên toàn bộ feature map nên `auto_attack.py` tự dùng `img_size` 640 (`IMG_SIZE_BY_FORMAT`). Kiểm tra: `python check_cca.py weights/yoloCCA.pt` |

Cả 4 model đều 45 lớp TT100K, cùng thứ tự `names` như yaml trên. Thông tin "nguồn" ở trên đọc từ chính checkpoint
(cấu hình yaml, thông tin git lưu lúc train).

Kiểm tra nhanh 1 model: `python model_loader.py weights/yoloCCA.pt` → in loại, số lớp, stride.
Preflight báo **lỗi nếu số lớp của model khác `nc` trong yaml** (lệch lớp thì mAP vô nghĩa).

## 4. Kiểm tra máy trước khi chạy — `preflight.py`

```bash
python preflight.py --weights weights/yolov5_best.pt --img-size 2048 --attack-freq low \
                    --workers 2 --num-images 500 --num-configs 8 --iter-atk 2000
```

Không đoán theo lý thuyết: chạy thử thật 10 vòng tấn công (đúng model, `img_size`, `attack_freq`, LPIPS) trên ảnh thật,
đo VRAM cao nhất + overhead CUDA, nhân hệ số an toàn 1.25 (`--safety`). Kiểm tra:

- thư viện, opencv, code yolov5/yolov7 (nếu model cần)
- driver, GPU, torch có chạy được kernel trên GPU này không, tiến trình khác đang chiếm GPU
- weights, yaml, số ảnh / labels, số lớp model = `nc`
- ổ đĩa đủ chỗ lưu PNG, RAM
- **số worker song song tối đa không bị OOM**, tốc độ (s/vòng) và ước lượng tổng thời gian

Mã thoát: `0` đạt · `2` đạt nhưng phải giảm worker · `1` không chạy được. Chưa có dataset thì thêm `--skip-data`
(chạy thử bằng ảnh ngẫu nhiên). Kết quả chi tiết ghi ra `--json-out`.

## 5. Chạy thực nghiệm — `auto_attack.py`

Sửa phần đầu file `auto_attack.py`:

- `MODELS` — danh sách model chạy lần lượt (mặc định cả 4)
- `BASE_CONFIG` — `data` (mặc định `data/tt100k_fog.yaml` = ảnh sương mù), `img_size`, `num_images` (500), `iter_atk`, `attack_freq`, `filter_images`, ...
- `PARAM_PAIRS` — các cặp `(epsilon, alpha)`
- `NUM_WORKERS` — số cấu hình chạy song song

```bash
python auto_attack.py                                   # tất cả model, tuần tự
python auto_attack.py --workers 2                       # song song 2 cấu hình (= python auto_attack_multi.py)
python auto_attack.py --models weights/yolo26.pt        # chỉ chạy model chỉ định
python auto_attack.py --num-images 100                  # đổi số ảnh
python auto_attack.py --data data/tt100k.yaml           # test trên ảnh gốc (mặc định chạy ảnh sương mù)
python auto_attack.py --resume experiments/<run>        # chạy tiếp sau khi bị dừng, bỏ qua cấu hình đã xong
python auto_attack.py --no-filter                       # không lọc ảnh mAP = 0
python auto_attack.py --skip-preflight --gpu 1          # bỏ preflight / chọn GPU
```

Với **mỗi model**: preflight (tự giảm worker nếu thiếu VRAM; không đạt thì bỏ qua model đó) → lọc ảnh → chạy các cấu hình.
Cấu hình lỗi (vd OOM khi chạy song song) được chạy lại 1 lần, tuần tự, ở cuối.

**Lọc ảnh (`filter_images.py`)**: lấy đúng `num_images` ảnh có mAP gốc > 0 *theo từng model* (tính bằng chính hàm
`compute_map` của attacker), lưu cache ở `data/filtered/` nên chỉ lọc 1 lần; mọi cấu hình của cùng model dùng chung tập ảnh.
Ảnh mAP gốc = 0 bị loại vì attacker coi chúng là "thành công" ngay vòng đầu → làm sai success rate.
Chạy riêng: `python filter_images.py --weights weights/yolov8_best.pt --num 500`.

**Báo email khi chạy xong / bị dừng (`notify_run.py`)**: bọc lệnh bất kỳ, gửi email khi lệnh kết thúc
(xong, lỗi, OOM, bị kill, Ctrl+C), kèm N dòng log cuối, file log và `overall_summary.csv`; có `--stall-min` để báo khi treo.

```bash
cp notify.env.example notify.env && chmod 600 notify.env   # điền SMTP (Gmail: dùng App password)
python notify_run.py --test                                 # gửi thử
tmux new -s atk 'python notify_run.py --stall-min 60 -- python auto_attack.py --workers 2'
```

**Chạy 1 thực nghiệm (`test.py`)**:

```bash
python test.py --attack --weights weights/yolov8_best.pt --img-size 2048 --epsilon 0.2 --alpha 0.05 \
               --iter-atk 2000 --attack_freq low --attack_imgs 500 --img-list data/filtered/<file>.txt \
               --project runs/test --name exp
```

Tham số thêm: `--img-list` (danh sách ảnh đã lọc), `--no-perceptual` (bỏ SSIM/LPIPS), `--max-errors` (số ảnh lỗi tối đa, mặc định 5).

## 6. Kết quả / thống kê

```
experiments/<run>/
├── overall_summary.csv              # 1 dòng / (model, cấu hình) — ghi NGAY khi cấu hình đó chạy xong
├── run_config.json
└── <model>/                         # vd yolov8_best, yolo26, yolov5_best, yoloCCA
    ├── preflight.json
    └── eps_0_5_alpha_0_1/
        ├── run.log
        └── results/
            ├── attack_summary.csv   # 1 dòng / ảnh — ghi ngay sau mỗi ảnh
            ├── config_summary.csv   # trung bình của cấu hình — cập nhật sau mỗi ảnh (kèm ETA)
            └── *_adv_FINAL.png
```

| Cột | Ý nghĩa |
|---|---|
| `success_rate` | % ảnh đạt `target_map_reduction` |
| `avg_map_reduction`, `std_map_reduction` | % giảm mAP@.5:.95 trung bình / độ lệch chuẩn |
| `avg_original_map`, `avg_adversarial_map` | mAP trước / sau tấn công (trung bình theo ảnh) |
| `avg/min/max_ssim`, `avg/min/max_lpips` | độ giống ảnh gốc (tính trên GPU, bỏ viền letterbox, ảnh đã lượng tử về uint8 như file PNG) |
| `avg_linf_255` | nhiễu lớn nhất (thang 0–255) |
| `avg_attack_time`, `avg_iterations` | thời gian / số vòng mỗi ảnh |
| `dataset_map_adv`, `dataset_map50_adv` | mAP gộp toàn bộ ảnh sau tấn công |
| `n_done`, `n_errors`, `status` | số ảnh xong / lỗi; `done`, `oom`, `failed(code=...)` |

Ảnh lỗi (vd OOM) có cột `error` và không được tính vào trung bình; quá `max_errors` ảnh lỗi thì dừng cấu hình đó.

## 7. Các file

| File | Vai trò |
|---|---|
| `setup_env.sh` | cài đặt toàn bộ môi trường |
| `preflight.py` | kiểm tra máy / VRAM trước khi chạy |
| `auto_attack.py` | chạy tự động nhiều model × nhiều cấu hình |
| `auto_attack_multi.py` | như trên, mặc định 2 worker |
| `test.py` | chạy 1 thực nghiệm |
| `filter_images.py` | lọc ảnh mAP gốc > 0 |
| `prepare_fog.py` | ghép ảnh sương mù với nhãn của bộ gốc → `data/fog/` + `data/tt100k_fog.yaml` |
| `dct_attack.py` | thuật toán tấn công DCT |
| `model_loader.py` | load YOLOv8 / YOLO26 / YOLOv5 / YOLOv7 / YOLO-CCA về cùng giao diện |
| `yolocca/` | code model YOLO-CCA của nhóm (`models/`, `utils/`, `cfg/yolov7-cca.yaml`) |
| `check_cca.py` | kiểm tra nạp + gradient + VRAM của YOLO-CCA |
| `attack_stats.py` | tính SSIM/LPIPS, ghi CSV thống kê |
| `notify_run.py` | chạy 1 lệnh và gửi email khi lệnh xong / lỗi / bị kill / treo |

## 8. Lỗi thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| `CUDA out of memory` | chạy `preflight.py` để biết số worker an toàn; giảm `--workers`, `img_size`, hoặc `--no-perceptual` |
| `no kernel image is available` | torch không hỗ trợ GPU này → cập nhật driver rồi `TORCH_CUDA=cu128 bash setup_env.sh` |
| `ImportError: libGL.so.1` | `pip uninstall opencv-python && pip install opencv-python-headless` |
| `không thấy code yolov5/yolov7` | `bash setup_env.sh` (bước 6) |
| `No images found` / `Labels` lỗi | kiểm tra đã có `data/fog/images` + `data/fog/labels` (chạy `prepare_fog.py`) và đường dẫn trong `data/tt100k_fog.yaml` |
| `Số lớp model / data` không khớp | model không train trên TT100K 45 lớp, hoặc `names`/`nc` trong yaml sai |
| gdown báo lỗi / quota | Drive giới hạn lượt tải: thử lại sau, hoặc tải tay vào `weights/` |
