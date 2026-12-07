#!/usr/bin/env bash
# ======================================================================================================================
# Cài đặt TOÀN BỘ môi trường cho máy trạm GPU (dataset: tuỳ chọn DOWNLOAD_DATA=1) - chạy lại nhiều lần vẫn an toàn.
#
#   bash setup_env.sh
#
# Làm các việc:
#   1. Kiểm tra driver NVIDIA (nvidia-smi) và phiên bản CUDA mà driver hỗ trợ
#   2. Tạo virtualenv .venv (hoặc dùng env hiện tại nếu USE_CURRENT_ENV=1, vd trong docker/conda)
#   3. Cài PyTorch đúng bản CUDA theo driver (cu118 / cu121 / cu124 / cu126 / cu128)
#   4. Cài requirements.txt, tự sửa lỗi libGL của opencv trên server
#   5. Tải sẵn trọng số AlexNet cho LPIPS (để lúc chạy không cần internet)
#   6. Tải TẤT CẢ model trong thư mục Google Drive -> weights/  (yolov8, yolo26, yolov5, yoloCCA/yolov7)
#      + clone code yolov5 / yolov7 (ghim commit) vào third_party/ để load được model của 2 repo đó
#   7. (tuỳ chọn DOWNLOAD_DATA=1) tải ảnh sương mù + dataset gốc (lấy nhãn), ghép thành data/fog (prepare_fog.py);
#      tạo data/tt100k_fog.yaml (thực nghiệm) và data/tt100k.yaml (ảnh gốc)
#   8. Chạy preflight.py cho TỪNG model (chạy thử thật trên GPU, đo VRAM)
#
# Biến tuỳ chọn:
#   PYTHON=python3.11        chọn trình thông dịch Python
#   USE_CURRENT_ENV=1        không tạo .venv, cài vào env đang active
#   TORCH_CUDA=cu124         ép chọn bản CUDA của torch
#   WEIGHTS_FOLDER=<url>     đổi thư mục model trên Google Drive
#   SKIP_PREFLIGHT=1         bỏ qua bước 8
#   DOWNLOAD_DATA=1          tải dữ liệu: sương mù 2.4 GB + gốc 15.7 GB (cần ~40 GB trống); KEEP_ZIP=1 giữ file zip
#   ORIG_LABELS_ONLY=1       từ dataset gốc chỉ giải nén nhãn (đủ cho thực nghiệm sương mù, tiết kiệm ~16 GB)
# ======================================================================================================================
set -eo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"

GREEN='\033[32m'; YELLOW='\033[33m'; RED='\033[31m'; NC='\033[0m'
step() { echo -e "\n${GREEN}==> $*${NC}"; }
warn() { echo -e "${YELLOW}!! $*${NC}"; }
die()  { echo -e "${RED}XX $*${NC}"; exit 1; }

PYTHON="${PYTHON:-python3}"
WEIGHTS_FOLDER="${WEIGHTS_FOLDER:-https://drive.google.com/drive/folders/1kx-Uk4pi5vJPJFssoh5nIDTigEoADlEe}"
DATA_ID="${DATA_ID:-1Fmbph1NbTFhbXw3D3wCsXagcW6kxAOpq}"   # datatt100k.zip (~15.7 GB) - ảnh GỐC + nhãn
FOG_ID="${FOG_ID:-1X5pdPAgznM4GvHiBDHtk-wAuz_RUY94t}"     # output_fog_4.zip (~2.4 GB) - 1048 ảnh SƯƠNG MÙ, không nhãn
# Ghim commit. yolov5: đã đối chiếu (tĩnh) mọi import ultralytics.* với bản ultralytics trong repo này
YOLOV5_COMMIT="eed9bc192e37f77abc5e995c592c377ce97d5f4f"   # đúng commit đã dùng để train yolov5_best.pt
YOLOV7_COMMIT="a207844b1ce82d204ab36d87d496728d3d2348e7"

# ---------------------------------------------------------------------------------------------------------------------
step "1. Kiểm tra driver NVIDIA"
[[ "$(uname -s)" == "Linux" ]] || warn "Script viết cho Linux; hệ điều hành hiện tại: $(uname -s)"
if ! command -v nvidia-smi >/dev/null 2>&1; then
    die "Không thấy nvidia-smi -> chưa cài driver NVIDIA hoặc máy không có GPU."
fi
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv
DRIVER_CUDA="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)"
[[ -n "$DRIVER_CUDA" ]] || die "Không đọc được 'CUDA Version' từ nvidia-smi"
echo "Driver hỗ trợ CUDA tối đa: $DRIVER_CUDA"

ver_ge() { [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" == "$2" ]]; }
if [[ -z "$TORCH_CUDA" ]]; then
    if   ver_ge "$DRIVER_CUDA" 12.8; then TORCH_CUDA=cu128
    elif ver_ge "$DRIVER_CUDA" 12.6; then TORCH_CUDA=cu126
    elif ver_ge "$DRIVER_CUDA" 12.4; then TORCH_CUDA=cu124
    elif ver_ge "$DRIVER_CUDA" 12.1; then TORCH_CUDA=cu121
    elif ver_ge "$DRIVER_CUDA" 11.8; then TORCH_CUDA=cu118
    else die "Driver quá cũ (CUDA $DRIVER_CUDA). Cần driver hỗ trợ CUDA >= 11.8."
    fi
fi
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
if [[ "$GPU_NAME" =~ RTX\ 50|B100|B200|RTX\ PRO\ 6000 ]] && [[ "$TORCH_CUDA" != "cu128" ]]; then
    warn "GPU $GPU_NAME (Blackwell) cần torch bản cu128 -> hãy cập nhật driver (>= 570) để có CUDA 12.8"
fi
echo "Sẽ dùng PyTorch bản: $TORCH_CUDA"

# ---------------------------------------------------------------------------------------------------------------------
step "2. Môi trường Python"
command -v "$PYTHON" >/dev/null 2>&1 || die "Không thấy $PYTHON"
"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 9), sys.version' \
    || die "Cần Python >= 3.9 (hiện tại: $("$PYTHON" --version 2>&1))"
if [[ "$USE_CURRENT_ENV" == "1" ]]; then
    PY="$PYTHON"
    echo "Dùng env hiện tại: $(command -v "$PY")"
else
    if [[ ! -x .venv/bin/python ]]; then
        "$PYTHON" -m venv .venv || die "Tạo venv lỗi. Trên Ubuntu: sudo apt install python3-venv"
    fi
    PY="$ROOT/.venv/bin/python"
    echo "Dùng venv: $PY"
fi
"$PY" -m pip install --upgrade pip setuptools wheel -q

# ---------------------------------------------------------------------------------------------------------------------
step "3. PyTorch ($TORCH_CUDA)"
TORCH_OK=0
if "$PY" - <<'EOF' 2>/dev/null
import torch, sys
assert torch.cuda.is_available()
cap = torch.cuda.get_device_capability(0)
a = torch.randn(64, 64, device='cuda'); (a @ a).sum().item()   # bắt lỗi "no kernel image"
major, minor = (int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
assert (major, minor) < (2, 10)
print(f"torch {torch.__version__} đã có sẵn và chạy được trên GPU sm_{cap[0]}{cap[1]}")
EOF
then TORCH_OK=1; fi
if [[ "$TORCH_OK" == "0" ]]; then
    "$PY" -m pip install "torch<2.10" torchvision --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
fi
"$PY" -c "import torch; print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| GPU:', torch.cuda.is_available())"

# ---------------------------------------------------------------------------------------------------------------------
step "4. Thư viện (requirements.txt)"
"$PY" -m pip install -r requirements.txt
if ! "$PY" -c "import cv2" 2>/dev/null; then
    warn "opencv lỗi import (thường do thiếu libGL trên server) -> chuyển sang opencv-python-headless"
    "$PY" -m pip uninstall -y opencv-python >/dev/null 2>&1 || true
    "$PY" -m pip install opencv-python-headless
    "$PY" -c "import cv2" || die "Vẫn không import được cv2"
fi
# Đảm bảo pip không vô tình kéo torch bản CPU đè lên
"$PY" -c "import torch; assert torch.cuda.is_available(), 'torch bị thay bằng bản CPU!'" \
    || { warn "Cài lại torch $TORCH_CUDA"; "$PY" -m pip install --force-reinstall "torch<2.10" torchvision \
         --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"; }

# ---------------------------------------------------------------------------------------------------------------------
step "5. Tải sẵn trọng số LPIPS (AlexNet)"
"$PY" -c "import lpips; lpips.LPIPS(net='alex', verbose=False); print('LPIPS OK')"

# ---------------------------------------------------------------------------------------------------------------------
step "6. Code yolov5 / yolov7 -> third_party/"
clone_at() {  # clone_at <url> <dir> <commit>
    if [[ -f "$2/models/yolo.py" ]] && [[ "$(git -C "$2" rev-parse HEAD 2>/dev/null)" == "$3" ]]; then
        echo "Đã có $2 @ ${3:0:8}"; return
    fi
    rm -rf "$2"; mkdir -p "$2"
    git -C "$2" init -q && git -C "$2" remote add origin "$1"
    git -C "$2" fetch -q --depth 1 origin "$3" && git -C "$2" checkout -q FETCH_HEAD \
        || die "Không clone được $1 @ $3"
    echo "Đã clone $2 @ ${3:0:8}"
}
command -v git >/dev/null 2>&1 || die "Cần git"
clone_at https://github.com/ultralytics/yolov5 third_party/yolov5 "$YOLOV5_COMMIT"
clone_at https://github.com/WongKinYiu/yolov7 third_party/yolov7 "$YOLOV7_COMMIT"

step "6b. Tải các model từ Google Drive -> weights/"
mkdir -p weights
"$PY" - "$WEIGHTS_FOLDER" <<'EOF'
import sys, os, gdown
files = gdown.download_folder(sys.argv[1], skip_download=True, quiet=True)
if not files:
    sys.exit("Không đọc được danh sách file trong thư mục Drive (thư mục phải để chế độ 'Anyone with the link')")
for f in files:
    out = os.path.join('weights', os.path.basename(f.path))
    if os.path.exists(out) and os.path.getsize(out) > 1_000_000:
        print(f"Đã có {out}, bỏ qua"); continue
    print(f"Tải {out} ...")
    if gdown.download(id=f.id, output=out, quiet=True) is None:
        sys.exit(f"Tải {out} lỗi (Drive giới hạn lượt tải? thử lại sau hoặc tải tay vào weights/)")
EOF
# Tương thích ngược: bản cũ để yolov8_best.pt ở thư mục gốc
[[ -f yolov8_best.pt && ! -f weights/yolov8_best.pt ]] && mv yolov8_best.pt weights/

echo "Kiểm tra load từng model:"
for w in weights/*.pt; do
    "$PY" model_loader.py "$w" 2>&1 | tail -1 || warn "Load $w lỗi"
done

# ---------------------------------------------------------------------------------------------------------------------
step "7. Dữ liệu: ảnh sương mù (thực nghiệm) + dataset gốc (lấy nhãn)"
mkdir -p data
DATA_DIR="data/datatt100k"
FOG_DIR="data/fog"
gdl() {  # gdl <id> <đích>
    [[ -f "$2" ]] && return
    "$PY" -m gdown "$1" -O "$2.part" || die "Tải $2 lỗi. Tải tay: https://drive.google.com/file/d/$1/view rồi đặt vào $2"
    mv "$2.part" "$2"
}
unz() {  # unz <zip> [pattern]
    if command -v unzip >/dev/null 2>&1; then unzip -q -o "$1" ${2:+"$2"} -d data
    else "$PY" - "$1" "${2:-}" <<'EOF'
import sys, zipfile, fnmatch
z = zipfile.ZipFile(sys.argv[1]); pat = sys.argv[2]
z.extractall('data', [n for n in z.namelist() if not pat or fnmatch.fnmatch(n, pat)])
EOF
    fi
}
if [[ "$DOWNLOAD_DATA" == "1" ]]; then
    FREE_GB=$(df -Pk data | awk 'NR==2 {print int($4/1024/1024)}')
    # Dataset gốc: cần nhãn cho ảnh sương mù. ORIG_LABELS_ONLY=1 -> chỉ giải nén labels (tiết kiệm ~16 GB)
    if [[ ! -d "$DATA_DIR/labels/val" ]]; then
        NEED=$([[ "$ORIG_LABELS_ONLY" == "1" ]] && echo 20 || echo 38)
        (( FREE_GB > NEED )) || die "Cần ~${NEED} GB trống cho dataset gốc, hiện có ${FREE_GB} GB (thử ORIG_LABELS_ONLY=1)"
        gdl "$DATA_ID" data/datatt100k.zip
        if [[ "$ORIG_LABELS_ONLY" == "1" ]]; then unz data/datatt100k.zip 'datatt100k/labels/*'
        else unz data/datatt100k.zip; fi
        [[ -d "$DATA_DIR/labels/val" ]] || die "Giải nén xong nhưng không thấy $DATA_DIR/labels/val"
        [[ "$KEEP_ZIP" == "1" ]] || rm -f data/datatt100k.zip
    fi
    # Ảnh sương mù
    if [[ ! -d "$FOG_DIR/images" ]]; then
        gdl "$FOG_ID" data/output_fog_4.zip
        unz data/output_fog_4.zip
        [[ "$KEEP_ZIP" == "1" ]] || rm -f data/output_fog_4.zip
    fi
fi
if [[ -d data/output_fog_4 && -d "$DATA_DIR/labels/val" ]]; then
    "$PY" prepare_fog.py --fog-dir data/output_fog_4 --labels-root "$DATA_DIR/labels" --out "$FOG_DIR" \
        --yaml data/tt100k_fog.yaml --mode move || die "Ghép ảnh sương mù với nhãn lỗi"
    rmdir data/output_fog_4 2>/dev/null || true
fi

# Tạo lại yaml nếu chưa có hoặc còn trỏ tới cấu trúc dữ liệu cũ (data/tt100k/images)
if [[ -f data/tt100k.yaml ]] && grep -q "datatt100k/images/val" data/tt100k.yaml; then
    echo "Đã có data/tt100k.yaml, giữ nguyên"
else
    [[ -f data/tt100k.yaml ]] && mv data/tt100k.yaml data/tt100k.yaml.bak && warn "yaml cũ -> data/tt100k.yaml.bak"
    cat > data/tt100k.yaml <<EOF
train: $ROOT/$DATA_DIR/images/train
val: $ROOT/$DATA_DIR/images/val

# number of classes (id 0 -> 44)
nc: 45

# class names
names: ['i2','i4','i5','il100','il60','il80',
        'io','ip','p10','p11','p12','p19','p23','p26',
        'p27','p3','p5','p6','pg','ph4','ph4.5','ph5',
        'pl100','pl120','pl20','pl30',
        'pl40','pl5','pl50','pl60','pl70','pl80','pm20',
        'pm30','pm55','pn','pne','po','pr40','w13','w32',
        'w55','w57','w59','wo']
EOF
    echo "Đã tạo data/tt100k.yaml (val = $ROOT/$DATA_DIR/images/val)"
fi

# ---------------------------------------------------------------------------------------------------------------------
if [[ "$SKIP_PREFLIGHT" != "1" ]]; then
    step "8. Preflight từng model: chạy thử thật trên GPU"
    EXTRA=""
    if [[ ! -f data/tt100k_fog.yaml || ! -d "$FOG_DIR/labels" ]]; then
        warn "Chưa có dữ liệu sương mù ($FOG_DIR) -> chạy thử bằng ảnh ngẫu nhiên, chỉ kiểm tra GPU/VRAM"
        EXTRA="--skip-data"
    fi
    for w in weights/*.pt; do
        echo -e "\n---------- $w ----------"
        "$PY" preflight.py --weights "$w" --img-size 2048 --attack-freq low --workers 2 $EXTRA || true
    done
fi

echo -e "\n${GREEN}XONG.${NC} Các bước tiếp theo:"
[[ "$USE_CURRENT_ENV" == "1" ]] || echo "  source .venv/bin/activate"
[[ -d "$FOG_DIR/labels" ]] || echo "  # tải dữ liệu: DOWNLOAD_DATA=1 bash setup_env.sh   (hoặc làm tay - xem README mục 2)"
echo "  python preflight.py --weights weights/yolov8_best.pt --workers 2 --num-configs 8   # kiểm tra lại khi đã có dữ liệu"
echo "  python auto_attack.py                                # hoặc: python auto_attack_multi.py"
