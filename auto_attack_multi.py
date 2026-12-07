"""
Chạy song song nhiều thực nghiệm trên cùng 1 GPU.

Toàn bộ logic nằm trong auto_attack.py (cấu hình BASE_CONFIG / PARAM_PAIRS sửa ở đó).
File này chỉ đổi số worker mặc định thành 2. Preflight sẽ đo VRAM thật và TỰ GIẢM số worker
nếu GPU không đủ chỗ, nên không bị OOM giữa chừng.

    python auto_attack_multi.py              # 2 worker
    python auto_attack_multi.py --workers 3
"""
from auto_attack import main

if __name__ == '__main__':
    main(default_workers=2)
