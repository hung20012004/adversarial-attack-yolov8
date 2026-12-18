"""
Chạy 1 lệnh bất kỳ và GỬI EMAIL khi lệnh đó kết thúc: chạy xong, lỗi, bị kill (OOM killer, kill -9...), bị Ctrl+C.
Tuỳ chọn: báo thêm khi chương trình bị TREO (lâu không in ra gì).

    python notify_run.py -- python auto_attack.py --workers 2
    python notify_run.py --stall-min 60 -- python auto_attack.py      # báo nếu 60 phút không có output
    python notify_run.py --test                                        # gửi thử 1 email để kiểm tra cấu hình

Nên chạy trong tmux/screen hoặc nohup để mất kết nối SSH không giết luôn chương trình:
    nohup python notify_run.py -- python auto_attack.py > /dev/null 2>&1 &

Cấu hình SMTP: biến môi trường hoặc file notify.env (cùng thư mục, KHÔNG commit), dạng KEY=VALUE:
    NOTIFY_SMTP_HOST=smtp.gmail.com
    NOTIFY_SMTP_PORT=465               # 465 = SSL, 587 = STARTTLS
    NOTIFY_SMTP_USER=ban@gmail.com
    NOTIFY_SMTP_PASS=xxxxxxxxxxxxxxxx  # Gmail: dùng "App password" (cần bật xác minh 2 bước), không phải mật khẩu thường
    NOTIFY_TO=ban@gmail.com            # nhiều người nhận: cách nhau bởi dấu phẩy
    NOTIFY_FROM=ban@gmail.com          # tuỳ chọn, mặc định = NOTIFY_SMTP_USER

Toàn bộ output vẫn hiện ra màn hình như bình thường và được lưu thêm vào logs/<thời gian>.log.
Email gồm: trạng thái, mã thoát, thời gian chạy, máy, lệnh, N dòng log cuối; đính kèm file log
và experiments/*/overall_summary.csv nếu lần chạy này có tạo/cập nhật.

Giới hạn: nếu chính notify_run.py bị kill -9 hoặc máy mất điện/reboot thì không gửi được email.
"""
import argparse
import os
import signal
import smtplib
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_FILE = HERE / 'notify.env'


# ======================================================================================================================
# Cấu hình & gửi mail
# ======================================================================================================================
def load_config():
    cfg = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                cfg[k.strip()] = v.split(' #')[0].strip().strip('"').strip("'")
    for k in ('NOTIFY_SMTP_HOST', 'NOTIFY_SMTP_PORT', 'NOTIFY_SMTP_USER', 'NOTIFY_SMTP_PASS', 'NOTIFY_TO', 'NOTIFY_FROM'):
        if os.environ.get(k):
            cfg[k] = os.environ[k]  # biến môi trường được ưu tiên hơn file
    cfg.setdefault('NOTIFY_SMTP_HOST', 'smtp.gmail.com')
    cfg.setdefault('NOTIFY_SMTP_PORT', '465')
    cfg.setdefault('NOTIFY_FROM', cfg.get('NOTIFY_SMTP_USER', ''))
    missing = [k for k in ('NOTIFY_SMTP_USER', 'NOTIFY_SMTP_PASS', 'NOTIFY_TO') if not cfg.get(k)]
    return cfg, missing


def send_mail(cfg, subject, body, attachments=(), retries=3):
    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = cfg['NOTIFY_FROM']
    msg['To'] = cfg['NOTIFY_TO']
    msg.set_content(body)
    for p in attachments:
        p = Path(p)
        try:
            data = p.read_bytes()
        except OSError:
            continue
        if len(data) > 15 * 1024 * 1024:  # Gmail giới hạn 25 MB/thư -> chỉ gửi phần cuối
            data = b'...(cat bot phan dau)...\n' + data[-15 * 1024 * 1024:]
        msg.add_attachment(data, maintype='text', subtype='plain', filename=p.name)

    port = int(cfg['NOTIFY_SMTP_PORT'])
    to = [a.strip() for a in cfg['NOTIFY_TO'].split(',') if a.strip()]
    for attempt in range(1, retries + 1):
        try:
            if port == 465:
                server = smtplib.SMTP_SSL(cfg['NOTIFY_SMTP_HOST'], port, timeout=30)
            else:
                server = smtplib.SMTP(cfg['NOTIFY_SMTP_HOST'], port, timeout=30)
                server.starttls()
            with server:
                server.login(cfg['NOTIFY_SMTP_USER'], cfg['NOTIFY_SMTP_PASS'])
                server.send_message(msg, to_addrs=to)
            return True
        except Exception as e:  # mạng chập chờn -> thử lại
            print(f'[notify] Gửi email lỗi (lần {attempt}/{retries}): {e!r}', file=sys.stderr)
            if attempt < retries:
                time.sleep(10 * attempt)
    return False


# ======================================================================================================================
# Chạy lệnh
# ======================================================================================================================
class Runner:
    def __init__(self, cmd, log_path, tail_lines, stall_min, cfg):
        self.cmd = cmd
        self.log_path = log_path
        self.tail = deque(maxlen=tail_lines)
        self.stall_sec = stall_min * 60 if stall_min else 0
        self.cfg = cfg
        self.last_output = time.time()
        self.stall_notified = False
        self.got_signal = None
        self.echo = True
        self.proc = None
        self.t0 = time.time()

    def _on_signal(self, signum, _frame):
        # Ghi nhận lý do, chuyển tín hiệu cho tiến trình con rồi CHỜ nó thoát để vẫn gửi được email
        self.got_signal = signal.Signals(signum).name
        if signum == getattr(signal, 'SIGHUP', None):
            self.echo = False  # terminal đã đóng, không in ra màn hình nữa
        if self.proc and self.proc.poll() is None and signum != signal.SIGINT:  # Ctrl+C: con đã tự nhận
            try:
                self.proc.send_signal(signum)
            except OSError:
                pass

    def _pump(self):
        """Đọc output của tiến trình con -> màn hình + file log + bộ đệm N dòng cuối."""
        partial = ''
        with open(self.log_path, 'ab') as log:
            while True:
                chunk = os.read(self.proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                self.last_output = time.time()
                log.write(chunk)
                log.flush()
                if self.echo:
                    try:
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.flush()
                    except (OSError, ValueError):
                        self.echo = False
                # tqdm dùng '\r' để vẽ lại thanh tiến trình -> chỉ giữ trạng thái cuối của mỗi dòng
                text = partial + chunk.decode('utf-8', errors='replace')
                lines = text.split('\n')
                partial = lines.pop()
                for ln in lines:
                    self.tail.append(ln.rstrip('\r').rsplit('\r', 1)[-1])
                if len(partial) > 10000:
                    partial = partial[-10000:]
        if partial.rstrip('\r'):
            self.tail.append(partial.rstrip('\r').rsplit('\r', 1)[-1])

    def _watch_stall(self):
        while self.proc.poll() is None:
            time.sleep(30)
            idle = time.time() - self.last_output
            if self.stall_sec and not self.stall_notified and idle > self.stall_sec:
                self.stall_notified = True
                send_mail(self.cfg, f'[{socket.gethostname()}] ⚠ CÓ THỂ BỊ TREO: {short_cmd(self.cmd)}',
                          header(self.cmd, self.t0) +
                          f'\nĐã {fmt_dur(idle)} không có output mới (tiến trình vẫn còn sống, PID {self.proc.pid}).\n'
                          f'Sẽ gửi thêm 1 email khi chương trình kết thúc.\n\n--- {len(self.tail)} dòng log cuối ---\n'
                          + '\n'.join(self.tail))
            elif self.stall_notified and idle < 60:
                self.stall_notified = False  # có output trở lại -> lần treo sau vẫn được báo

    def run(self):
        for s in ('SIGTERM', 'SIGHUP', 'SIGINT'):
            if hasattr(signal, s):
                signal.signal(getattr(signal, s), self._on_signal)
        env = dict(os.environ, PYTHONUNBUFFERED='1')  # để log Python ra ngay, không bị đệm
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        pump = threading.Thread(target=self._pump, daemon=True)
        pump.start()
        threading.Thread(target=self._watch_stall, daemon=True).start()
        while True:
            try:
                code = self.proc.wait()
                break
            except KeyboardInterrupt:
                continue
        pump.join(timeout=10)
        return code


def short_cmd(cmd, n=80):
    s = ' '.join(' '.join(cmd).split())  # gộp xuống dòng/khoảng trắng -> tiêu đề email chỉ được 1 dòng
    return s if len(s) <= n else s[:n - 3] + '...'


def fmt_dur(sec):
    h, rem = divmod(int(sec), 3600)
    return f'{h}h{rem // 60:02d}m{rem % 60:02d}s'


def header(cmd, t0):
    return (f'Máy      : {socket.gethostname()}\n'
            f'Thư mục  : {os.getcwd()}\n'
            f'Lệnh     : {" ".join(cmd)}\n'
            f'Bắt đầu  : {datetime.fromtimestamp(t0):%Y-%m-%d %H:%M:%S}\n'
            f'Đã chạy  : {fmt_dur(time.time() - t0)}\n')


def describe_exit(code, got_signal, tail_text):
    """-> (nhãn ngắn cho tiêu đề, giải thích)"""
    low = tail_text.lower()
    if code == 0:
        return '✅ CHẠY XONG', 'Chương trình kết thúc bình thường (exit 0).'
    if code < 0:  # POSIX: bị tín hiệu giết
        name = signal.Signals(-code).name if -code in signal.Signals._value2member_map_ else f'signal {-code}'
        why = f'Tiến trình bị giết bởi {name}.'
        if -code == 9:
            why += (' Thường do OOM killer (hết RAM) hoặc ai đó chạy kill -9. '
                    'Kiểm tra: dmesg -T | grep -i -E "killed process|out of memory"')
        return f'❌ BỊ KILL ({name})', why
    if got_signal:
        return f'🛑 BỊ DỪNG ({got_signal})', f'notify_run nhận {got_signal}; chương trình thoát với mã {code}.'
    if 'out of memory' in low:
        return '❌ LỖI OOM', f'Thoát với mã {code}; log có "out of memory" (GPU/CPU hết bộ nhớ).'
    if 'traceback (most recent call last)' in low:
        return '❌ LỖI (exception)', f'Thoát với mã {code}; có Traceback trong log.'
    return f'❌ LỖI (exit {code})', f'Chương trình thoát với mã {code}.'


def find_new_summaries(t0, cwd):
    exp = Path(cwd) / 'experiments'
    if not exp.is_dir():
        return []
    return sorted(p for p in exp.glob('*/overall_summary.csv') if p.stat().st_mtime >= t0)


def main():
    ap = argparse.ArgumentParser(description='Chạy lệnh và gửi email khi lệnh kết thúc / bị dừng',
                                 usage='python notify_run.py [tuỳ chọn] -- <lệnh> [tham số...]')
    ap.add_argument('--test', action='store_true', help='Chỉ gửi 1 email thử rồi thoát')
    ap.add_argument('--stall-min', type=float, default=0,
                    help='Gửi cảnh báo nếu quá N phút không có output (0 = tắt)')
    ap.add_argument('--tail', type=int, default=60, help='Số dòng log cuối đưa vào email (mặc định 60)')
    ap.add_argument('--log-dir', default='logs', help='Thư mục lưu log (mặc định logs/)')
    ap.add_argument('--name', default='', help='Tên lần chạy, hiện ở tiêu đề email')
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):  # terminal không phải UTF-8 (LANG=C, nohup...) -> không được crash vì in
        try:
            stream.reconfigure(errors='replace')
        except (AttributeError, ValueError):
            pass
    cmd = args.cmd[1:] if args.cmd[:1] == ['--'] else args.cmd

    cfg, missing = load_config()
    if missing:
        sys.exit(f'[notify] Thiếu cấu hình: {", ".join(missing)}. Tạo file {ENV_FILE} '
                 f'(xem notify.env.example) hoặc đặt biến môi trường.')

    if args.test:
        ok = send_mail(cfg, f'[{socket.gethostname()}] notify_run: email thử',
                       f'Cấu hình email hoạt động.\nMáy: {socket.gethostname()}\nLúc: {datetime.now():%Y-%m-%d %H:%M:%S}')
        print('[notify] Đã gửi email thử tới', cfg['NOTIFY_TO'] if ok else '-> THẤT BẠI')
        sys.exit(0 if ok else 1)
    if not cmd:
        ap.error('cần lệnh để chạy, vd: python notify_run.py -- python auto_attack.py')

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}.log'
    print(f'[notify] Log: {log_path} | email tới: {cfg["NOTIFY_TO"]}', flush=True)

    runner = Runner(cmd, log_path, args.tail, args.stall_min, cfg)
    try:
        code = runner.run()
    except Exception as e:  # vd: lệnh không tồn tại
        code = 127
        runner.tail.append(f'[notify] Không chạy được lệnh: {e!r}')

    tail_text = '\n'.join(runner.tail)
    label, why = describe_exit(code, runner.got_signal, tail_text)
    summaries = find_new_summaries(runner.t0, os.getcwd())
    body = (f'{why}\n\n' + header(cmd, runner.t0) +
            f'Kết thúc : {datetime.now():%Y-%m-%d %H:%M:%S}\nMã thoát : {code}\nLog      : {log_path.resolve()}\n')
    if summaries:
        body += 'Kết quả  : ' + ', '.join(str(p.resolve()) for p in summaries) + '\n'
        if code != 0 and 'auto_attack' in ' '.join(cmd):
            body += f'Chạy tiếp: python auto_attack.py --resume {summaries[-1].parent}\n'
    body += f'\n--- {len(runner.tail)} dòng log cuối ---\n{tail_text}\n'

    name = f'{args.name} ' if args.name else ''
    subject = f'[{socket.gethostname()}] {label}: {name}{short_cmd(cmd, 60)} ({fmt_dur(time.time() - runner.t0)})'
    ok = send_mail(cfg, subject, body, attachments=[log_path, *summaries])
    print(f'\n[notify] {label} -> ' + ('đã gửi email' if ok else 'GỬI EMAIL THẤT BẠI'), file=sys.stderr)
    sys.exit(code if code >= 0 else 128 - code)


if __name__ == '__main__':
    main()
