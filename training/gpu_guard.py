"""Keep training from overheating the laptop: pause it when the GPU gets hot, resume it when it has cooled.

    .venv\\Scripts\\python training/gpu_guard.py            # pause at 82 C, resume at 72 C
    .venv\\Scripts\\python training/gpu_guard.py 80 70

Every 20 s it reads the GPU temperature with nvidia-smi. At or above the first number
it suspends every process running training/train.py (Windows only, through ntdll);
at or below the second it resumes them. Events go to runs/gpu_guard.log.
"""
import ctypes
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "runs", "gpu_guard.log")


def temperature():
    out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def training_pids():
    cmd = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
           "Where-Object { $_.CommandLine -like '*train.py*' } | ForEach-Object { $_.ProcessId }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout
    return [int(p) for p in out.split()]


def set_paused(pid, paused):
    h = ctypes.windll.kernel32.OpenProcess(0x0800, False, pid)  # PROCESS_SUSPEND_RESUME
    if not h:
        return False
    try:
        fn = ctypes.windll.ntdll.NtSuspendProcess if paused else ctypes.windll.ntdll.NtResumeProcess
        return fn(h) == 0
    finally:
        ctypes.windll.kernel32.CloseHandle(h)


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def decide(temp, paused, hot, cool):
    """True to pause, False to resume, None to leave things as they are."""
    if not paused and temp >= hot:
        return True
    if paused and temp <= cool:
        return False
    return None


def main(hot=82, cool=72, every=20):
    assert decide(85, False, hot, cool) is True and decide(70, True, hot, cool) is False
    assert decide(76, True, hot, cool) is None and decide(76, False, hot, cool) is None
    log("guard on: pause at %d C, resume at %d C" % (hot, cool))
    paused = []
    while True:
        t = temperature()
        action = decide(t, bool(paused), hot, cool)
        if action is True:
            paused = [p for p in training_pids() if set_paused(p, True)]
            if paused:
                log("%d C: paused %s" % (t, paused))
        elif action is False:
            for p in paused:
                set_paused(p, False)
            log("%d C: resumed %s" % (t, paused))
            paused = []
        time.sleep(every)


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:3]))
