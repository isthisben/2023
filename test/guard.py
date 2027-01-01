"""Run one local macOS job, under memory, pressure and wall time limits.

Use the actual Darwin physical footprint of the process tree. Apple Metal
allocations may be much larger than the Unix RSS reported by ps.
"""
from pathlib import Path
import ctypes
import fcntl
import json
import os
import re
import signal
import subprocess as sp
import sys
import time

cd=Path(__file__).resolve().parents[1]
cache=cd/".cache"
def available():
    result=sp.check_output(["/usr/bin/memory_pressure","-Q"],timeout=6,text=True)
    return int(re.search(r"free percentage:\s*(\d+)%",result)[1])

def heavy():
    data=sp.check_output(["/usr/bin/top","-l","1","-o","mem","-n","6","-stats","pid,mem"],text=True,timeout=10)
    return [s.split()[-1] for s in data.splitlines() if re.fullmatch(r"\s*\d+\s+[\d.]+[BKMGT][+-]?\s*",s)]

def power_ok():
    line=sp.check_output(["/usr/bin/pmset","-g","batt"],timeout=5,text=True)
    if "AC Power" in line:return True
    charge=re.search(r"(\d+)%",line)
    # Permit explicitly requested short development checks only, while full.
    return bool(os.environ.get("PICO_SHORT")=="1" and int(sys.argv[2])<=1800 and
                charge and int(charge[1])>=75)

def swap_mib():
    line=sp.check_output(["/usr/sbin/sysctl","vm.swapusage"],timeout=4,text=True)
    m=re.search(r"used\s*=\s*([0-9.]+)([MG])",line)
    return float(m[1])*(1024 if m[2]=="G" else 1)

def main():
    maximum=int(sys.argv[1])
    seconds=int(sys.argv[2])
    guest=(Path(sys.argv[3]).name.startswith("python") and
           sys.argv[4:] in ([flag for flag in (unbuffered,"test/android/phone.py",mode) if flag]
                           for unbuffered in ("","-u") for mode in ("local","hosted")))
    if not 512<=maximum<=(12288 if guest else 8192) or not 1<=seconds<=13*3600:raise ValueError("Invalid resource limits")
    with (cache/"machine.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lib=ctypes.CDLL(str(cache/"test/budget.dylib"))
        lib.current_usage.argtypes=[ctypes.c_int]
        lib.current_usage.restype=ctypes.c_uint64
        before=available()
        highest=heavy()
        print("Memory preflight",dict(pressure=lib.pressure(),available=before,largest=highest,limitMiB=maximum),flush=True)
        initial_swap=swap_mib()
        if not highest or before<(75 if guest else 45) or lib.pressure()!=1 or not power_ok() or (cache/"PAUSE").exists():
            raise SystemExit("Paused at preflight. Existing results preserved.")
        signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
        started=time.monotonic()
        last=started;peak=0;exit_reason=None;unobserved=0
        # The child owns all of its browser handles. Give it a chance to
        # finish a single request and close them in finally before exiting.
        child=sp.Popen(sys.argv[3:],env=dict(os.environ,PICO_GUARD="1"),cwd=cd,start_new_session=True)
        try:
            while child.poll() is None:
                now=time.monotonic()
                footprint=lib.current_usage(child.pid)
                unobserved=unobserved+1 if footprint==0 else 0
                peak=max(peak,footprint)
                if lib.pressure()!=1:exit_reason="memory pressure"
                elif footprint>maximum*1048576:exit_reason="process memory limit"
                elif unobserved>=5:exit_reason="footprint unavailable"
                elif (cache/"PAUSE").exists():exit_reason="pause requested"
                elif now-started>seconds:exit_reason="time limit"
                elif now-last>=(2 if guest else 20):
                    if available()<(55 if guest else 32):exit_reason="memory reserve"
                    elif swap_mib()-initial_swap>(384 if guest else 768):exit_reason="swap growth"
                    elif not power_ok():exit_reason="battery reserve"
                    last=now
                if exit_reason:break
                try:child.wait(timeout=.5)
                except sp.TimeoutExpired:pass
        finally:
            if child.poll() is None:
                if guest or Path(sys.argv[3]).name=="node":child.terminate()
                else:os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=10)
                except sp.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=8)
            row=dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                     name=next((Path(a).name for a in sys.argv[3:] if a.endswith((".py",".mjs",".sh"))),Path(sys.argv[3]).name),
                     peakBytes=peak,status=child.returncode,reason=exit_reason,
                     seconds=round(time.monotonic()-started,2),limitMiB=maximum)
            with (cache/"budget.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
            print("Memory receipt",row,flush=True)
        if exit_reason:raise SystemExit("Stopped for "+exit_reason)
        return child.returncode
if __name__=="__main__":sys.exit(main())
