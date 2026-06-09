"""
Double-fork daemon that keeps the resumable user-sweep master alive until done.
Fully detaches (new session, PPID=1, no TTY) so it survives SSH logout, terminal
close, and the launching harness. Auto-restarts the master if it ever dies.
Launch with:  python3 run_daemon.py   (returns immediately; daemon runs in background)
"""
import os, sys, time, subprocess

HERE = "/home/goutham/ocean/main"
LOG = os.path.join(HERE, "daemon.log")
MLOG = os.path.join(HERE, "master_users.log")

# ---- classic double-fork daemonization ----
if os.fork() > 0: os._exit(0)        # parent returns to caller immediately
os.setsid()                           # new session, no controlling terminal
if os.fork() > 0: os._exit(0)         # ensure not a session leader -> can't reacquire a TTY
os.chdir(HERE)
devnull = os.open(os.devnull, os.O_RDWR); os.dup2(devnull, 0)
logfd = os.open(LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND); os.dup2(logfd, 1); os.dup2(logfd, 2)

def log(m): print(f"[daemon {time.strftime('%H:%M:%S')}] {m}", flush=True)

log(f"started pid={os.getpid()} sid={os.getsid(0)} ppid={os.getppid()}")
def done():
    try: return "USERS_SWEEP_DONE" in open(MLOG).read()
    except Exception: return False

while not done():
    # clear stray workers from a dead master so we never double-train the same adapter dir
    subprocess.call("pkill -f 'python3 -u dpo_train.py'", shell=True)
    subprocess.call("pkill -f 'python3 -u eval_adapter.py'", shell=True)
    time.sleep(4)
    log("launching master_users.py")
    with open(MLOG, "a") as f:
        rc = subprocess.call(["python3", "-u", "master_users.py"], stdout=f, stderr=subprocess.STDOUT)
    log(f"master exited rc={rc}")
    if done(): break
    time.sleep(5)
log("USERS_SWEEP_DONE -> daemon exiting")
