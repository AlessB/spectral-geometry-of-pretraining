import glob, os, sys, time, numpy as np, torch
from pg_common import modes, overlap, rdm_consistency
dev = "cuda" if torch.cuda.is_available() else "cpu"
try: quota = open("/sys/fs/cgroup/cpu.max").read().strip()
except OSError: quota = "n/a"
print(f"device {dev} | cpus: os {os.cpu_count()} | allowed {len(os.sched_getaffinity(0))} | cgroup cpu.max {quota} | torch threads {torch.get_num_threads()} | OMP {os.environ.get('OMP_NUM_THREADS')}")
f = glob.glob("/workspace/pg/atlas/pythia-160m_seed0_step1000*.npz")
H = np.load(f[0])["tok"][6].astype(np.float32) if f else np.random.rand(2048, 768).astype(np.float32)
print("data:", f[0] if f else "random stand-in")
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
def t(name, fn, n=3):
    fn(); sync(); t0 = time.time()
    for _ in range(n): fn()
    sync(); print(f"  {name:30s} {(time.time() - t0) / n:7.3f} s", flush=True)
U = modes(H, device=dev, k=600)[1].astype(np.float64); A, B = U[:, 300:599], U[:, 1:599]
t("modes (eigh, 2048 points)", lambda: modes(H, device=dev, k=600))
t("overlap, 299-dim band", lambda: overlap(A, A))
t("residual + QR, 299 vs 598", lambda: np.linalg.qr(A - B @ (B.T @ A)))
t("RDM consistency, 1 pair", lambda: rdm_consistency(H, H), 1)
X = np.random.rand(2048, 2048); t("numpy matmul 2048 float64", lambda: X @ X)
