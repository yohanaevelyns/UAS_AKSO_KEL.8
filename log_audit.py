"""
Log-Audit: kerangka eksperimen UAS Arsitektur Komputer dan Sistem Operasi.

Cara pakai:
  python log_audit.py serve                                        # terminal 1 (W1)
  python log_audit.py run --workload W1 --variant V2 --workers 8   # terminal 2
  python log_audit.py matrix                                       # semua kombinasi -> results.csv

Varian:
  V1   sekuensial (baseline speedup)
  V2   ThreadPoolExecutor
  V3   ProcessPoolExecutor
  V4   asyncio (W1: aiohttp; W2: coroutine biasa)
  V4X  asyncio + run_in_executor ke ProcessPoolExecutor (khusus W2)
"""

import argparse
import asyncio
import concurrent.futures as cf
import csv
import multiprocessing as mp
import os
import random
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen

import psutil


# =============================================================== 1. KONFIGURASI
HOST, PORT = "127.0.0.1", 8000
BASE = f"http://{HOST}:{PORT}"

N_FILES = 200                # W1: 200-1000
N_IMAGES = 200               # W2: 200-1000
DELAY_MS = (20, 300)         # rentang tunda respons server
FILE_KB = (10, 200)          # ukuran file yang dikirim server
IMG_SIZE = (64, 192)         # sisi gambar sintetis (piksel)
THRESHOLD = 128

# Windows hanya mendukung "spawn"; Linux/macOS memakai "fork".
START_METHOD = "fork" if sys.platform != "win32" else "spawn"
CTX = mp.get_context(START_METHOD)

WORKERS = [1, 2, 4, 8, 16]   # disarankan sampai 64
REPS = 3                     # pengulangan per konfigurasi
VARIANTS = {
    "W1": ["V1", "V2", "V3", "V4"],
    "W2": ["V1", "V2", "V3", "V4", "V4X"],
}


# =============================================================== 2. SERVER LOKAL (W1)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        time.sleep(random.uniform(*DELAY_MS) / 1000)          # tunda acak
        body = os.urandom(random.randint(*FILE_KB) * 1024)
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):                              # sunyikan log
        pass


def serve():
    print(f"Server berjalan di {BASE} (Ctrl+C untuk berhenti)")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


# =============================================================== 3. W1: UNDUH (I/O-bound)
def download_sync(i):
    with urlopen(f"{BASE}/file/{i}") as r:
        return len(r.read())


async def download_async(session, sem, i):
    async with sem:
        async with session.get(f"{BASE}/file/{i}") as r:
            return len(await r.read())


async def w1_async(n, workers):
    import aiohttp                       # impor lokal: varian lain tidak butuh aiohttp
    sem = asyncio.Semaphore(workers)
    connector = aiohttp.TCPConnector(limit=workers)
    async with aiohttp.ClientSession(connector=connector) as session:
        return await asyncio.gather(*(download_async(session, sem, i) for i in range(n)))


# =============================================================== 4. W2: OLAH GAMBAR (CPU-bound)
def process_image(seed):
    """Buat gambar sintetis, ubah ke grayscale, lalu threshold.
    Loop Python murni (tanpa Pillow/NumPy). Mengembalikan jumlah piksel putih
    agar biaya IPC tidak ikut mengaburkan pengukuran."""
    rnd = random.Random(seed)
    s = rnd.randint(*IMG_SIZE)
    img = [[(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256))
            for _ in range(s)] for _ in range(s)]
    white = 0
    for row in img:
        for r, g, b in row:
            gray = (r * 299 + g * 587 + b * 114) // 1000
            if gray >= THRESHOLD:
                white += 1
    return white


async def w2_coroutine(n):
    # Tanpa await di dalam: event loop ikut terblokir oleh perhitungan.
    return [process_image(i) for i in range(n)]


async def w2_executor(n, workers):
    loop = asyncio.get_running_loop()
    sem = asyncio.Semaphore(workers)
    with cf.ProcessPoolExecutor(workers, mp_context=CTX) as pool:
        async def job(i):
            async with sem:
                return await loop.run_in_executor(pool, process_image, i)
        return await asyncio.gather(*(job(i) for i in range(n)))


# =============================================================== 5. EKSEKUSI SATU JOB
def run_job(wl, v, w):
    """Pool dibuat di dalam fungsi ini, sehingga ikut terhitung dalam waktu total."""
    if wl == "W1":
        task, n = download_sync, N_FILES
        if v == "V1":
            return [task(i) for i in range(n)]
        if v == "V2":
            with cf.ThreadPoolExecutor(w) as ex:
                return list(ex.map(task, range(n)))
        if v == "V3":
            with cf.ProcessPoolExecutor(w, mp_context=CTX) as ex:
                return list(ex.map(task, range(n)))
        if v == "V4":
            return asyncio.run(w1_async(n, w))
    else:
        task, n = process_image, N_IMAGES
        if v == "V1":
            return [task(i) for i in range(n)]
        if v == "V2":
            with cf.ThreadPoolExecutor(w) as ex:
                return list(ex.map(task, range(n)))
        if v == "V3":
            with cf.ProcessPoolExecutor(w, mp_context=CTX) as ex:
                return list(ex.map(task, range(n)))
        if v == "V4":
            return asyncio.run(w2_coroutine(n))
        if v == "V4X":
            return asyncio.run(w2_executor(n, w))
    raise ValueError(f"Kombinasi {wl}-{v} tidak didukung")


# =============================================================== 6. PEMANTAU (proses terpisah)
def monitor(target_pid, stop, q):
    """Sampel CPU per core tiap 0,2 detik (rata-rata berbobot lama selang)
    dan RSS puncak proses utama + semua child."""
    me = os.getpid()
    parent = psutil.Process(target_pid)
    psutil.cpu_percent(percpu=True)                              # reset penghitung
    weighted, total_dt, peak = None, 0.0, 0
    last = time.perf_counter()
    while not stop.is_set():
        cpu = psutil.cpu_percent(interval=0.2, percpu=True)
        now = time.perf_counter()
        dt, last = now - last, now
        if weighted is None:
            weighted = [0.0] * len(cpu)
        for k, c in enumerate(cpu):
            weighted[k] += c * dt
        total_dt += dt
        try:
            procs = [parent] + parent.children(recursive=True)
            rss = sum(p.memory_info().rss for p in procs if p.pid != me)
        except psutil.Error:
            rss = 0
        peak = max(peak, rss)

    per_core = [round(x / total_dt, 1) for x in weighted] if total_dt else []
    q.put({
        "cpu_per_core": per_core,
        "cpu_avg": round(sum(per_core) / len(per_core), 1) if per_core else 0.0,
        "peak_mb": round(peak / 2**20, 1),
    })


# =============================================================== 7. PENGUKURAN
def measure(wl, v, w):
    stop, q = CTX.Event(), CTX.Queue()
    mon = CTX.Process(target=monitor, args=(os.getpid(), stop, q))
    mon.start()
    time.sleep(0.5)                                              # pemantau siap
    t0 = time.perf_counter()
    run_job(wl, v, w)
    elapsed = time.perf_counter() - t0
    stop.set()
    stats = q.get()
    mon.join()
    return {"time_s": round(elapsed, 3), **stats}


def matrix(out_path="results.csv"):
    rows = []
    for wl, variants in VARIANTS.items():
        for v in variants:
            for w in ([1] if v == "V1" else WORKERS):
                for rep in range(1, REPS + 1):
                    res = measure(wl, v, w)
                    rows.append({"workload": wl, "variant": v, "workers": w,
                                 "rep": rep, "method": START_METHOD, **res})
                    print(f"{wl} {v} w={w} rep={rep}: {res['time_s']} s, "
                          f"CPU {res['cpu_avg']}%, RAM {res['peak_mb']} MB")

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(r, cpu_per_core=" ".join(map(str, r["cpu_per_core"]))))
    print(f"Selesai. Hasil disimpan di {out_path}")


# =============================================================== 8. CLI
def main():
    p = argparse.ArgumentParser(description="Log-Audit: eksperimen konkurensi")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve", help="jalankan server lokal untuk W1")
    sub.add_parser("matrix", help="jalankan semua kombinasi ke results.csv")
    r = sub.add_parser("run", help="jalankan satu kombinasi")
    r.add_argument("--workload", choices=["W1", "W2"], required=True)
    r.add_argument("--variant", required=True)
    r.add_argument("--workers", type=int, default=1)
    args = p.parse_args()

    if args.cmd == "serve":
        serve()
    elif args.cmd == "run":
        print(measure(args.workload, args.variant, args.workers))
    else:
        matrix()


if __name__ == "__main__":
    main()
