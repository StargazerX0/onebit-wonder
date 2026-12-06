"""Append the full-collection data-prep measurements (full MS MARCO) to results/maxsim_full_baselines.csv.
Reads the per-run JSON files written by full_search.py and results/quality.json; rows with the same
(corpus, method, params) are replaced.  Usage: python full_csv.py
"""
import csv, json, os

ROOT = os.path.join(os.environ.get("BITCORE_DATA", "data"), "maxsim")
ENC = os.path.join(ROOT, "enc", "msmarco_full")
CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "maxsim_full_baselines.csv")
FIELDS = ["corpus", "method", "params", "n_queries", "MRR@10", "R@50", "R@100", "R@1000", "qps", "wall_s",
          "hardware", "gpus", "cpu_threads", "batch_size", "load_avg", "status", "notes"]
HW = "H100 80GB HBM3 SXM; host 2x Xeon Platinum 8481C (208 threads); torch 2.5.1+cu124, triton 3.1.0"


def q(name):
    return json.load(open(f"{ENC}/results/quality.json"))[name]


def runinfo(tag, k=None, n=None):
    if k is None:
        return [json.load(open(f"{ENC}/results/parts/{tag}_{i}of{n}.json")) for i in range(n)]
    return json.load(open(f"{ENC}/results/parts/{tag}_{k}of{n}.json"))


def f4(x):
    return f"{x:.4f}"


LOGS = os.path.join(ROOT, "logs")
CPU_HW = "2x Intel Xeon Platinum 8481C (Sapphire Rapids, 2x52 cores, 208 threads, AVX-512 VPOPCNTDQ), g++ 10.2 -O3 -march=native, OpenMP"


def cpu_rows():
    out = []
    for fn, note in [("cpu_maxsim_t1_q64.log", "1 thread"),
                     ("cpu_maxsim_t32_q200.log", "32 threads, OMP_PROC_BIND=spread, places=threads"),
                     ("cpu_maxsim_t104cores_q200.log", "104 threads = all physical cores, places=cores"),
                     ("cpu_maxsim_t208_q200_run2.log", "208 threads = all hyperthreads (slower than 104: AVX-512 units shared)"),
                     ("cpu_maxsim_t104_q64_batch1.log", "104 threads, ONE query at a time (latency mode)")]:
        p = f"{LOGS}/{fn}"
        if not os.path.exists(p):
            continue
        j = json.loads([l for l in open(p) if l.startswith("{")][-1])
        out.append({"corpus": "msmarco_full", "method": "cpu_binary_hamming_maxsim_avx512",
                    "params": f"cpu_maxsim.cpp;exhaustive over doc_bits.bin;k=1000;{note}",
                    "n_queries": j["nq"], "MRR@10": "", "R@50": "", "R@100": "", "R@1000": "",
                    "qps": f"{j['qps']:.3f}", "wall_s": f"{j['search_s']:.1f}", "hardware": CPU_HW, "gpus": 0,
                    "cpu_threads": j["threads"], "batch_size": j["qbatch"], "load_avg": f"{j['loadavg_end']:.0f} (at end, incl. own threads)",
                    "status": "measured",
                    "notes": f"top-1000 identical to ref_binary_top1000.bin for all {j['nq']} queries (mismatches={j['mismatches_vs_ref']}); quality = binary exhaustive row; data load {j['load_s']} s not timed"})
    return out


def conc(p):
    """host concurrency during a PLAID search run, from the file time (sweep 1 = 6 GPU processes at once)."""
    import datetime
    t = datetime.datetime.utcfromtimestamp(os.path.getmtime(p))
    if "_cpu" in p:
        return "; CPU-only run, nothing else of ours running"
    if t < datetime.datetime(2026, 12, 6, 22, 45):
        return "; sweep 1: 6 search processes ran concurrently (1 per GPU, shared host CPU)"
    return "; sweep 2: 2 search processes concurrently (GPU0 isolated-tag runs + GPU1)"


def plaid_rows():
    import glob
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "plaid_full", "search", "*.json"))):
        j = json.load(open(p)); m = j["metrics"]; k = j["k"]
        allmode = "search_all" in j.get("mode", "")
        met = {x: (f"{m[x]:.4f}" if int(x.split("@")[1]) <= k or x == "MRR@10" else "") for x in ("MRR@10", "R@50", "R@100", "R@1000")}
        if allmode:
            timing = f"search_all over {j['n_queries']} queries: {j['wall_s']:.1f} s incl. batched query encoding"
            qps = j["qps_incl_encode"]
        else:
            timing = (f"1 query at a time; dense_search ms mean/p50/p99 = {j['search_ms_mean']:.1f}/{j['search_ms_p50']:.1f}/{j['search_ms_p99']:.1f}; "
                      f"query encode {j['encode_ms_mean']:.1f} ms mean (excluded from qps); incl. encode mean/p99 {j['total_ms_mean']:.1f}/{j['total_ms_p99']:.1f} ms, "
                      f"{j['qps_incl_encode']:.1f} q/s")
            qps = j["qps_search_only"]
        out.append({"corpus": "msmarco_full", "method": "PLAID colbert-ai 0.2.22" + (" (CPU)" if j["device"] == "cpu" else ""),
                    "params": f"nbits=2;doc_maxlen=180;k={k};ncells={j['ncells']};centroid_score_threshold={j['centroid_score_threshold']};ndocs={j['ndocs']}" + (";search_all" if allmode else "") + (";run=isolated" if "_isolated" in p else ""),
                    "n_queries": j["n_queries"], **met, "qps": f"{qps:.1f}", "wall_s": f"{j['wall_s']:.1f}",
                    "hardware": ("CPU " + CPU_HW) if j["device"] == "cpu" else HW, "gpus": 0 if j["device"] == "cpu" else 1,
                    "cpu_threads": j["threads"], "batch_size": "all (search_all)" if allmode else 1,
                    "load_avg": f"{j['load_avg']:.0f}", "status": "measured",
                    "notes": timing + ("" if j["n_queries"] == 6980 else f"; METRICS OVER THE FIRST {j['n_queries']} QUERIES ONLY (not comparable)")
                             + conc(p)})
    return out


def main():
    rows = []
    fq, bq = q("float exhaustive"), q("binary exhaustive")
    base = {"corpus": "msmarco_full", "n_queries": 6980, "status": "measured"}
    met = lambda m: {k: f4(m[k]) for k in ("MRR@10", "R@50", "R@100", "R@1000")}

    # float exhaustive, torch, 4 GPUs (docs sharded, resident) -> float_top1000.npz
    infos = runinfo("float_torch", n=4)
    el = max(i["search_s"] for i in infos)
    rows.append({**base, **met(fq), "method": "float_exhaustive_maxsim",
                 "params": "impl=torch cuBLAS fp16 GEMM+amax;bucket=8;docs sharded over 4 GPUs (resident);k=1000",
                 "qps": f"{6980/el:.1f}", "wall_s": f"{el:.1f}", "hardware": HW, "gpus": 4, "cpu_threads": "4/proc",
                 "batch_size": 256, "load_avg": f"{max(i['load_start'] for i in infos):.0f}-{max(i['load_end'] for i in infos):.0f}",
                 "notes": "qps = 6980 / slowest shard search time (corpus already on GPU; build excluded); produced results/float_top1000.npz"})
    # 1-GPU streamed runs
    for tag, meth, impl, m in [("float_torch_stream1gpu", "float_exhaustive_maxsim", "torch cuBLAS fp16 GEMM+amax;bucket=8", fq),
                               ("float_triton_stream1gpu", "float_exhaustive_maxsim", "triton fused (maxsim_triton.py);pow2 buckets 16..256 (1.379x padding)", None),
                               ("binary_triton_stream1gpu", "binary_hamming_maxsim", "triton fused on ±1 fp16 (exact);pow2 buckets 16..256", bq)]:
        p = f"{ENC}/results/parts/{tag}_0of1.json"
        if not os.path.exists(p):
            continue
        i = json.load(open(p))
        if m is None:
            m = json.load(open(f"{ENC}/results/quality_triton_float.json"))
        rows.append({**base, **met(m), "method": meth,
                     "params": f"impl={impl};1 GPU;corpus streamed from host page cache in 262144-doc chunks (H2D+bucketing timed);k=1000",
                     "qps": f"{i['qps']:.1f}", "wall_s": f"{i['search_s']:.1f}", "hardware": HW, "gpus": 1, "cpu_threads": "4 + 1 prefetch thread",
                     "batch_size": 6980, "load_avg": f"{i['load_start']:.0f}-{i['load_end']:.0f}",
                     "notes": "all 6980 queries scored per streamed chunk (query batches of 256 inside); full collection does not fit in 80 GB as fp16"})
    # binary exhaustive reference (torch, 6 GPUs)
    infos = runinfo("binary_torch", n=6)
    el = max(i["search_s"] for i in infos)
    rows.append({**base, **met(bq), "method": "binary_hamming_maxsim",
                 "params": "impl=torch ±1 fp16 GEMM+amax (exact int);bucket=8;docs sharded over 6 GPUs (resident);k=1000",
                 "qps": f"{6980/el:.1f}", "wall_s": f"{el:.1f}", "hardware": HW, "gpus": 6, "cpu_threads": "4/proc",
                 "batch_size": 256, "load_avg": f"{min(i['load_start'] for i in infos):.0f}-{max(i['load_end'] for i in infos):.0f}",
                 "notes": "produced results/ref_binary_top1000.bin; triton 1-GPU run byte-identical; numpy popcount check 300 q x (1000 + 3000 random docs) OK"})
    for kp in (10, 20, 50, 100, 200, 500, 1000):
        rows.append({**base, **met(q(f"binary top-{kp} -> float rerank")), "method": "binary_topk_then_float_rerank",
                     "params": f"k'={kp};candidates = ref_binary_top1000[:k'];exact float MaxSim rerank",
                     "qps": "", "wall_s": "", "hardware": HW, "gpus": "", "cpu_threads": "", "batch_size": "",
                     "load_avg": "", "notes": "quality only; R@K for K > k' is capped by k'"})
    pub = {"corpus": "msmarco_full", "n_queries": 6980, "status": "published", "hardware": "", "gpus": "",
           "cpu_threads": "", "batch_size": 1, "load_avg": "", "wall_s": ""}
    rows += [
        {**pub, "method": "ColBERTv2 (paper)", "params": "Santhanam et al. NAACL 2022 Table 4, Official Dev (7k)",
         "MRR@10": "0.397", "R@50": "0.868", "R@100": "", "R@1000": "0.984", "qps": "", "notes": "published"},
        {**pub, "method": "PLAID ColBERTv2 k=1000 (paper)", "params": "arXiv 2205.09707 Table 3",
         "MRR@10": "0.398", "R@50": "", "R@100": "0.913", "R@1000": "0.975", "qps": "26.0",
         "hardware": "1x TITAN V (servers: 28-core Xeon Gold 6132, 4x TITAN V)",
         "notes": "published; qps = 1000/38.4 ms GPU latency, single query"},
        {**pub, "method": "PLAID ColBERTv2 k=10 (paper)", "params": "arXiv 2205.09707 Table 3",
         "MRR@10": "0.394", "R@50": "", "R@100": "", "R@1000": "", "qps": "87.0",
         "hardware": "1x TITAN V", "notes": "published; qps = 1000/11.5 ms GPU latency, single query"},
        {**pub, "method": "vanilla ColBERTv2 p=2 c=2^13 (PLAID paper)", "params": "arXiv 2205.09707 Table 3",
         "MRR@10": "0.397", "R@50": "", "R@100": "0.904", "R@1000": "0.966", "qps": "18.7",
         "hardware": "1x TITAN V", "notes": "published; qps = 1000/53.4 ms GPU latency, single query"},
    ]
    rows += cpu_rows() + plaid_rows()
    old = []
    if os.path.exists(CSV):
        with open(CSV) as f:
            old = list(csv.DictReader(f))
    keys = {(r["corpus"], r["method"], r["params"]) for r in rows}
    old = [r for r in old if (r.get("corpus"), r.get("method"), r.get("params")) not in keys]
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore"); w.writeheader()
        w.writerows([{k: r.get(k, "") for k in FIELDS} for r in old + rows])
    print(f"wrote {len(rows)} rows (+{len(old)} kept) to {CSV}")


if __name__ == "__main__":
    main()
