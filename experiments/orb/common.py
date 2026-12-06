"""Shared protocol loading, place-recognition metrics, and CSV output for the ORB baselines."""
import csv, json, os, time
import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
# ORB_DATA: derived data dir (descriptors, protocol, GT); default $BITCORE_DATA/orb/data with BITCORE_DATA = ./data
DATA = os.environ.get('ORB_DATA', os.path.join(os.environ.get('BITCORE_DATA', 'data'), 'orb', 'data'))
RESULTS = os.environ.get('ORB_RESULTS', os.path.join(_ROOT, 'results', 'orb_baselines.csv'))
SEQS = ['00', '02', '05', '06']
TOLS = (4.0, 10.0)

FIELDS = ['seq', 'method', 'variant', 'knob', 'threads', 'n_map_frames', 'n_map_desc', 'n_query_frames',
          'n_query_desc', 'n_pos_4m', 'recall1_4m', 'maxrec_p100_4m', 'ap_4m', 'n_pos_10m', 'recall1_10m',
          'maxrec_p100_10m', 'ap_10m', 'desc_recall_vs_exact', 'ms_per_qframe_batch', 'ms_per_qframe_latency',
          'latency_threads', 'build_s', 'measured_on', 'loadavg_1m', 'notes']


class Seq:
    def __init__(self, seq, data=DATA, load_desc=True):
        self.seq = seq
        self.prot = json.load(open(os.path.join(data, f'protocol_{seq}.json')))
        ft = np.loadtxt(os.path.join(data, f'frames_{seq}.tsv'), skiprows=1)
        self.first = ft[:, 1].astype(np.int64)
        self.nd = ft[:, 2].astype(np.int64)
        self.xyz = ft[:, 3:6]
        self.S = self.prot['split_S']
        self.qframes = np.arange(*self.prot['query_frames'])
        self.m0, self.m1 = self.prot['map_desc_rows']
        self.q0, self.q1 = self.prot['query_desc_rows']
        self.frame = np.fromfile(os.path.join(data, f'frame_{seq}.u32'), np.uint32)
        if load_desc:
            self.desc = np.fromfile(os.path.join(data, f'desc_{seq}.bin'), np.uint8).reshape(-1, 32)
            assert len(self.desc) == len(self.frame)
        # GT distances query -> all map frames
        self.D = np.linalg.norm(self.xyz[self.qframes][:, None, :] - self.xyz[:self.S][None, :, :], axis=2)
        self.near = self.D.min(1)

    @property
    def map_desc(self):
        return self.desc[self.m0:self.m1]

    @property
    def query_desc(self):
        return self.desc[self.q0:self.q1]


def pr_metrics(retrieved, score, s, tol):
    """retrieved: map frame per query frame (-1 = nothing); score: higher = more confident."""
    retrieved = np.asarray(retrieved)
    score = np.asarray(score, np.float64)
    nq = len(retrieved)
    pos = s.near <= tol
    npos = int(pos.sum())
    ok = retrieved >= 0
    dist = np.full(nq, np.inf)
    dist[ok] = s.D[np.arange(nq)[ok], retrieved[ok]]
    correct = dist <= tol
    r1 = correct[pos].sum() / max(npos, 1)
    sc = np.where(ok, score, -np.inf)
    order = np.argsort(-sc, kind='stable')
    c = correct[order].astype(np.int64)
    ss = sc[order]
    tp = np.cumsum(c)
    k = np.arange(1, nq + 1)
    # only cut at boundaries between distinct scores (a threshold cannot split tied scores)
    cut = np.nonzero(np.r_[ss[1:] != ss[:-1], True])[0]
    cut = cut[np.isfinite(ss[cut])]
    prec = tp[cut] / k[cut]
    rec = tp[cut] / max(npos, 1)
    p100 = rec[prec >= 1.0]
    maxrec = float(p100.max()) if len(p100) else 0.0
    # average precision (step-wise, over the distinct-score cuts)
    prev_r, ap = 0.0, 0.0
    for p_, r_ in zip(prec, rec):
        ap += p_ * (r_ - prev_r)
        prev_r = r_
    return dict(npos=npos, recall1=float(r1), maxrec_p100=maxrec, ap=float(ap))


def quality_fields(retrieved, score, s):
    out = {}
    for tol in TOLS:
        m = pr_metrics(retrieved, score, s, tol)
        t = f'{int(tol)}m'
        out.update({f'n_pos_{t}': m['npos'], f'recall1_{t}': round(m['recall1'], 4),
                    f'maxrec_p100_{t}': round(m['maxrec_p100'], 4), f'ap_{t}': round(m['ap'], 4)})
    return out


def vote(match_map_row, keep, qframe_of_row, s):
    """One vote per kept query descriptor for the map frame of its match.
    Returns best map frame (most votes, lowest frame id on ties; -1 if no votes) and vote count."""
    nmapf = s.S
    qf = qframe_of_row[keep].astype(np.int64) - s.qframes[0]
    mf = s.frame[match_map_row[keep]].astype(np.int64)
    assert mf.max(initial=0) < nmapf
    cnt = np.bincount(qf * nmapf + mf, minlength=len(s.qframes) * nmapf).reshape(len(s.qframes), nmapf)
    best = cnt.argmax(1)
    sc = cnt[np.arange(len(best)), best]
    best = np.where(sc > 0, best, -1)
    return best, sc


def loadavg():
    return float(open('/proc/loadavg').read().split()[0])


def write_rows(rows):
    """Append/replace rows in the results CSV, keyed by (seq, method, variant, knob)."""
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    old = []
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            old = list(csv.DictReader(f))
    key = lambda r: (str(r['seq']), r['method'], r['variant'], str(r['knob']))
    newk = {key(r) for r in rows}
    old = [r for r in old if key(r) not in newk]
    allr = old + rows
    allr.sort(key=lambda r: (str(r['seq']), r['method'], r['variant'], str(r['knob'])))
    with open(RESULTS, 'w', newline='') as f:
        w = csv.DictWriter(f, FIELDS, extrasaction='ignore')
        w.writeheader()
        for r in allr:
            w.writerow({k: r.get(k, '') for k in FIELDS})


def base_row(s, method, variant, knob, threads):
    return dict(seq=s.seq, method=method, variant=variant, knob=knob, threads=threads, n_map_frames=s.S,
                n_map_desc=s.m1 - s.m0, n_query_frames=len(s.qframes), n_query_desc=s.q1 - s.q0,
                measured_on=time.strftime('%Y-%m-%d %H:%M'), loadavg_1m=loadavg())
