"""ctypes wrapper around orbcpu.cpp.

The shared library is looked up as $ORBCPU_SO if set, else $BUILD/liborbcpu.so (BUILD defaults to <repo>/build,
where `make` puts it). If it is missing or older than orbcpu.cpp it is compiled there on first import."""
import ctypes, os, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'orbcpu.cpp')
_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
SO = os.environ.get('ORBCPU_SO') or os.path.join(os.environ.get('BUILD', os.path.join(_ROOT, 'build')), 'liborbcpu.so')
DATA = os.environ.get('ORB_DATA', os.path.join(os.environ.get('BITCORE_DATA', 'data'), 'orb', 'data'))
SEQS = ['00', '02', '05', '06']


def _build():
    os.makedirs(os.path.dirname(os.path.abspath(SO)), exist_ok=True)
    if not os.path.exists(SO) or os.path.getmtime(SO) < os.path.getmtime(SRC):
        subprocess.check_call(['g++', '-O3', '-march=native', '-fopenmp', '-std=c++17', '-shared', '-fPIC',
                               '-o', SO, SRC])
    return ctypes.CDLL(SO)


_L = _build()
P = ctypes.c_void_p
_L.lib_build.restype = P
_L.lib_build.argtypes = [P, ctypes.c_long, ctypes.c_int]
_L.lib_free.argtypes = [P]
_L.set_qb.argtypes = [ctypes.c_int]
_L.bf_top2.argtypes = [P, P, ctypes.c_long, ctypes.c_int, P, P, ctypes.c_int, ctypes.c_int]
_L.bf_top2_ref.argtypes = [P, ctypes.c_long, P, ctypes.c_long, ctypes.c_int, P, P]
_L.voc_transform.argtypes = [P, P, P, P, P, ctypes.c_long, ctypes.c_int, P]
_L.bow_query.argtypes = [P, P, P, ctypes.c_int, P, P, P, ctypes.c_long, ctypes.c_int, P, P, P]


def _p(a):
    return a.ctypes.data_as(P)


class BFIndex:
    """Exact Hamming top-2 over a fixed library of 256-bit descriptors (n x 32 uint8)."""

    def __init__(self, lib, nth):
        self.lib = np.ascontiguousarray(lib, dtype=np.uint8)
        assert self.lib.shape[1] == 32
        self.h = _L.lib_build(_p(self.lib), len(self.lib), nth)

    def search(self, q, nth, lt_kb=0, qc_kb=0):
        q = np.ascontiguousarray(q, dtype=np.uint8)
        idx = np.empty((len(q), 2), np.uint32)
        dist = np.empty((len(q), 2), np.uint32)
        _L.bf_top2(self.h, _p(q), len(q), nth, _p(idx), _p(dist), lt_kb, qc_kb)
        return idx, dist

    def __del__(self):
        if getattr(self, 'h', None):
            _L.lib_free(self.h)
            self.h = None


def set_qb(qb):
    _L.set_qb(qb)


def bf_top2_ref(q, lib, nth):
    q = np.ascontiguousarray(q, dtype=np.uint8)
    lib = np.ascontiguousarray(lib, dtype=np.uint8)
    idx = np.empty((len(q), 2), np.uint32)
    dist = np.empty((len(q), 2), np.uint32)
    _L.bf_top2_ref(_p(q), len(q), _p(lib), len(lib), nth, _p(idx), _p(dist))
    return idx, dist


def voc_transform(voc, desc, nth):
    desc = np.ascontiguousarray(desc, dtype=np.uint8)
    out = np.empty(len(desc), np.int32)
    _L.voc_transform(_p(voc['nodes']), _p(voc['child_ptr']), _p(voc['child']), _p(voc['node_word']),
                     _p(desc), len(desc), nth, _p(out))
    return out


def bow_query(inv, nmap, q_ptr, q_word, q_val, nth, all_scores=False):
    nq = len(q_ptr) - 1
    best = np.empty(nq, np.int32)
    score = np.empty(nq, np.float32)
    alls = np.empty((nq, nmap), np.float32) if all_scores else None
    _L.bow_query(_p(inv['word_ptr']), _p(inv['post_frame']), _p(inv['post_val']), nmap,
                 _p(q_ptr), _p(q_word), _p(q_val), nq, nth, _p(best), _p(score),
                 _p(alls) if alls is not None else None)
    return best, score, alls


def load_seq(seq, data=DATA):
    """Returns dict with desc (n,32) u8 memmap, frame (n,) u32, frames table, poses (F,3,4)."""
    d = {}
    d['desc'] = np.fromfile(os.path.join(data, f'desc_{seq}.bin'), np.uint8).reshape(-1, 32)
    d['frame'] = np.fromfile(os.path.join(data, f'frame_{seq}.u32'), np.uint32)
    ft = np.loadtxt(os.path.join(data, f'frames_{seq}.tsv'), skiprows=1)
    d['first'] = ft[:, 1].astype(np.int64)
    d['ndesc'] = ft[:, 2].astype(np.int64)
    d['xyz'] = ft[:, 3:6]
    d['poses'] = np.loadtxt(os.path.join(data, f'poses_{seq}.txt')).reshape(-1, 3, 4)
    return d
