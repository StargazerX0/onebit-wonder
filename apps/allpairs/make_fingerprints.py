#!/usr/bin/env python3
"""Build 1024-bit Morgan/ECFP4 fingerprints for the first N valid PubChem compounds.

Input : PubChem CID-SMILES.gz ("CID<TAB>SMILES" per line), read in file order.
Output: raw binary, 128 bytes/molecule, bit k at byte k//8, bit position k%8
        (LSB-first) == numpy.packbits(bits, bitorder='little'); plus row-aligned
        uint32 little-endian CID files.

Fingerprint: rdkit.Chem.rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
with all other options at their defaults (no chirality, no bond-type-free mode,
standard Morgan atom invariants, countSimulation=False), molecule from
Chem.MolFromSmiles(smiles) with default sanitization. Bit-identical to
AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024) (verified in --verify).

Two outputs: a smaller file with the first SMALL_N rows (--small-n, default 10M) is
written as soon as enough in-order chunks are finished; the full N file afterwards. Both are prefixes of
the same ordered stream, so the 10M file == the first 10M rows of the N file.
"""
import argparse
import os
import subprocess
import sys
import time
import json
import logging
from multiprocessing import Pool

import numpy as np

FP_BITS = 1024
FP_BYTES = FP_BITS // 8

_gen = None


def _init_worker():
    global _gen
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    _gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)


def _process_chunk(args):
    """Fingerprint one chunk of lines; write per-chunk .bin/.cid files.

    A few PubChem entries (huge fused polycyclic aromatics) make RDKit's
    MolFromSmiles run for >10 minutes (effectively hang). C++ code cannot be
    interrupted from Python, so the chunk is computed in a forked child that
    publishes its current line offset in shared memory; if one molecule takes
    longer than `timeout` seconds the child is killed, that line is recorded as
    skipped ("timeout"), and the chunk is recomputed from scratch with it excluded.

    Returns (chunk_id, first_line, n_lines, n_valid, skipped) where skipped is a
    list of (offset_in_chunk, cid_or_-1, reason)."""
    import mmap
    import signal
    import pickle
    chunk_id, first_line, lines, chunk_dir, timeout = args
    timeouts = {}  # offset -> cid
    res_path = os.path.join(chunk_dir, f"chunk_{chunk_id:06d}.res.tmp")
    while True:
        shm = mmap.mmap(-1, 8)
        shm[:8] = (-1).to_bytes(8, "little", signed=True)
        pid = os.fork()
        if pid == 0:  # child
            code = 1
            try:
                out = _compute_chunk(lines, set(timeouts), shm)
                with open(res_path, "wb") as f:
                    pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
                code = 0
            finally:
                os._exit(code)
        last_off, last_t = None, time.time()
        while True:
            wpid, status = os.waitpid(pid, os.WNOHANG)
            if wpid:
                break
            off = int.from_bytes(shm[:8], "little", signed=True)
            now = time.time()
            if off != last_off:
                last_off, last_t = off, now
            elif now - last_t > timeout and off >= 0:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                parts = lines[off].split("\t")
                try:
                    timeouts[off] = int(parts[0])
                except ValueError:
                    timeouts[off] = -1
                wpid = None
                break
            time.sleep(0.2)
        shm.close()
        if wpid is None:
            continue  # restart this chunk with the slow line excluded
        if os.WEXITSTATUS(status) != 0:
            raise RuntimeError(f"chunk {chunk_id} child failed with status {status}")
        with open(res_path, "rb") as f:
            fps, cids, skipped = pickle.load(f)
        os.remove(res_path)
        break
    skipped += [(o, c, "timeout") for o, c in timeouts.items()]
    skipped.sort()
    k = len(cids)
    tmpb = os.path.join(chunk_dir, f"chunk_{chunk_id:06d}.bin.tmp")
    tmpc = os.path.join(chunk_dir, f"chunk_{chunk_id:06d}.cid.tmp")
    fps.tofile(tmpb)
    cids.tofile(tmpc)
    os.replace(tmpb, tmpb[:-4])
    os.replace(tmpc, tmpc[:-4])
    return chunk_id, first_line, len(lines), k, skipped


def _compute_chunk(lines, skip_offsets, shm):
    from rdkit import Chem
    n = len(lines)
    fps = np.zeros((n, FP_BYTES), dtype=np.uint8)
    cids = np.zeros(n, dtype="<u4")
    skipped = []
    k = 0
    for off, line in enumerate(lines):
        shm[:8] = off.to_bytes(8, "little", signed=True)
        if off in skip_offsets:
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2 or not parts[1]:
            skipped.append((off, -1, "malformed"))
            continue
        try:
            cid = int(parts[0])
        except ValueError:
            skipped.append((off, -1, "bad_cid"))
            continue
        try:
            mol = Chem.MolFromSmiles(parts[1])
        except Exception:
            mol = None
        if mol is None:
            skipped.append((off, cid, "rdkit_parse_fail"))
            continue
        bits = _gen.GetFingerprintAsNumPy(mol)  # uint8 0/1, length 1024
        fps[k] = np.packbits(bits, bitorder="little")
        cids[k] = cid
        k += 1
    return fps[:k].copy(), cids[:k].copy(), skipped


def concat_prefix(chunk_dir, chunk_infos, n_rows, out_bin, out_cid, log):
    """Concatenate per-chunk files in order, truncated to exactly n_rows rows."""
    t0 = time.time()
    remaining = n_rows
    with open(out_bin + ".tmp", "wb") as fb, open(out_cid + ".tmp", "wb") as fc:
        for info in chunk_infos:
            if remaining <= 0:
                break
            take = min(info["valid"], remaining)
            cid_ = info["id"]
            with open(os.path.join(chunk_dir, f"chunk_{cid_:06d}.bin"), "rb") as f:
                fb.write(f.read(take * FP_BYTES))
            with open(os.path.join(chunk_dir, f"chunk_{cid_:06d}.cid"), "rb") as f:
                fc.write(f.read(take * 4))
            remaining -= take
    assert remaining == 0, remaining
    import filecmp
    for tmp, final in ((out_bin + ".tmp", out_bin), (out_cid + ".tmp", out_cid)):
        if os.path.exists(final):
            # A previous (interrupted) run may already have published this file and
            # other jobs may be reading it: keep it if identical, refuse otherwise.
            if filecmp.cmp(tmp, final, shallow=False):
                os.remove(tmp)
                log.info("%s already exists and is byte-identical; kept", final)
                continue
            raise RuntimeError(f"{final} exists and differs from the new output ({tmp})")
        os.replace(tmp, final)
    assert os.path.getsize(out_bin) == n_rows * FP_BYTES
    assert os.path.getsize(out_cid) == n_rows * 4
    log.info("wrote %s (%d rows) in %.1fs", out_bin, n_rows, time.time() - t0)


def lines_consumed(chunk_infos, n_rows):
    """Number of input lines consumed and skipped records up to the n_rows-th valid molecule."""
    remaining = n_rows
    consumed = 0
    skipped = []
    for info in chunk_infos:
        if info["valid"] < remaining:
            remaining -= info["valid"]
            consumed += info["lines"]
            skipped += [(info["first_line"] + o, c, r) for o, c, r in info["skipped"]]
            continue
        # cutoff falls inside this chunk: find offset of the remaining-th valid line
        sk = sorted(info["skipped"])
        valid_seen = 0
        off = 0
        si = 0
        while valid_seen < remaining:
            if si < len(sk) and sk[si][0] == off:
                skipped.append((info["first_line"] + off, sk[si][1], sk[si][2]))
                si += 1
            else:
                valid_seen += 1
            off += 1
        consumed += off
        break
    return consumed, skipped


def verify(args):
    """Verify bit layout/CIDs on sampled rows; popcount stats; prefix identity."""
    from rdkit import Chem, RDLogger, DataStructs
    from rdkit.Chem import AllChem, rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
    big_bin, big_cid = args.verify_files[0], args.verify_files[1]
    n = os.path.getsize(big_bin) // FP_BYTES
    fps = np.memmap(big_bin, dtype=np.uint8, mode="r").reshape(n, FP_BYTES)
    cids = np.fromfile(big_cid, dtype="<u4")
    assert len(cids) == n
    print(f"rows={n}")
    print("CIDs strictly increasing:", bool(np.all(np.diff(cids.astype(np.int64)) > 0)))
    rng = np.random.default_rng(0)
    rows = np.unique(np.concatenate([np.arange(5), np.arange(n - 5, n),
                                     rng.choice(n, args.verify_samples, replace=False)]))
    want = {int(cids[r]): int(r) for r in rows}
    smi = {}
    dec = subprocess.Popen(["pigz", "-dc", args.input], stdout=subprocess.PIPE, bufsize=1 << 24)
    last = int(cids[-1])
    for raw in dec.stdout:
        c, s = raw.split(b"\t", 1)
        c = int(c)
        if c in want:
            smi[c] = s.decode().rstrip("\n")
        if c >= last:
            break
    dec.kill()
    nbad = 0
    for c, r in want.items():
        mol = Chem.MolFromSmiles(smi[c])
        on_gen = list(gen.GetFingerprint(mol).GetOnBits())
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=FP_BITS)
        on_old = list(bv.GetOnBits())
        stored = fps[r]
        on_file = [k for k in range(FP_BITS) if (stored[k // 8] >> (k % 8)) & 1]
        on_pack = list(np.flatnonzero(np.unpackbits(stored, bitorder="little")))
        ok = on_gen == on_old == on_file == on_pack
        nbad += not ok
        if r < 3:
            print(f"row {r} CID {c} {smi[c]} onbits={on_file[:12]}... n_on={len(on_file)} match={ok}")
    print(f"verified {len(want)} rows (generator == AllChem bitvect == file LSB-first decode): "
          f"{len(want) - nbad} ok, {nbad} mismatch")
    # popcount stats over the whole file
    pc = np.empty(n, dtype=np.uint16)
    step = 1_000_000
    for i in range(0, n, step):
        pc[i:i + step] = np.bitwise_count(fps[i:i + step]).sum(axis=1, dtype=np.uint16)
    print(f"popcount: mean={pc.mean():.3f} std={pc.std():.3f} min={pc.min()} max={pc.max()} "
          f"median={np.median(pc):.0f} zero_rows={(pc == 0).sum()}")
    if len(args.verify_files) == 4:
        sb, sc = args.verify_files[2], args.verify_files[3]
        m = os.path.getsize(sb) // FP_BYTES
        small = np.memmap(sb, dtype=np.uint8, mode="r").reshape(m, FP_BYTES)
        same = all(np.array_equal(small[i:i + step], fps[i:i + step]) for i in range(0, m, step))
        same_c = np.array_equal(np.fromfile(sc, dtype="<u4"), cids[:m])
        spc = pc[:m]
        print(f"small file rows={m}; identical to first {m} rows of big file: fps={same} cids={same_c}")
        print(f"small file popcount: mean={spc.mean():.3f} min={spc.min()} max={spc.max()}")


def main():
    if "--verify" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--verify", action="store_true")
        ap.add_argument("--input", required=True)
        ap.add_argument("--verify-files", nargs="+", required=True,
                        help="BIG.bin BIG.cid [SMALL.bin SMALL.cid]")
        ap.add_argument("--verify-samples", type=int, default=2000)
        verify(ap.parse_args())
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CID-SMILES.gz")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--chunk-dir", required=True)
    ap.add_argument("--n", type=int, default=100_000_000)
    ap.add_argument("--small-n", type=int, default=10_000_000)
    ap.add_argument("--procs", type=int, default=100)
    ap.add_argument("--chunk-lines", type=int, default=200_000)
    ap.add_argument("--max-inflight", type=int, default=400)
    ap.add_argument("--log", default="make_fingerprints.log")
    ap.add_argument("--timeout", type=float, default=60.0,
                    help="per-molecule wall-time limit (s); slower lines are skipped as 'timeout'")
    ap.add_argument("--prefix", default="pubchem_ecfp4_1024")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.chunk_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(args.log), logging.StreamHandler(sys.stdout)])
    log = logging.getLogger("fp")
    import rdkit
    log.info("start: rdkit %s numpy %s input=%s n=%d small_n=%d procs=%d chunk_lines=%d timeout=%.0fs",
             rdkit.__version__, np.__version__, args.input, args.n, args.small_n,
             args.procs, args.chunk_lines, args.timeout)

    def tag(n):
        return f"{n // 1_000_000}M" if n % 1_000_000 == 0 else str(n)

    out = {n: (os.path.join(args.outdir, f"{args.prefix}_{tag(n)}.bin"),
               os.path.join(args.outdir, f"{args.prefix}_{tag(n)}.cid"))
           for n in (args.small_n, args.n)}

    t_start = time.time()
    dec = subprocess.Popen(["pigz", "-dc", args.input], stdout=subprocess.PIPE,
                           bufsize=1 << 24)
    import io
    reader = io.TextIOWrapper(dec.stdout, encoding="utf-8", errors="replace", newline="\n")

    pool = Pool(args.procs, initializer=_init_worker)
    pending = {}            # chunk_id -> AsyncResult
    pending_lines = {}      # chunk_id -> n lines
    done_infos = []         # in-order completed chunk infos
    next_chunk = 0
    next_line = 0
    next_collect = 0
    valid_inorder = 0
    eof = False
    small_written = False
    last_log = 0.0

    while True:
        # Submit more work while lines in flight could still be needed.
        inflight_lines = sum(pending_lines.values())
        while (not eof and len(pending) < args.max_inflight
               and valid_inorder + inflight_lines < args.n):
            lines = []
            for _ in range(args.chunk_lines):
                ln = reader.readline()
                if not ln:
                    eof = True
                    break
                lines.append(ln)
            if lines:
                pending[next_chunk] = pool.apply_async(
                    _process_chunk, ((next_chunk, next_line, lines, args.chunk_dir, args.timeout),))
                pending_lines[next_chunk] = len(lines)
                inflight_lines += len(lines)
                next_line += len(lines)
                next_chunk += 1
        if next_collect not in pending:
            break  # nothing more in flight
        cid_, first_line, nl, nv, sk = pending.pop(next_collect).get()
        pending_lines.pop(next_collect)
        assert cid_ == next_collect
        done_infos.append(dict(id=cid_, first_line=first_line, lines=nl, valid=nv, skipped=sk))
        valid_inorder += nv
        next_collect += 1

        now = time.time()
        if now - last_log > 15:
            el = now - t_start
            log.info("progress: %d chunks done (in order), %d lines, %d valid (%.2f%%), "
                     "%.0f mol/s, elapsed %.0fs", next_collect,
                     sum(i["lines"] for i in done_infos), valid_inorder,
                     100.0 * valid_inorder / args.n, valid_inorder / el, el)
            last_log = now
        if not small_written and valid_inorder >= args.small_n:
            concat_prefix(args.chunk_dir, done_infos, args.small_n, *out[args.small_n], log)
            small_written = True
            log.info("small (%d-row) file ready after %.0fs", args.small_n, time.time() - t_start)
        if valid_inorder >= args.n and not pending:
            break

    pool.close()
    pool.join()
    dec.stdout.close()
    dec.kill()
    dec.wait()

    if valid_inorder < args.n:
        log.error("only %d valid molecules available (< %d)", valid_inorder, args.n)
        n_final = valid_inorder
    else:
        n_final = args.n
    if not small_written:
        concat_prefix(args.chunk_dir, done_infos, min(args.small_n, n_final), *out[args.small_n], log)
    concat_prefix(args.chunk_dir, done_infos, n_final, *out[args.n], log)

    summary = {}
    for n in sorted(set((args.small_n, n_final))):
        consumed, skipped = lines_consumed(done_infos, n)
        reasons = {}
        for _, _, r in skipped:
            reasons[r] = reasons.get(r, 0) + 1
        summary[str(n)] = dict(rows=n, lines_consumed=consumed, skipped=len(skipped),
                               skipped_by_reason=reasons,
                               last_line_index_0based=consumed - 1)
        with open(os.path.join(args.outdir, f"{args.prefix}_{tag(n)}.skipped.tsv"), "w") as f:
            f.write("line_index_0based\tcid\treason\n")
            for li, c, r in skipped:
                f.write(f"{li}\t{c}\t{r}\n")
    summary["wall_time_s"] = time.time() - t_start
    summary["rdkit_version"] = rdkit.__version__
    summary["total_lines_read"] = next_line
    with open(os.path.join(args.outdir, f"{args.prefix}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log.info("done: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
