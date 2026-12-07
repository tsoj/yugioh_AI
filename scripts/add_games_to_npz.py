"""More recorded games added to scripts/sprt_games_to_npz.py's npz and its card lists
(scripts/eval_cards/sprt_cards_to_npz.py): per set bot-refeature's rows (feature sets mover2 and
cards) and a meta file as scripts/collect_sprt_games.py writes it. Each set is a new `src` (its
search values in their own scale; rows of bot-refeature --unlabeled have the value NaN: the result
only). A set's deck pair that the base has (the same deck names) gets the base's pair number, so
held-out pairs stay held out; the others get new numbers after the base's. The base's rows keep
their numbers: train_eval_mover.py --held-below can draw the held-out pairs from the base alone.

Two steps, so that neither the rows nor the npz need to fit in memory:

  scripts/add_games_to_npz.py parse ROWS.jsonl META.jsonl SET_DIR
  scripts/add_games_to_npz.py build BASE.npz BASE_CARDS.npz BASE_META.jsonl OUT.npz OUT_CARDS.npz SET_DIR... [--x-dtype float16]

parse: one set's rows as raw arrays in SET_DIR (after it, ROWS.jsonl can go). build: the base's
arrays, then the sets' rows, streamed into OUT.npz and OUT_CARDS.npz (uncompressed, as
train_eval_mover.py memory-maps them). --x-dtype: the features' type (float16: half the size; the
trainer's --host-x keeps them as float16 anyway).

(BASE_META: collect_sprt_games.py's meta of the base's SPRT games, for their pair numbers)
"""
import json
import multiprocessing as mp
import os
import shutil
import sys
import zipfile
import zlib

import numpy as np

KEYS = ["value", "result", "game", "player", "turn", "depth"]
# (a set's raw arrays: name -> dtype; per row, and per card entry)
ROW_FILES = {"x": np.float32, "value": np.float64, "cnt": np.int64, **{k: np.int64 for k in KEYS if k != "value"}}
CARD_FILES = {"codes": np.int32, "flags": np.int8}
N_FEATURES = 87
CHUNK = 1 << 20


def parse_lines(lines):
    n = len(lines)
    a = {k: np.empty((n, N_FEATURES) if k == "x" else n, t) for k, t in ROW_FILES.items()}
    codes, flags = [], []
    for i, l in enumerate(lines):
        r = json.loads(l)
        a["x"][i] = r["mover2"]
        for k in KEYS:
            a[k][i] = np.nan if r[k] is None else r[k]
        a["cnt"][i] = len(r["cards"])
        for code, b, m, ng, u in r["cards"]:
            codes.append(code)
            flags.append(b * 8 + m * 4 + ng * 2 + u)
    return a, {"codes": np.array(codes, np.int32), "flags": np.array(flags, np.int8)}


def chunks(path, size=50000):
    buf = []
    with open(path) as f:
        for l in f:
            buf.append(l)
            if len(buf) == size:
                yield buf
                buf = []
    if buf:
        yield buf


def parse(rows, meta, set_dir):
    os.makedirs(set_dir, exist_ok=True)
    files = {k: open(os.path.join(set_dir, k), "wb") for k in [*ROW_FILES, *CARD_FILES]}
    n = 0
    with mp.get_context("fork").Pool(24) as p:
        for a, c in p.imap(parse_lines, chunks(rows), chunksize=1):
            for k, v in {**a, **c}.items():
                files[k].write(v.tobytes())
            n += len(a["cnt"])
    for f in files.values():
        f.close()
    shutil.copy(meta, os.path.join(set_dir, "meta.jsonl"))
    entries = os.path.getsize(os.path.join(set_dir, "flags"))
    with open(os.path.join(set_dir, "info.json"), "w") as f:
        json.dump({"rows": n, "entries": entries, "name": rows}, f)
    print(f"{rows}: {n} rows, {entries} card entries -> {set_dir}", flush=True)


def member(path, name):
    """The array `name` of an uncompressed npz as a memory map (as train_eval_mover.py reads it)."""
    info = zipfile.ZipFile(path).getinfo(name + ".npy")
    assert info.compress_type == zipfile.ZIP_STORED, f"{path}: {name} is compressed"
    with open(path, "rb") as f:
        f.seek(info.header_offset + 26)
        f.seek(info.header_offset + 30 + int.from_bytes(f.read(2), "little") + int.from_bytes(f.read(2), "little"))
        version = np.lib.format.read_magic(f)
        shape, _, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        return np.memmap(path, dtype, "r", f.tell(), shape)


def raw(set_dir, name, n):
    t = {**ROW_FILES, **CARD_FILES}[name]
    return np.memmap(os.path.join(set_dir, name), t, "r", shape=(n, N_FEATURES) if name == "x" else (n,))


def in_chunks(a, f=lambda c, i: c):
    for i in range(0, len(a), CHUNK):
        yield f(a[i:i + CHUNK], i)


def write_member(z, name, parts, dtype, shape):
    """An .npy member of the npz written from parts (arrays along axis 0), not all in memory. Floats
    narrowed to `dtype` are clipped to its range (a few outliers, such as an ATK beyond float16's
    65504, would become inf)."""
    dtype = np.dtype(dtype)
    with z.open(name + ".npy", "w", force_zip64=True) as f:
        np.lib.format.write_array_header_2_0(f, {"descr": np.lib.format.dtype_to_descr(dtype), "fortran_order": False, "shape": shape})
        n = clipped = 0
        for p in parts:
            if dtype.kind == "f" and p.dtype.kind == "f" and p.dtype.itemsize > dtype.itemsize:
                hi = np.finfo(dtype).max
                out = np.abs(p) > hi
                clipped += int(out.any(axis=tuple(range(1, p.ndim))).sum())
                p = np.clip(p, -hi, hi)
            f.write(np.ascontiguousarray(p, dtype=dtype).tobytes())
            n += len(p)
        assert n == shape[0], (name, n, shape)
        if clipped:
            print(f"   {name}: {clipped} rows clipped to the range of {dtype}", flush=True)


def build(base, base_cards, base_meta, out, out_cards, set_dirs, x_dtype):
    d = np.load(base)
    bsrc, bgame, bpair = d["src"], d["game"], d["pair"]
    # (sprt_games_to_npz.py: the SPRT games' pair numbers are their keys' order in the meta, after the rounds')
    off_pair = int(bpair[bsrc != 0].max()) + 1
    keys = {}
    for l in open(base_meta):
        keys.setdefault(json.loads(l)["pair"], len(keys))
    pair_of = {k: i + off_pair for k, i in keys.items()}
    next_pair, next_game, next_src = int(bpair.max()) + 1, int(bgame.max()) + 1, int(bsrc.max()) + 1
    print("base rows", len(bsrc), "pairs", len(np.unique(bpair)), "(--held-below", int(bpair.max()) + 1, "for held-out pairs of the base only)", flush=True)

    # per set: its directory, rows, card entries, and per game: pair, the pair's first deck's seat, validation game
    sets = []
    for s in set_dirs:
        info = json.load(open(os.path.join(s, "info.json")))
        M = [json.loads(l) for l in open(os.path.join(s, "meta.jsonl"))]
        gp, shared = [], 0
        for m in M:
            if m["pair"] not in pair_of:
                pair_of[m["pair"]] = next_pair
                next_pair += 1
            else:
                shared += m["pair"] in keys
            gp.append(pair_of[m["pair"]])
        gp = np.array(gp)
        gaseat = np.array([1 - m["order"] for m in M])
        gval = np.array([zlib.crc32(f"{info['name']}:{i}".encode()) % 10 == 0 for i in range(len(M))])
        value = raw(s, "value", info["rows"])
        print(f"{s}: {info['rows']} rows, {len(M)} games, src {next_src}, {len(np.unique(gp))} pairs ({shared} games in base pairs), "
              f"{int(np.isfinite(value).sum())} rows with a search value", flush=True)
        sets.append(dict(dir=s, n=info["rows"], entries=info["entries"], gp=gp, gaseat=gaseat, gval=gval, game0=next_game, src=next_src))
        next_game += len(M)
        next_src += 1

    def set_column(s, k):
        """The set's column `k` in chunks, as the base has it."""
        if k == "x":
            return in_chunks(raw(s["dir"], "x", s["n"]))
        if k in ("value", "result", "player", "turn", "depth"):
            return in_chunks(raw(s["dir"], k, s["n"]))
        g = raw(s["dir"], "game", s["n"])
        f = {"game": lambda c, i: c + s["game0"], "pair": lambda c, i: s["gp"][c], "aseat": lambda c, i: s["gaseat"][c],
             "valgame": lambda c, i: s["gval"][c], "src": lambda c, i: np.full(len(c), s["src"]),
             "static": lambda c, i: np.zeros(len(c), np.float32)}[k]
        return in_chunks(g, f)

    # the npz: the base's arrays, then the sets' rows
    N = len(bsrc) + sum(s["n"] for s in sets)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for k in d.files:
            b = member(base, k)
            dtype = np.dtype(x_dtype) if k == "x" and x_dtype else b.dtype
            parts = [in_chunks(b)] + [set_column(s, k) for s in sets]
            write_member(z, k, (c for p in parts for c in p), dtype, (N,) + b.shape[1:])
            print("  ", k, flush=True)
    print("wrote", out, "rows", N, flush=True)

    # the card lists: the base's, then the sets' (codes: the union, cidx into it)
    cb = {k: member(base_cards, k) for k in ("off", "codes", "cidx", "bucket", "mine", "negated", "used")}
    assert len(cb["off"]) == len(bsrc) + 1
    set_codes = [np.unique(np.concatenate(list(in_chunks(raw(s["dir"], "codes", s["entries"]), lambda c, i: np.unique(c))) or [np.zeros(0, np.int32)])) for s in sets]
    codes_all = np.unique(np.concatenate([np.asarray(cb["codes"])] + set_codes).astype(np.int64))
    base_map = np.searchsorted(codes_all, np.asarray(cb["codes"])).astype(np.int32)
    E = int(cb["off"][-1]) + sum(s["entries"] for s in sets)

    def offs():
        yield from in_chunks(cb["off"][:-1])
        last = int(cb["off"][-1])
        for s in sets:
            cnt = raw(s["dir"], "cnt", s["n"])
            for c in in_chunks(cnt):
                o = last + np.cumsum(c) - c
                last += int(c.sum())
                yield o
        assert last == E
        yield np.array([E])

    def flag_bits(shift):
        return lambda c, i: ((c >> shift) & 1).astype(np.int8) if shift < 3 else (c >> 3).astype(np.int8)

    def entries(k):
        if k == "cidx":
            yield from in_chunks(cb["cidx"], lambda c, i: base_map[c])
            for s in sets:
                yield from in_chunks(raw(s["dir"], "codes", s["entries"]), lambda c, i: np.searchsorted(codes_all, c).astype(np.int32))
        else:
            yield from in_chunks(cb[k])
            shift = {"bucket": 3, "mine": 2, "negated": 1, "used": 0}[k]
            for s in sets:
                yield from in_chunks(raw(s["dir"], "flags", s["entries"]), flag_bits(shift))

    with zipfile.ZipFile(out_cards, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        write_member(z, "off", offs(), np.int64, (N + 1,))
        write_member(z, "codes", [codes_all], np.int64, (len(codes_all),))
        write_member(z, "cidx", entries("cidx"), np.int32, (E,))
        for k in ("bucket", "mine", "negated", "used"):
            write_member(z, k, entries(k), np.int8, (E,))
    print("wrote", out_cards, "entries", E, "codes", len(codes_all), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["parse"] and len(a) == 4:
        parse(*a[1:])
    elif a[:1] == ["build"] and len(a) >= 7:
        x_dtype = None
        if "--x-dtype" in a:
            i = a.index("--x-dtype")
            x_dtype = a[i + 1]
            del a[i:i + 2]
        build(*a[1:6], a[6:], x_dtype)
    else:
        sys.exit(__doc__)
