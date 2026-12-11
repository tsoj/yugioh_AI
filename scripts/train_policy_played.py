"""Trains the card policy or the set policy (crates/bot/src/search/cardpolicy.rs) on the search's
answers in game records (`bot-card-refs --played` -> scripts/policy_played_to_npz.py, merged by
--merge) together with bot-card-refs' references (every candidate searched: REFS.jsonl, as
scripts/train_card_policy.py / train_set_policy.py).

Loss: the cross-entropy of the candidates' softmax against the search's answer (one-hot: the
answers of many positions give the distribution), plus --ref-weight times the cross-entropy against
softmax(value / T) of the references (each step a batch of each). The net: score = w2 . relu(W1 x +
b1) + b2 per card (--heads: w2, b2 of the select hint's group, HINT_GROUPS, or of the hint), a set's score its cards' sum plus `size` per card and `finish` for none.

Held out: the played data's games with crc % HELD == 0, the references' as the older trainers
(crc32 of "file:line" % 10). Reported for the net, the rules' order and --compare models: the
answer first / in the first 3 (the played data), the best first / in the first 3 and the regrets
(the references).

    python3 scripts/train_policy_played.py --merge DIR SHARD.npz...
    python3 scripts/train_policy_played.py card OUT.json --data DIR --refs REFS.jsonl [--hidden 16]
    python3 scripts/train_policy_played.py set OUT.json --data DIR --refs REFS.jsonl...
"""

import argparse
import json
import os
import time
import zlib

import numpy as np
import torch

FEATURES = 137
# (the features' select hint one-hot: `heuristic::RULED`'s hints, another hint, none)
HINT0, HINTS = 97, 28
RULED = ("RELEASE DISCARD DESTROY REMOVE TOGRAVE RTOHAND ATOHAND TODECK SUMMON SPSUMMON FMATERIAL SMATERIAL XMATERIAL FACEUP FACEDOWN "
         "EQUIP REMOVEXYZ CONTROL TOFIELD POSCHANGE TRIBUTE DEATTACHFROM LMATERIAL ATTACKTARGET TARGET NEGATE").split() + ["other", "none"]
# (--heads groups: hints of a like effect, e.g. a gain (the best card) or a cost (the worst own card))
HINT_GROUPS = {
    "gain": "ATOHAND SUMMON SPSUMMON TOFIELD FACEUP EQUIP",
    "cost": "RELEASE TRIBUTE DISCARD FMATERIAL SMATERIAL XMATERIAL LMATERIAL REMOVEXYZ DEATTACHFROM",
    "removal": "DESTROY RTOHAND TODECK CONTROL NEGATE POSCHANGE FACEDOWN",
    "grave_banish": "TOGRAVE REMOVE",
    "attack": "ATTACKTARGET",
    "other": "TARGET other none",
}
POSITION_FEATURES = 122
POSITION_CLAMP = 100.0  # (as the bot's: `cardpolicy::POSITION_CLAMP`)
STRENGTH_SCALE = 1000.0
ARRAYS = ("x", "strength", "rank", "row_start", "kind", "played", "game", "set_start", "set_ptr", "set_cards")
# (the position's features per row, `cardpolicy::position_features`: in shards of rows that have them)
POSITION = "pos"


def merge(out, shards):
    """The shards as one directory of .npy files (offsets rebased), x memory-mapped."""
    os.makedirs(out, exist_ok=True)
    with np.load(shards[0]) as d:
        arrays = ARRAYS + ((POSITION,) if POSITION in d else ())
    sizes = []
    for s in shards:
        with np.load(s) as d:
            sizes.append({k: d[k].shape[0] for k in arrays})
    total = {k: sum(z[k] for z in sizes) - (len(shards) - 1 if k in ("row_start", "set_start", "set_ptr") else 0) for k in arrays}
    with np.load(shards[0]) as d:
        dtypes = {k: (d[k].dtype, d[k].shape[1:]) for k in arrays}
    outs = {k: np.lib.format.open_memmap(f"{out}/{k}.npy", mode="w+", dtype=dtypes[k][0], shape=(total[k], *dtypes[k][1])) for k in arrays}
    at = {k: 0 for k in arrays}
    base = {"row_start": 0, "set_start": 0, "set_ptr": 0}
    of = {"row_start": "x", "set_start": "set_ptr", "set_ptr": "set_cards"}
    for i, s in enumerate(shards):
        with np.load(s) as d:
            for k in arrays:
                a = d[k]
                if k in base:
                    a = a[(1 if i else 0) :] + base[k]
                outs[k][at[k] : at[k] + len(a)] = a
                at[k] += len(a)
        # (the next shard's offsets start where this shard's arrays end)
        base["row_start"] = at["x"]
        base["set_ptr"] = at["set_cards"]
        base["set_start"] = at["set_ptr"] - 1
    for k in arrays:
        assert at[k] == total[k], (k, at[k], total[k])
        outs[k].flush()
    print(f"{out}: {total['kind']} rows, {total['x']} cards from {len(shards)} shards")


class Played:
    """The played data of one policy (card: kind 0; set: kinds 1, 2)."""

    def __init__(self, path, policy, held, strength, position, games=None, held_games=None):
        d = {k: np.load(f"{path}/{k}.npy", mmap_mode="r") for k in ARRAYS + ((POSITION,) if position else ())}
        kind = np.asarray(d["kind"])
        rows = np.nonzero(kind == 0 if policy == "card" else kind > 0)[0]
        self.d, self.kind, self.strength, self.position = d, kind, strength, position
        self.row_start = np.asarray(d["row_start"])
        self.set_start, self.set_ptr, self.set_cards = (np.asarray(d[k]) for k in ("set_start", "set_ptr", "set_cards"))
        self.played = np.asarray(d["played"])
        is_held = (np.asarray(d["game"])[rows] % held) == 0
        self.train, self.held = rows[~is_held], rows[is_held]
        if games is not None:
            self.train = self.train[np.isin(np.asarray(d["game"])[self.train], np.load(games))]
        if held_games is not None:
            self.held = self.held[np.isin(np.asarray(d["game"])[self.held], np.load(held_games))]

    def features(self, cards, rows, card_row):
        """The cards' features (then their strengths, their rows' position features if wanted)."""
        x = np.asarray(self.d["x"][cards], dtype=np.float32)
        if self.strength:
            s = np.asarray(self.d["strength"][cards], dtype=np.float32)
            s[:, :3] /= STRENGTH_SCALE
            x = np.concatenate([x, s], 1)
        if self.position:
            pos = np.clip(np.asarray(self.d[POSITION][rows], dtype=np.float32), -POSITION_CLAMP, POSITION_CLAMP)
            x = np.concatenate([x, pos[card_row]], 1)
        return x

    def batch(self, rows):
        """Cards (features, row of each, the rules' rank), and the sets (members as (set, card)
        pairs, set of each, row of each) with the answer's set or card index per row."""
        rows = np.sort(rows)
        a, b = self.row_start[rows], self.row_start[rows + 1]
        lens = b - a
        cards = np.repeat(a - np.cumsum(lens) + lens, lens) + np.arange(lens.sum())
        card_row = np.repeat(np.arange(len(rows)), lens)
        first_card = np.cumsum(lens) - lens
        out = dict(x=self.features(cards, rows, card_row), card_row=card_row, rank=np.asarray(self.d["rank"][cards], dtype=np.int64), n=len(rows))
        if (self.kind[rows] == 0).all():
            out["answer"] = first_card + self.played[rows]
            return out
        # sets: their cards (indices in the row -> in the batch)
        sa, sb = self.set_start[rows], self.set_start[rows + 1]
        nsets = sb - sa
        sets = np.repeat(sa - np.cumsum(nsets) + nsets, nsets) + np.arange(nsets.sum())
        set_row = np.repeat(np.arange(len(rows)), nsets)
        pa, pb = self.set_ptr[sets], self.set_ptr[sets + 1]
        plen = pb - pa
        members = np.repeat(pa - np.cumsum(plen) + plen, plen) + np.arange(plen.sum())
        member_set = np.repeat(np.arange(len(sets)), plen)
        member_card = first_card[set_row[member_set]] + self.set_cards[members].astype(np.int64)
        first_set = np.cumsum(nsets) - nsets
        out.update(set_row=set_row, set_size=plen, member_set=member_set, member_card=member_card, answer=first_set + self.played[rows])
        return out


def load_refs(paths, policy, clamp, strength, position):
    """bot-card-refs rows with a spread, as batches' parts: features, values per candidate, sets."""
    rows = []
    for path in paths:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if policy == "set" and "sets" not in r:
                    continue
                v = np.array(r["values"], dtype=np.float64)
                if v.max() - v.min() < 1.0:
                    continue
                v = np.maximum(v, v.max() - clamp)
                x = np.array(r["features"], dtype=np.float32)[:, :FEATURES]
                if strength:
                    x = np.concatenate([x, np.zeros((len(x), 4), dtype=np.float32)], 1)
                    assert "strengths" in r, f"{path}: no strengths"
                    for i, s in enumerate(r["strengths"]):
                        if s is not None:
                            x[i, FEATURES:] = (*(np.array(s) / STRENGTH_SCALE), 1.0)
                if position:
                    assert "position" in r, f"{path}: no position features (bot-card-refs --annotate)"
                    x = np.concatenate([x, np.tile(np.clip(np.array(r["position"], dtype=np.float32), -POSITION_CLAMP, POSITION_CLAMP), (len(x), 1))], 1)
                order = r["order"] if "order" in r else r["rules"]
                rank = np.empty(len(x), dtype=np.int64)
                rank[np.array(order)] = np.arange(len(x))
                sets = r.get("sets") if policy == "set" else None
                rows.append(dict(x=x, v=v, rank=rank, sets=sets, type=r.get("type", "SELECT_CARD"), game=f"{r['file']}:{r['line']}"))
    return rows


def ref_batch(rows):
    lens = np.array([len(r["x"]) for r in rows])
    first_card = np.cumsum(lens) - lens
    out = dict(x=np.concatenate([r["x"] for r in rows]), card_row=np.repeat(np.arange(len(rows)), lens), rank=np.concatenate([r["rank"] for r in rows]), n=len(rows))
    out["v"] = np.concatenate([r["v"] for r in rows]).astype(np.float32)
    if rows[0]["sets"] is None:
        out["v_row"] = out["card_row"]
        return out
    nsets = np.array([len(r["sets"]) for r in rows])
    set_row = np.repeat(np.arange(len(rows)), nsets)
    plen = np.array([len(s) for r in rows for s in r["sets"]], dtype=np.int64)
    member_set = np.repeat(np.arange(len(plen)), plen)
    member_card = np.array([first_card[i] + c for i, r in enumerate(rows) for s in r["sets"] for c in s], dtype=np.int64)
    out.update(set_row=set_row, set_size=plen, member_set=member_set, member_card=member_card, v_row=set_row)
    return out


def hint_index(x):
    """Per card the select hint's index among HINTS (the features' hint one-hot)."""
    return x[:, HINT0 : HINT0 + HINTS].argmax(1)


def hint_heads(mode):
    """Per hint (RULED's order) its head: one for all (none), per HINT_GROUPS (groups), per hint (hints)."""
    if mode == "hints":
        return list(range(HINTS))
    if mode == "groups":
        group = {h: i for i, hints in enumerate(HINT_GROUPS.values()) for h in hints.split()}
        assert sorted(group) == sorted(RULED), "HINT_GROUPS: every hint in one group"
        return [group[h] for h in RULED]
    return [0] * HINTS


class Net(torch.nn.Module):
    """The net on standardized features: a hidden layer, then the output layer of the select hint's
    head (`heads`: per hint its head)."""

    def __init__(self, k, hidden, mu, sd, heads, hidden2=0):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.register_buffer("heads", torch.as_tensor(heads, dtype=torch.long))
        self.l1 = torch.nn.Linear(k, hidden)
        # (--hidden2: a second hidden layer)
        self.l1b = torch.nn.Linear(hidden, hidden2) if hidden2 else None
        self.l2 = torch.nn.Linear(hidden2 or hidden, max(heads) + 1)
        self.size = torch.nn.Parameter(torch.zeros(()))
        self.finish = torch.nn.Parameter(torch.zeros(()))

    def cards(self, x):
        h = torch.relu(self.l1((x - self.mu) / self.sd))
        if self.l1b is not None:
            h = torch.relu(self.l1b(h))
        out = self.l2(h)
        return out.gather(1, self.heads[hint_index(x)].unsqueeze(1)).squeeze(1)


def tensors(b, dev):
    return {k: torch.as_tensor(v, device=dev) if isinstance(v, np.ndarray) else v for k, v in b.items()}


def candidate_scores(card_score, b, size, finish):
    """Per candidate (card or set) its score and its row."""
    if "set_row" not in b:
        return card_score, b["card_row"]
    s = torch.zeros(len(b["set_row"]), device=card_score.device).index_add_(0, b["member_set"], card_score[b["member_card"]])
    s = s + size * b["set_size"] + finish * (b["set_size"] == 0)
    return s, b["set_row"]


def log_softmax_rows(s, row, n):
    m = torch.full((n,), -1e30, device=s.device).scatter_reduce(0, row, s, "amax")
    z = torch.zeros(n, device=s.device).index_add_(0, row, torch.exp(s - m[row]))
    return s - m[row] - torch.log(z)[row]


def softmax_target(v, row, n, temp):
    return torch.exp(log_softmax_rows(v / temp, row, n))


def ranks_of(s, row, n, target_idx=None, v=None):
    """Per row: the number of candidates scored above the answer (target_idx), or the values of the
    candidates in score order's first 1/3 (v): (best in first k, regret of the best in first k)."""
    if target_idx is not None:
        above = torch.zeros(n, device=s.device).index_add_(0, row, (s > s[target_idx][row]).float())
        return above
    order = torch.argsort(s, descending=True, stable=True)
    order = order[torch.argsort(row[order], stable=True)]  # rows ascending, within each by score
    r = row[order]
    pos = torch.arange(len(order), device=s.device) - torch.zeros(n, dtype=torch.long, device=s.device).scatter_reduce(0, r, torch.arange(len(order), device=s.device), "amin", include_self=False)[r]
    vv = v[order]
    best = torch.full((n,), -1e30, device=s.device).scatter_reduce(0, r, vv, "amax")
    out = {}
    for k in (1, 3):
        top = torch.full((n,), -1e30, device=s.device).scatter_reduce(0, r[pos < k], vv[pos < k], "amax")
        out[f"best{k}"] = (top >= best - 1e-6).float().mean().item()
        out[f"regret{k}"] = (best - top).mean().item()
    return out


def scorer_of(name, net, models):
    """A scoring function of cards' features: the net, the rules' order or a model file."""
    if name == "net":
        return lambda b: net.cards(b["x"]), net.size, net.finish
    if name == "rules":
        return lambda b: -b["rank"].float(), 0.0, 0.0
    m = models[name]
    dev = net.mu.device
    w1, b1 = (torch.tensor(m[k], dtype=torch.float32, device=dev) for k in ("w1", "b1"))
    w2 = torch.tensor([h["w2"] for h in m.get("heads", [m])], device=dev)
    b2 = torch.tensor([h["b2"] for h in m.get("heads", [m])], device=dev)
    heads = torch.tensor(m.get("hint_heads", [0] * HINTS), device=dev)
    k = w1.shape[1]

    def score(b):
        x = b["x"][:, :k]
        h = torch.relu(x @ w1.T + b1)
        if "w1b" in m:
            h = torch.relu(h @ torch.tensor(m["w1b"], device=dev).T + torch.tensor(m["b1b"], device=dev))
        out = h @ w2.T + b2
        return out.gather(1, heads[hint_index(x)].unsqueeze(1)).squeeze(1)

    return score, m.get("size", 0.0), m.get("finish", 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", nargs="?", choices=["card", "set"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--merge", nargs="+", metavar=("DIR", "SHARD"), help="merge shards into DIR")
    ap.add_argument("--data", help="the merged played data (--merge's DIR)")
    ap.add_argument("--refs", nargs="*", default=[])
    ap.add_argument("--ref-weight", type=float, default=1.0)
    ap.add_argument("--ref-batch", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--hidden2", type=int, default=0, help="a second hidden layer of this many units")
    ap.add_argument("--heads", choices=["none", "groups", "hints"], default="none", help="an output layer per select hint group (HINT_GROUPS) or per hint")
    ap.add_argument("--position", action="store_true", help="the position's features (a row's, every card's) as more features")
    ap.add_argument("--strength", action="store_true", help="each card's eval card-term strengths as 4 more features")
    ap.add_argument("--temp", type=float, default=500.0)
    ap.add_argument("--clamp", type=float, default=4000.0)
    ap.add_argument("--games", help="train on these games' played rows only (an npy of game keys); held out: all games")
    ap.add_argument("--held-games", help="evaluate on these held-out games only (an npy of game keys)")
    ap.add_argument("--held", type=int, default=20)
    ap.add_argument("--epochs", type=float, default=3.0, help="passes over the played data")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--clip", type=float, default=1.0, help="the gradients' largest norm")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-held", type=int, default=200000, help="held-out played rows evaluated")
    ap.add_argument("--compare", nargs="*", default=[], help="model JSON files to report alongside")
    a = ap.parse_args()
    if a.merge:
        merge(a.merge[0], a.merge[1:])
        return
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)

    assert not (a.position and a.strength), "--position or --strength (the bot reads the card's features, then the position's)"
    played = Played(a.data, a.policy, a.held, a.strength, a.position, a.games, a.held_games) if a.data else None
    refs = load_refs(a.refs, a.policy, a.clamp, a.strength, a.position)
    ref_held = [r for r in refs if zlib.crc32(r["game"].encode()) % 10 == 0]
    ref_train = [r for r in refs if zlib.crc32(r["game"].encode()) % 10 != 0]
    print(f"played: {len(played.train) if played else 0} train, {len(played.held) if played else 0} held out; references: {len(ref_train)} train, {len(ref_held)} held out", flush=True)

    # (the features' standardization, from a sample)
    if played is not None:
        sample = played.batch(rng.choice(played.train, min(200000, len(played.train)), replace=False))["x"]
    else:
        sample = np.concatenate([r["x"] for r in ref_train])
    k = sample.shape[1]
    mu, sd = torch.tensor(sample.mean(0), device=dev), torch.tensor(sample.std(0), device=dev)
    sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)

    held_rows = rng.choice(played.held, min(a.max_held, len(played.held)), replace=False) if played is not None else None
    held_batches = [tensors(played.batch(held_rows[i : i + 20000]), dev) for i in range(0, len(held_rows), 20000)] if played is not None else []
    ref_types = sorted({r["type"] for r in ref_held})
    ref_held_batches = {t: tensors(ref_batch([r for r in ref_held if r["type"] == t]), dev) for t in ref_types}
    models = {}
    for p in a.compare:
        with open(p) as f:
            models[os.path.basename(p)] = json.load(f)

    heads = hint_heads(a.heads)
    net = Net(k, a.hidden, mu, sd, heads, a.hidden2).to(dev)

    def report(names):
        with torch.no_grad():
            for name in names:
                score, size, finish = scorer_of(name, net, models)
                parts = []
                if held_batches:
                    hit1 = hit3 = n = 0
                    for b in held_batches:
                        s, row = candidate_scores(score(b), b, size, finish)
                        above = ranks_of(s, row, b["n"], target_idx=b["answer"])
                        hit1 += (above < 1).sum().item()
                        hit3 += (above < 3).sum().item()
                        n += b["n"]
                    parts.append(f"played first {hit1 / n:.4f} first3 {hit3 / n:.4f}")
                for t, b in ref_held_batches.items():
                    s, row = candidate_scores(score(b), b, size, finish)
                    m = ranks_of(s, row, b["n"], v=b["v"])
                    parts.append(f"refs {t} ({b['n']}) best {m['best1']:.3f}/{m['best3']:.3f} regret {m['regret1']:.0f}/{m['regret3']:.0f}")
                print(f"  {name}: " + "; ".join(parts), flush=True)

    report(["rules", *models])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    n_train = len(played.train) if played is not None else len(ref_train)
    steps_per_epoch = max(1, n_train // a.batch)
    total = int(a.epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)
    start, loss_sum, ref_sum = time.time(), 0.0, 0.0
    perm, at = None, 0
    for step in range(total):
        loss = torch.zeros((), device=dev)
        if played is not None:
            if perm is None or at + a.batch > len(perm):
                perm, at = rng.permutation(played.train), 0
            b = tensors(played.batch(perm[at : at + a.batch]), dev)
            at += a.batch
            s, row = candidate_scores(net.cards(b["x"]), b, net.size, net.finish)
            lp = -log_softmax_rows(s, row, b["n"])[b["answer"]].mean()
            loss = loss + lp
            loss_sum += lp.item()
        if ref_train and a.ref_weight > 0:
            rb = tensors(ref_batch([ref_train[i] for i in rng.integers(0, len(ref_train), a.ref_batch)]), dev)
            s, row = candidate_scores(net.cards(rb["x"]), rb, net.size, net.finish)
            v = rb["v"] - torch.full((rb["n"],), -1e30, device=dev).scatter_reduce(0, rb["v_row"], rb["v"], "amax")[rb["v_row"]]
            target = softmax_target(v, row, rb["n"], a.temp)
            lr_ = -(target * log_softmax_rows(s, row, rb["n"])).sum() / rb["n"]
            loss = loss + a.ref_weight * lr_
            ref_sum += lr_.item()
        opt.zero_grad()
        loss.backward()
        # (gradients' norm clipped: the position features' rare large values diverged without)
        torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
        opt.step()
        sched.step()
        if (step + 1) % (steps_per_epoch // 4 or 1) == 0 or step == total - 1:
            c = steps_per_epoch // 4 or 1
            print(f"step {step + 1}/{total} ({(step + 1) / steps_per_epoch:.2f} epochs, {time.time() - start:.0f} s): played loss {loss_sum / c:.4f}, refs loss {ref_sum / c:.4f}", flush=True)
            loss_sum = ref_sum = 0.0
            report(["net"])

    w = net.l1.weight.detach().cpu() / sd.cpu()
    b1 = net.l1.bias.detach().cpu() - (net.l1.weight.detach().cpu() * (mu.cpu() / sd.cpu())).sum(1)
    model = {
        "features": k - (POSITION_FEATURES if a.position else 0),
        **({"position": POSITION_FEATURES} if a.position else {}),
        "w1": w.tolist(),
        "b1": b1.tolist(),
        **({"w1b": net.l1b.weight.detach().cpu().tolist(), "b1b": net.l1b.bias.detach().cpu().tolist()} if net.l1b is not None else {}),
        "trained_on": {"played": a.data, "refs": a.refs},
        "args": vars(a),
    }
    w2, b2 = net.l2.weight.detach().cpu().tolist(), net.l2.bias.detach().cpu().tolist()
    if len(b2) == 1:
        model.update(w2=w2[0], b2=b2[0])
    else:
        model.update(heads=[{"w2": w, "b2": b} for w, b in zip(w2, b2)], hint_heads=heads)
    if a.policy == "set":
        model.update(size=net.size.item(), finish=net.finish.item())
    with open(a.out, "w") as f:
        json.dump(model, f)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
