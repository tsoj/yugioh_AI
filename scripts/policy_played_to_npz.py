"""`bot-card-refs --played` rows -> one npz (the card and set policies' imitation data):

  x          [C, F] float16   every row's cards' features (`cardpolicy::card_features`), row by row
  strength   [C, 4] float16   each card's strengths in the eval's card term (hand, GY, field; LP) and
                              whether its code has them
  pos        [R, P] float16   each row's position features (`cardpolicy::position_features`), if the rows have them
  rank       [C] int16        each card's rank in the rules' order
  row_start  [R + 1] int64    row r's cards: x[row_start[r]:row_start[r + 1]]
  kind       [R] int8         0 a one-card selection, 1 several cards, 2 a sum
  played     [R] int32        the answer: a card (kind 0) or a set (kinds 1, 2)
  game       [R] int64        crc32 of "SOURCE:file:line" (the held-out split by game)
  set_start  [R + 1] int64    row r's sets: set_cards[set_ptr[set_start[r]]:set_ptr[set_start[r + 1]]]
  set_ptr    [S + 1] int64    set s's cards: set_cards[set_ptr[s]:set_ptr[s + 1]] (indices in its row)
  set_cards  [*] int16

    python3 scripts/policy_played_to_npz.py ROWS.jsonl OUT.npz SOURCE
"""

import json
import sys
import zlib

import numpy as np

KINDS = {"SELECT_CARD": 1, "SELECT_SUM": 2}


def main():
    rows_path, out, source = sys.argv[1:4]
    xs, strengths, ranks, positions = [], [], [], []
    row_start, kind, played, game = [0], [], [], []
    set_start, set_ptr, set_cards = [0], [0], []
    with open(rows_path) as f:
        for line in f:
            r = json.loads(line)
            x = np.array(r["features"], dtype=np.float32)
            n = len(x)
            xs.append(x.astype(np.float16))
            s = np.zeros((n, 4), dtype=np.float32)
            for i, v in enumerate(r["strengths"]):
                if v is not None:
                    s[i] = (*v, 1.0)
            strengths.append(s.astype(np.float16))
            if "position" in r:
                positions.append(np.array(r["position"], dtype=np.float16))
            rank = np.empty(n, dtype=np.int16)
            rank[np.array(r["order"])] = np.arange(n)
            ranks.append(rank)
            row_start.append(row_start[-1] + n)
            sets = r.get("sets")
            kind.append(0 if sets is None else KINDS[r["type"]])
            played.append(r["played"])
            game.append(zlib.crc32(f"{source}:{r['file']}:{r['line']}".encode()))
            for cards in sets or []:
                set_cards.extend(cards)
                set_ptr.append(set_ptr[-1] + len(cards))
            set_start.append(len(set_ptr) - 1)
    assert not positions or len(positions) == len(kind), "position features in some rows only"
    np.savez(
        out,
        **({"pos": np.stack(positions)} if positions else {}),
        x=np.concatenate(xs),
        strength=np.concatenate(strengths),
        rank=np.concatenate(ranks),
        row_start=np.array(row_start, dtype=np.int64),
        kind=np.array(kind, dtype=np.int8),
        played=np.array(played, dtype=np.int32),
        game=np.array(game, dtype=np.int64),
        set_start=np.array(set_start, dtype=np.int64),
        set_ptr=np.array(set_ptr, dtype=np.int64),
        set_cards=np.array(set_cards, dtype=np.int16),
    )
    print(f"{out}: {len(kind)} rows ({sum(k == 0 for k in kind)} one-card), {row_start[-1]} cards")


if __name__ == "__main__":
    main()
