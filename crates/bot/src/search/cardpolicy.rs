//! The card policy: a small network scoring the cards of a one-card selection (`SelectCard` with
//! min = max = 1) for the search, in place of the rules' order by the select hint. The order
//! decides which cards the search tries (`Tune::card_width` of them) and which one the rules take
//! at the horizon. Its features (`card_features`): the card's data and effects (types, ranges and
//! categories, no card identity), where it is, its copies elsewhere, the rules' rank, the hint and
//! a little of the position. Trained by scripts/train_policy_played.py on the search's answers in
//! game records and bot-card-refs' exact values of every card.

use ygo_core::constants::*;
use ygo_core::duel::Duel;

use crate::heuristic::RULED;
use ygo_arbiter::messages::Msg;

const TYPES: [u32; 18] = [
    TYPE_MONSTER, TYPE_SPELL, TYPE_TRAP, TYPE_NORMAL, TYPE_EFFECT, TYPE_FUSION, TYPE_RITUAL, TYPE_SYNCHRO, TYPE_XYZ, TYPE_LINK, TYPE_PENDULUM, TYPE_TUNER,
    TYPE_FLIP, TYPE_QUICKPLAY, TYPE_CONTINUOUS, TYPE_EQUIP, TYPE_FIELD, TYPE_COUNTER,
];
const LOCATIONS: [u32; 8] = [LOCATION_DECK, LOCATION_HAND, LOCATION_MZONE, LOCATION_SZONE, LOCATION_GRAVE, LOCATION_REMOVED, LOCATION_EXTRA, LOCATION_OVERLAY];
/// (an effect's range, for ignition and quick effects)
const RANGES: [u32; 5] = [LOCATION_HAND, LOCATION_MZONE, LOCATION_SZONE | LOCATION_FZONE | LOCATION_PZONE, LOCATION_GRAVE, LOCATION_REMOVED];
/// (the phases by group, for the policies' features)
pub(super) const PHASES: [u32; 5] = [PHASE_DRAW | PHASE_STANDBY, PHASE_MAIN1, PHASE_BATTLE_START | PHASE_BATTLE_STEP | PHASE_DAMAGE | PHASE_DAMAGE_CAL | PHASE_BATTLE, PHASE_MAIN2, PHASE_END];
/// (the effects one activates, whose categories count)
const ACTION_TYPES: u32 = EFFECT_TYPE_ACTIVATE | EFFECT_TYPE_IGNITION | EFFECT_TYPE_QUICK_O | EFFECT_TYPE_QUICK_F | EFFECT_TYPE_TRIGGER_O | EFFECT_TYPE_TRIGGER_F | EFFECT_TYPE_FLIP;
const CATEGORIES: usize = 33;

/// The number of features of a card.
pub const CARD_FEATURES: usize = TYPES.len() + 7 + 5 + LOCATIONS.len() + 2 + 1 + 2 * RANGES.len() + 7 + CATEGORIES + 4 + 2 + RULED.len() + 2 + 1 + PHASES.len() + 6;

/// The cards to choose from of a card selection (several cards, one at a time, a sum, tributes)
/// and its player.
pub fn selection_cards(prompt: &Msg) -> Option<(&[ygo_arbiter::messages::Card], &u32)> {
    match prompt {
        Msg::SelectCard { cards, player, .. } | Msg::SelectSum { cards, player, .. } | Msg::SelectTribute { cards, player, .. } => Some((cards, player)),
        Msg::SelectUnselectCard { select_cards, player, .. } => Some((select_cards, player)),
        _ => None,
    }
}

/// Whether the card policy orders this selection.
pub fn card_policy_applies(prompt: &Msg) -> bool {
    matches!(prompt, Msg::SelectCard { min: 1, max: 1, cards, .. } if cards.len() >= 2)
}

/// The features of each card of the selection `prompt` (`card_policy_applies`; also of several cards, one at
/// a time, a sum or tributes: `selection_cards`), with the select hint `hint` and the rules' order
/// `rules` (the cards' indices, the preferred first).
pub fn card_features(d: &Duel, prompt: &Msg, hint: Option<u64>, rules: &[usize]) -> Vec<[f32; CARD_FEATURES]> {
    let Some((cards, player)) = selection_cards(prompt) else { return Vec::new() };
    let me = *player as usize;
    // (the selection's and the position's features, the same for every card)
    let mut shared = Vec::with_capacity(RULED.len() + 16);
    match hint.and_then(|h| RULED.iter().position(|r| *r == h)) {
        Some(i) => shared.extend((0..RULED.len()).map(|j| (i == j) as u32 as f32)),
        None => shared.extend(std::iter::repeat_n(0.0, RULED.len())),
    }
    shared.push(hint.is_some_and(|h| !RULED.contains(&h)) as u32 as f32);
    shared.push(hint.is_none() as u32 as f32);
    shared.push((d.infos.turn_player as usize == me) as u32 as f32);
    shared.extend(PHASES.iter().map(|p| (d.infos.phase as u32 & p != 0) as u32 as f32));
    let side = |p: usize| (&d.player[p], d.player[p].list_mzone.iter().take(5).filter(|c| c.is_some()).count() as f32);
    let ((mine, my_mons), (_, their_mons)) = (side(me), side(1 - me));
    shared.extend([
        cards.len() as f32 / 10.0,
        d.player[me].lp as f32 / 8000.0,
        d.player[1 - me].lp as f32 / 8000.0,
        mine.list_hand.len() as f32 / 10.0,
        my_mons / 5.0,
        their_mons / 5.0,
    ]);

    let code = |c: ygo_core::types::CardId| d.card(c).data.code;
    let copies = |list: &mut dyn Iterator<Item = ygo_core::types::CardId>, k: u32| list.filter(|&c| code(c) == k).count().min(3) as f32 / 3.0;
    let n = cards.len();
    let mut out = Vec::with_capacity(n);
    for (i, c) in cards.iter().enumerate() {
        let mut x = [0f32; CARD_FEATURES];
        let mut f = 0;
        let mut put = |v: f32| {
            x[f] = v;
            f += 1;
        };
        let id = (c.loc & LOCATION_OVERLAY == 0).then(|| d.get_field_card(c.con, c.loc, c.seq)).flatten();
        let data = id.map(|id| &d.card(id).data).or_else(|| crate::heuristic::card(c.code));
        // the card's data
        let ty = data.map_or(0, |c| c.type_);
        TYPES.iter().for_each(|t| put((ty & t != 0) as u32 as f32));
        let attribute = data.map_or(0, |c| c.attribute);
        (0..7).for_each(|b| put((attribute & (1 << b) != 0) as u32 as f32));
        let monster = ty & TYPE_MONSTER != 0;
        let level = data.filter(|_| monster).map_or(0, |c| c.level & 0xff);
        let stat = |v: i32| v.max(0) as f32 / 3000.0;
        put(level as f32 / 12.0);
        put(data.filter(|_| monster).map_or(0.0, |c| stat(c.attack)));
        put(data.filter(|_| monster && ty & TYPE_LINK == 0).map_or(0.0, |c| stat(c.defense)));
        let main_deck = monster && ty & (TYPE_FUSION | TYPE_SYNCHRO | TYPE_XYZ | TYPE_LINK) == 0;
        put((main_deck && (5..=6).contains(&level)) as u32 as f32);
        put((main_deck && level >= 7) as u32 as f32);
        // where it is
        let location = c.loc & !LOCATION_OVERLAY;
        LOCATIONS.iter().for_each(|l| put(if *l == LOCATION_OVERLAY { (c.loc & LOCATION_OVERLAY != 0) as u32 as f32 } else { (location == *l) as u32 as f32 }));
        put((c.con as usize == me) as u32 as f32);
        put((c.pos.unwrap_or(0) & POS_FACEUP != 0) as u32 as f32);
        // its effects (none known of an overlay card)
        let (mut activate, mut ignition, mut quick) = (0f32, [0f32; RANGES.len()], [0f32; RANGES.len()]);
        let (mut trigger_o, mut trigger_f, mut trigger_grave, mut flip, mut passive, mut limited, mut categories) = (0f32, 0f32, 0f32, 0f32, 0f32, 0f32, 0u64);
        if let Some(id) = id {
            for &(e, _) in &d.card(id).indexer {
                let fx = d.effect(e);
                let (t, range) = (fx.type_ as u32, fx.range as u32);
                if fx.deleted {
                    continue;
                }
                if t & ACTION_TYPES != 0 {
                    categories |= fx.category;
                    limited = limited.max((fx.count_limit_max > 0 || fx.count_code != 0) as u32 as f32);
                }
                if t & EFFECT_TYPE_ACTIVATE != 0 {
                    activate = 1.0;
                } else if t & EFFECT_TYPE_IGNITION != 0 {
                    RANGES.iter().zip(&mut ignition).for_each(|(r, v)| *v = v.max((range & r != 0) as u32 as f32));
                } else if t & (EFFECT_TYPE_QUICK_O | EFFECT_TYPE_QUICK_F) != 0 {
                    RANGES.iter().zip(&mut quick).for_each(|(r, v)| *v = v.max((range & r != 0) as u32 as f32));
                } else if t & EFFECT_TYPE_TRIGGER_O != 0 {
                    trigger_o = 1.0;
                    trigger_grave = trigger_grave.max((range & LOCATION_GRAVE != 0) as u32 as f32);
                } else if t & EFFECT_TYPE_TRIGGER_F != 0 {
                    trigger_f = 1.0;
                    trigger_grave = trigger_grave.max((range & LOCATION_GRAVE != 0) as u32 as f32);
                } else if t & EFFECT_TYPE_FLIP != 0 {
                    flip = 1.0;
                } else {
                    passive = (passive + 0.25).min(1.0);
                }
            }
        }
        put(activate);
        ignition.into_iter().for_each(&mut put);
        quick.into_iter().for_each(&mut put);
        [trigger_o, trigger_f, trigger_grave, flip, passive, limited].into_iter().for_each(&mut put);
        put(id.is_none() as u32 as f32);
        (0..CATEGORIES).for_each(|b| put((categories >> b & 1) as f32));
        // its copies with the selecting player (not itself)
        let k = data.map_or(0, |c| c.code);
        let field = mine.list_mzone.iter().chain(&mine.list_szone).flatten().copied();
        let copies_in = |list: &mut dyn Iterator<Item = ygo_core::types::CardId>| copies(&mut list.filter(|&o| Some(o) != id), k);
        put(copies_in(&mut mine.list_hand.iter().copied()));
        put(copies_in(&mut field.into_iter()));
        put(copies_in(&mut mine.list_grave.iter().copied()));
        put(copies_in(&mut mine.list_main.iter().copied()));
        // the rules' rank
        let rank = rules.iter().position(|&r| r == i).unwrap_or(n - 1);
        put(rank as f32 / (n - 1).max(1) as f32);
        put((rank == 0) as u32 as f32);
        for &v in &shared {
            put(v);
        }
        debug_assert_eq!(f, CARD_FEATURES);
        out.push(x);
    }
    out
}

/// The default policy (scripts/train_policy_played.py card --hidden 256 --ref-weight 0.25
/// --buckets: a network per select hint of at least 1% of the selections, 14, and one for the
/// rest): the search's answers in 11.6M one-card selections of the OpenBench records (tests 1-42,
/// `bot-card-refs --played`), and runs/data/card_refs/r3_indep.jsonl's references (every card
/// searched at 2000 nodes). Held out, the references (4739): the best card first 0.551 (the rules
/// 0.442; one network for all hints 0.534), in the first 3 0.885 (0.813; 0.873); regret of the best
/// of the first 3 178 LP (353; 201).
const DEFAULT_POLICY: &str = include_str!("../../models/card_policy_pl1hb_h256.json");

/// The default set policy (`set_policy`): scripts/train_policy_played.py set --hidden 128
/// --ref-weight 4 --epochs 10 --buckets (a network per select hint, 12, and one for the rest): the
/// search's answers in 634k decisions of several cards and sums of the OpenBench records, and
/// runs/data/set_refs/s2_indep.jsonl + s2_indep_sums.jsonl's references (every candidate searched
/// at 2000 nodes; tributes too). Held out, the references: the best set first / in the first 3 /
/// regret of the first and of the best of the first 3 (LP): several cards 0.560 / 0.889 / 747 /
/// 133 (one network for all hints, h256: 0.550 / 0.893 / 742 / 137), sums 0.615 / 0.962 / 724 / 65
/// (0.618 / 0.957 / 681 / 64). Not used for tributes.
const DEFAULT_SET_POLICY: &str = include_str!("../../models/set_policy_pl1hb_h128.json");

/// A network: score = w2 . relu(W1 x + b1) + b2 (the features' standardization folded into W1, b1).
#[derive(serde::Deserialize)]
struct Net {
    w1: Vec<Vec<f32>>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
    /// (w1 by feature: feature j's weights at w1t[j * hidden..][..hidden], made at load)
    #[serde(skip)]
    w1t: Vec<f32>,
}

/// A policy: a network (`Net`'s fields), or a network per bucket of select hints ("nets", and
/// "buckets": each hint's network by the features' hint one-hot, `HINT_FEATURES`). A set policy's
/// set of cards: its cards' scores, plus `size` per card and `finish` for none.
#[derive(serde::Deserialize)]
pub struct CardPolicy {
    features: usize,
    #[serde(flatten)]
    net: Option<Net>,
    #[serde(default)]
    nets: Vec<Net>,
    #[serde(default)]
    buckets: Vec<usize>,
    #[serde(default)]
    size: f32,
    #[serde(default)]
    finish: f32,
}

/// The most hidden units of a policy's network.
const MAX_HIDDEN: usize = 512;

/// The features' select hint one-hot (`RULED`'s hints, another hint, none): the first of the
/// selection's features (`card_features`' `shared`).
const HINT_FEATURES: std::ops::Range<usize> = {
    let start = CARD_FEATURES - (RULED.len() + 2 + 1 + PHASES.len() + 6);
    start..start + RULED.len() + 2
};

impl Net {
    /// The card's score: the hidden layer summed by feature, the zero features skipped (most are).
    fn score(&self, x: &[f32; CARD_FEATURES]) -> f32 {
        let n = self.b1.len();
        let mut h = [0f32; MAX_HIDDEN];
        let h = &mut h[..n];
        h.copy_from_slice(&self.b1);
        for (j, &v) in x.iter().enumerate() {
            if v != 0.0 {
                h.iter_mut().zip(&self.w1t[j * n..][..n]).for_each(|(h, w)| *h += v * w);
            }
        }
        self.b2 + h.iter().zip(&self.w2).map(|(h, v)| h.max(0.0) * v).sum::<f32>()
    }
}

/// Whether the set policy orders this selection's candidates (sets of cards: several cards, a
/// sum; tributes not, see DEFAULT_SET_POLICY).
pub fn set_policy_applies(prompt: &Msg) -> bool {
    matches!(prompt, Msg::SelectCard { min, max, .. } if (*min, *max) != (1, 1)) || matches!(prompt, Msg::SelectSum { .. })
}

/// The set policy in use (read once): $BOT_SET_POLICY's JSON file if set ("none": none), the
/// built-in DEFAULT_SET_POLICY otherwise.
pub fn set_policy() -> Option<&'static CardPolicy> {
    static P: std::sync::OnceLock<Option<CardPolicy>> = std::sync::OnceLock::new();
    P.get_or_init(|| CardPolicy::load("BOT_SET_POLICY", DEFAULT_SET_POLICY, "models/set_policy_pl1hb_h128.json")).as_ref()
}

/// The card policy in use (read once): $BOT_CARD_POLICY's JSON file if set ("none": none, the
/// rules' order), the built-in DEFAULT_POLICY otherwise.
pub fn card_policy() -> Option<&'static CardPolicy> {
    static P: std::sync::OnceLock<Option<CardPolicy>> = std::sync::OnceLock::new();
    P.get_or_init(|| CardPolicy::load("BOT_CARD_POLICY", DEFAULT_POLICY, "models/card_policy_pl1hb_h256.json")).as_ref()
}

impl CardPolicy {
    /// $`var`'s JSON file if set ("none": none), else the built-in `default` (from `path`).
    fn load(var: &str, default: &str, path: &str) -> Option<CardPolicy> {
        let (text, path) = match std::env::var(var).ok().filter(|p| !p.is_empty()) {
            Some(p) if p == "none" => return None,
            Some(p) => (std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{var} {p}: {e}")), p),
            None => (default.to_string(), path.to_string()),
        };
        let mut p: CardPolicy = serde_json::from_str(&text).unwrap_or_else(|e| panic!("card policy {path}: {e}"));
        assert_eq!(p.features, CARD_FEATURES, "card policy {path}: features");
        p.nets.extend(p.net.take());
        assert!(!p.nets.is_empty(), "card policy {path}: no network");
        assert!(p.buckets.is_empty() || p.buckets.len() == HINT_FEATURES.len(), "card policy {path}: buckets");
        assert!(p.buckets.iter().all(|&b| b < p.nets.len()), "card policy {path}: a bucket's network");
        for net in &mut p.nets {
            assert!(net.b1.len() <= MAX_HIDDEN && net.w1.len() == net.b1.len() && net.w2.len() == net.b1.len(), "card policy {path}: hidden units");
            net.w1t = (0..CARD_FEATURES).flat_map(|j| net.w1.iter().map(move |w| w[j])).collect();
        }
        Some(p)
    }

    /// The card's score, by its select hint's network.
    pub fn score(&self, x: &[f32; CARD_FEATURES]) -> f32 {
        let bucket = match self.buckets.as_slice() {
            [] => 0,
            buckets => x[HINT_FEATURES].iter().position(|&v| v != 0.0).map_or(0, |h| buckets[h]),
        };
        self.nets[bucket].score(x)
    }

    /// The cards' indices by score, the best first (ties: the rules' order `rules`).
    pub fn order(&self, d: &Duel, prompt: &Msg, hint: Option<u64>, rules: &[usize]) -> Vec<usize> {
        let scores: Vec<f32> = card_features(d, prompt, hint, rules).iter().map(|x| self.score(x)).collect();
        let mut order = rules.to_vec();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        order
    }

    /// The indices of `sets` (responses choosing cards of the selection `prompt`, `set_policy_applies`) by
    /// score, the best first (ties: as given).
    pub fn order_sets(&self, d: &Duel, prompt: &Msg, hint: Option<u64>, rules: &[usize], sets: &[ygo_arbiter::actions::Response]) -> Vec<usize> {
        let scores: Vec<f32> = card_features(d, prompt, hint, rules).iter().map(|x| self.score(x)).collect();
        let set_score: Vec<f32> = sets
            .iter()
            .map(|r| {
                let cards = r.indices.as_deref().unwrap_or(&[]);
                let sum: f32 = cards.iter().map(|&i| scores.get(i as usize).copied().unwrap_or(0.0)).sum();
                sum + self.size * cards.len() as f32 + if cards.is_empty() { self.finish } else { 0.0 }
            })
            .collect();
        let mut order: Vec<usize> = (0..sets.len()).collect();
        order.sort_by(|&a, &b| set_score[b].total_cmp(&set_score[a]));
        order
    }
}
