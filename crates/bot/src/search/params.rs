//! The search's parameters.

use ygo_arbiter::protocol::BotOption;

/// (values are in LP: the learned eval's by its LP anchor)
pub const WIN: f64 = 10_000_000.0;
/// (a safety bound only: the clock ends the iterations)
pub const MAX_DEPTH: i32 = 100;
/// (without a time control: a fixed depth)
pub const DEPTH_NO_CLOCK: i32 = 2;
/// (a card selection: the first choices only, below the root (of several cards: the first sets,
/// `card_sets`), and a one-card selection at the root; the root's width 3 -> 5 by SPSA run 1, see
/// FUTILITY_MARGIN)
pub const CARD_WIDTH: usize = 3;
pub const ROOT_CARD_WIDTH: usize = 10;
/// (the root's other decisions, `root_candidates`: at most this many choices of several cards,
/// tributes, sums, places, orders or counters, the subsets among the rules' first
/// ROOT_COMBO_CARDS cards or places; a sum's search for valid selections stops after SUM_STEPS;
/// SPRT at 20+0.2 H1, +11.5 +/- 9.2 at 2836 games, 2026-10-18. Tunable at the root
/// (`Tune::root_combo_*`); the sets of cards below the root and the sums keep these)
pub const ROOT_COMBO_WIDTH: usize = 5;
pub const ROOT_COMBO_CARDS: usize = 6;
/// (the root's, OpenBench SPSA tune 37)
pub const ROOT_COMBO_ROOT_CARDS: usize = 5;
pub const SUM_STEPS: usize = 20_000;

// time management
// (the tunable values (`Tune`): OpenBench SPSA tune 40 (30+0.3), https://ygobench.tsoj.page/tune/40/)
/// the search's budget per searched decision: (remaining - the reserve) / MOVES_TO_GO + the clock's mean gain
/// between two searches (measured: the increments of the decisions in between, hidden ones too,
/// less what they and the searched decision's own overhead took; before any, CLOCK_GAIN_PRIOR
/// searches' worth of one increment each)
pub const MOVES_TO_GO: f64 = 18.946800484596675;
pub const CLOCK_GAIN_PRIOR: f64 = 1.8728424038231624;
/// (the next iteration starts only if it is expected to end within the time budget: by this
/// iteration's time and the depth's node growth from the previous iteration, learned across
/// searches. The prior of that growth, its weight in iterations, and the most weight the observed
/// growths keep, so that the table follows the game)
pub const GROWTH_PRIOR: f64 = 1.587406384110851;
pub const GROWTH_PRIOR_WEIGHT: f64 = 3.85707622284202;
pub const GROWTH_MAX_WEIGHT: f64 = 210.1098684662689;
/// (move ordering by effort (`tt::effort_order`): a move's earlier searches count this much more
/// per new search; the slope of log2 nodes per ply while the depths have hardly differed (the
/// nodes' growth per iteration, GROWTH_PRIOR); the depths' variance from which the fitted slope
/// counts; the fitted slope's maximum)
pub const EFFORT_DECAY: f64 = 0.969064330733779;
pub const EFFORT_PRIOR_SLOPE: f64 = 0.6834240374892501;
pub const EFFORT_MIN_DEPTH_VARIANCE: f64 = 1.0275552954433465;
pub const EFFORT_MAX_SLOPE: f64 = 4.252120947355983;
/// (the hard deadline: max(budget, min(HARD_FACTOR * budget, HARD_SHARE * the clock)), but at most
/// HARD_MAX_SHARE of the clock and at least TIME_BUFFER before it runs out; an iteration it
/// interrupts is dropped, and without a completed one the rules' first choice is played)
pub const HARD_FACTOR: f64 = 3.0921346873495783;
pub const HARD_SHARE: f64 = 0.25147808592573156;
pub const HARD_MAX_SHARE: f64 = 0.4980217784671793;
pub const TIME_BUFFER: f64 = 0.05;
/// (the budget's scale after each iteration, Reckless's: max(TM_NODES_MIN, TM_NODES_BASE -
/// TM_NODES_PER_FRACTION * the best move's share of the root's nodes) times max(TM_STABILITY_MIN,
/// TM_STABILITY_BASE - TM_STABILITY_PER_ITERATION * the iterations it has stayed the best))
pub const TM_NODES_BASE: f64 = 3.260400532421144;
pub const TM_NODES_PER_FRACTION: f64 = 2.646146923626556;
pub const TM_NODES_MIN: f64 = 0.5485327759527682;
pub const TM_STABILITY_BASE: f64 = 1.2603090661211604;
pub const TM_STABILITY_PER_ITERATION: f64 = 0.04567153052119374;
pub const TM_STABILITY_MIN: f64 = 0.7209183432629163;
/// (times this: the scale's mean on the bench's searches was 1.8 without it, 1 with it)
pub const TM_SCALE_NORM: f64 = 0.556;

/// The hard limit's seconds for a decision with `budget` seconds and `remaining` on the clock.
pub fn hard_limit(budget: f64, remaining: f64, tune: &Tune) -> f64 {
    let hard = budget.max((tune.hard_factor * budget).min(tune.hard_share * remaining));
    hard.min(tune.hard_max_share * remaining).min(remaining - TIME_BUFFER).max(0.0)
}

/// (prompts answered by the rules between two plies)
pub const MAX_AUTO_STEPS: usize = 300;
pub const TT_BITS: u32 = 16;
pub const HIST_BITS: u32 = 14;
/// (the history table's decay per decision; a cutoff's bonus is depth^HIST_EXPONENT, the moves
/// tried before it share HIST_MALUS times that as a penalty)
pub const HIST_DECAY: f64 = 0.45403175392774237;
pub const HIST_EXPONENT: f64 = 1.7625161239363285;
pub const HIST_MALUS: f64 = 0.9017312684534254;

/// (the null window's width, 1 LP: the smallest step of a value)
pub const NULL_WINDOW: f64 = 1.0;
/// (late move reductions by LMR_REDUCTION plies at every depth (before 2026-11-05 from depth 2 on),
/// for the moves after the first LMR_MIN_MOVE_COUNTER, with a null window: SPRT H1 +19.1 +/- 14.9 at 1204 games, 2026-10-13; the
/// null window +11.1 +/- 8.8 at 3074 games at 1000 nodes, 2026-10-16. Depths are fractional)
pub const LMR_MIN_MOVE_COUNTER: usize = 2;
pub const LMR_REDUCTION: f64 = 1.1926895645828277;
/// (futility pruning up to this depth, margin FUTILITY_MARGIN + FUTILITY_MARGIN_PER_PLY * depth:
/// 5 + 2 * depth points of the mover2 eval (1 point = 116.68 LP), chosen for +2 plies at 3000
/// nodes (mean depth 9.65 -> 12.37); SPRT vs lmr,predict H1, +19.4 +/- 13.5 at 1364 games. The
/// measured 99th percentile of alpha minus the static eval over the later moves that raised
/// alpha was 49, 52, 55, 72 points at depth 1-4: a margin about ten times larger (SPRT stopped
/// near zero). Then SPSA run 1 (bot-spsa, 1000 nodes vs a 2000-node reference, 3000
/// iterations; validation loss 538 -> ~500): margins 583.4 -> 546.6 and 233.4 -> 228.1 LP, root
/// card width 3 -> 5; SPRT at 20+0.2 H1, +17.8 +/- 12.8 at 1484 games, 2026-10-18). The
/// search's tunable values (`Tune`) since then: OpenBench SPSA tune 37 (10000 iterations,
/// NpsAdjustedN=5000), https://ygobench.tsoj.page/tune/37/
pub const FUTILITY_MAX_DEPTH: f64 = 7.906924980710437;
pub const FUTILITY_MARGIN: f64 = 479.60765411023635;
pub const FUTILITY_MARGIN_PER_PLY: f64 = 248.40830188790756;

// The search features that failed their SPRTs and their parameters were removed on 2026-10-18
// (pvs, rfp, rfpall, conthist, qsearch, narrowext, killers, nullmove, online, lmrlog, resample,
// deckpick, passrisk, and searching the decisions inside a move: unselect, tribute, multicard,
// sum, position, place): see TODO.md and the git history before that. Since 2026-10-19 untested
// and failed features are branches (on there), not flags: futility-reductions, inner-decisions,
// pvext-open-window, pv-half-ply, pv-move-half-ply, lmr-linear.

/// Declares `Tune`: per parameter its type, default, how a value set at run time is bounded (a
/// count rounds to the nearest integer; depths are fractional) and its range as a bot option.
macro_rules! tunable {
    ($($name:ident: $ty:ty = $default:expr, $bound:expr, $range:expr;)*) => {
        /// The search parameters that can be set at run time (for tuning: `bot-spsa`, or OpenBench
        /// SPSA by bot options): by default the constants above; $BOT_TUNE as "name=value,..."
        /// overrides some (read once).
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct Tune {
            $(pub $name: $ty,)*
        }

        impl Default for Tune {
            fn default() -> Self {
                Tune { $($name: $default,)* }
            }
        }

        impl Tune {
            /// The parameters' names, in a fixed order.
            pub const NAMES: &[&str] = &[$(stringify!($name),)*];

            /// The parameter `name`'s value (as a number).
            pub fn get(&self, name: &str) -> Option<f64> {
                match name {
                    $(stringify!($name) => Some(self.$name as f64),)*
                    _ => None,
                }
            }

            /// Sets the parameter `name`; false for an unknown name.
            pub fn set(&mut self, name: &str, value: f64) -> bool {
                match name {
                    $(stringify!($name) => {
                        let bound: fn(f64) -> $ty = $bound;
                        self.$name = bound(value)
                    })*
                    _ => return false,
                }
                true
            }

            /// The parameters as bot options (PROTOCOL.md), these values the defaults.
            pub fn options(&self) -> Vec<BotOption> {
                vec![$(<$ty as TuneValue>::option(stringify!($name), self.$name, $range),)*]
            }
        }
    };
}

/// A parameter's type as a bot option: a count is a `spin`, a number a `float`.
trait TuneValue: Sized {
    fn option(name: &str, default: Self, range: (f64, f64)) -> BotOption;
}

impl TuneValue for usize {
    fn option(name: &str, default: usize, (min, max): (f64, f64)) -> BotOption {
        BotOption::Spin { name: name.into(), default: default as i64, min: min as i64, max: max as i64 }
    }
}

impl TuneValue for f64 {
    fn option(name: &str, default: f64, (min, max): (f64, f64)) -> BotOption {
        BotOption::Float { name: name.into(), default, min, max }
    }
}

/// (a count: the nearest non-negative integer)
fn count(value: f64) -> usize {
    value.round().max(0.0) as usize
}

tunable! {
    card_width: usize = CARD_WIDTH, |v| count(v).max(1), (1.0, 20.0);
    root_card_width: usize = ROOT_CARD_WIDTH, |v| count(v).max(1), (1.0, 40.0);
    root_combo_width: usize = ROOT_COMBO_WIDTH, |v| count(v).max(1), (1.0, 40.0);
    root_combo_cards: usize = ROOT_COMBO_ROOT_CARDS, |v| count(v).max(1), (1.0, 20.0);
    lmr_min_move_counter: usize = LMR_MIN_MOVE_COUNTER, count, (0.0, 20.0);
    lmr_reduction: f64 = LMR_REDUCTION, |v| v.max(0.0), (0.0, 4.0);
    futility_max_depth: f64 = FUTILITY_MAX_DEPTH, |v| v, (0.0, 30.0);
    futility_margin: f64 = FUTILITY_MARGIN, |v| v, (0.0, 20_000.0);
    futility_margin_per_ply: f64 = FUTILITY_MARGIN_PER_PLY, |v| v, (0.0, 10_000.0);
    hist_decay: f64 = HIST_DECAY, |v| v.clamp(0.0, 1.0), (0.0, 1.0);
    hist_exponent: f64 = HIST_EXPONENT, |v| v, (0.0, 4.0);
    hist_malus: f64 = HIST_MALUS, |v| v.max(0.0), (0.0, 4.0);
    effort_decay: f64 = EFFORT_DECAY, |v| v.clamp(0.0, 1.0), (0.0, 1.0);
    effort_prior_slope: f64 = EFFORT_PRIOR_SLOPE, |v| v.max(0.0), (0.0, 8.0);
    effort_min_depth_variance: f64 = EFFORT_MIN_DEPTH_VARIANCE, |v| v.max(0.0), (0.0, 100.0);
    effort_max_slope: f64 = EFFORT_MAX_SLOPE, |v| v.max(0.0), (0.0, 16.0);
    moves_to_go: f64 = MOVES_TO_GO, |v| v.max(1.0), (1.0, 200.0);
    clock_gain_prior: f64 = CLOCK_GAIN_PRIOR, |v| v.max(0.0), (0.0, 100.0);
    hard_factor: f64 = HARD_FACTOR, |v| v.max(1.0), (1.0, 20.0);
    hard_share: f64 = HARD_SHARE, |v| v.clamp(0.0, 1.0), (0.0, 1.0);
    hard_max_share: f64 = HARD_MAX_SHARE, |v| v.clamp(0.0, 1.0), (0.0, 1.0);
    growth_prior: f64 = GROWTH_PRIOR, |v| v.max(1.0), (1.0, 10.0);
    growth_prior_weight: f64 = GROWTH_PRIOR_WEIGHT, |v| v.max(0.01), (0.01, 100.0);
    growth_max_weight: f64 = GROWTH_MAX_WEIGHT, |v| v.max(1.0), (1.0, 10_000.0);
    tm_nodes_base: f64 = TM_NODES_BASE, |v| v, (0.0, 10.0);
    tm_nodes_per_fraction: f64 = TM_NODES_PER_FRACTION, |v| v, (0.0, 10.0);
    tm_nodes_min: f64 = TM_NODES_MIN, |v| v.max(0.0), (0.0, 10.0);
    tm_stability_base: f64 = TM_STABILITY_BASE, |v| v, (0.0, 10.0);
    tm_stability_per_iteration: f64 = TM_STABILITY_PER_ITERATION, |v| v, (0.0, 1.0);
    tm_stability_min: f64 = TM_STABILITY_MIN, |v| v.max(0.0), (0.0, 10.0);
}

impl Tune {
    /// The defaults with "name=value,..." applied.
    pub fn parse(list: &str) -> Result<Tune, String> {
        let mut t = Tune::default();
        for item in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (name, value) = item.split_once('=').ok_or_else(|| format!("expected name=value: {item}"))?;
            let v: f64 = value.trim().parse().map_err(|_| format!("bad value: {item}"))?;
            if !t.set(name.trim(), v) {
                return Err(format!("unknown parameter {name}"));
            }
        }
        Ok(t)
    }

    /// `Tune::from_env` with the bot options' `values` (by name; the others are ignored) applied.
    pub fn from_options(values: &serde_json::Map<String, serde_json::Value>) -> Tune {
        let mut t = Tune::from_env();
        for (name, value) in values {
            if let Some(v) = value.as_f64() {
                t.set(name, v);
            }
        }
        t
    }

    /// "name=value,..." of all the parameters.
    pub fn to_list(&self) -> String {
        Tune::NAMES.iter().map(|n| format!("{n}={}", self.get(n).unwrap())).collect::<Vec<_>>().join(",")
    }

    /// The defaults with $BOT_TUNE applied (read once).
    pub fn from_env() -> Tune {
        static T: std::sync::OnceLock<Tune> = std::sync::OnceLock::new();
        *T.get_or_init(|| match std::env::var("BOT_TUNE") {
            Ok(s) => Tune::parse(&s).unwrap_or_else(|e| panic!("BOT_TUNE: {e}")),
            Err(_) => Tune::default(),
        })
    }
}
