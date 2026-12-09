//! Training data for the card policy (`search::cardpolicy`): from games' records, one-card
//! selections (`cardpolicy::card_policy_applies`) of the search's player, each with a reference value of
//! every card: the depth a search of REF nodes completes, then every card searched with the full
//! window to it (as bot-spsa's references), on the true duel.
//!
//!   bot-card-refs OUT.jsonl --games FILE [--games FILE ...] [--independent] [--positions N]
//!       [--per-game N] [--ref-nodes N] [--jobs N] [--seed N]
//!
//! FILE: bot-datagen's OUT.games.jsonl or ygo-arbiter's records; the games shuffled, up to
//! --per-game selections of each at random. A row: {"file", "line", "k": the decision's index,
//! "hint", "player", "values": each card's (LP, for the selecting player), "rules": the rules'
//! order, "depth", "features": each card's `cardpolicy::card_features`}.
//!
//!   bot-card-refs OUT.jsonl --games FILE [...] --decisions [--independent] [options as above]
//!
//! The decisions the search leaves to the rules below the root (not `is_searched`), or a set
//! policy orders (a card selection of several cards, a sum), with more than one of `root_candidates`, each with every
//! candidate's reference value as above and the rules' answer: {"file", "line", "k", "type",
//! "count": the game's decisions of that type, "player", "values", "rules": the rules' answer's
//! index (added as a candidate if missing), "depth"}; --per-game of each type. How often and by
//! how much searching them would change the rules' answers. A card selection's rows (several
//! cards, one at a time, a sum, tributes) also have "hint", "order": the rules' order of its
//! cards, "features": each card's `cardpolicy::card_features`, and "sets": each candidate's cards
//! (finishing: none), the data of a policy for these. A zone selection's rows (every zone the
//! candidates if one is chosen) have "hint", "features": each zone's
//! `placepolicy::place_features` (`available_places`' order), and "sets": each candidate's zones.
//! --types T,T: only these types (as "type"). --independent: each candidate's value in a search of
//! its own (`exact_values`).
//!
//!   bot-card-refs OUT.jsonl --games FILE [...] --played [--positions N]
//!
//! No search: every decision of the games that the card policy or the set policy orders, with the
//! answer the game's player gave (in the records of bot games: the search's choice). A row:
//! {"file", "line", "k", "type", "player", "hint", "order": the rules' order of the cards,
//! "features": each card's `cardpolicy::card_features`, "position":
//! `cardpolicy::position_features`, "played": the answer's index (a one-card selection: the card's;
//! several cards, a sum: in "sets", each root candidate's cards, the answer's added if missing),
//! "strengths": each card's in the default eval's card term (`LearnedEval::card_strength`, null
//! without)}.
//!
//!   bot-card-refs OUT.jsonl --annotate ROWS.jsonl [--jobs N]
//!
//! ROWS's card selection rows (of this tool) with "strengths" and "position" added as above (each
//! position replayed from its game); a row whose position differs (its features not this build's)
//! is left out and counted.

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use ygo_core::constants::HINT_SELECTMSG;
use ygo_core::duel::Duel;
use ygo_arbiter::actions::encode;
use bot::datarow::GameData;
use ygo_arbiter::game::{GameRecord, init, run_until_prompt};
use bot::heuristic::Heuristic;
use ygo_arbiter::messages::Msg;
use ygo_arbiter::observe::to_core_response;
use ygo_arbiter::pyrandom::PyRandom;
use bot::search::cardpolicy::{card_features, card_policy_applies, position_features, selection_cards, set_policy_applies};
use ygo_arbiter::actions::Response;
use ygo_arbiter::actions::available_places;
use bot::search::movegen::{is_searched, root_candidates};
use bot::search::placepolicy::place_features;
use bot::search::evaluate::LearnedEval;
use bot::search::{AlphaBeta, SearchParams, Tune, candidates};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// (every card searched, as bot-spsa's references)
const REF_ROOT_WIDTH: usize = 64;
const REF_EXACT_NODES_FACTOR: u64 = 50;

struct Args {
    out: PathBuf,
    games: Vec<PathBuf>,
    annotate: Option<PathBuf>,
    positions: usize,
    per_game: usize,
    ref_nodes: u64,
    jobs: usize,
    seed: u64,
    decisions: bool,
    types: Option<Vec<String>>,
    independent: bool,
    played: bool,
}

fn usage(msg: &str) -> ! {
    eprintln!("bot-card-refs: {msg}");
    eprintln!("usage: bot-card-refs OUT.jsonl --games FILE [...] (see the source's doc comment for the options)");
    std::process::exit(2)
}

fn parse_args() -> Args {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(out) = argv.first().filter(|a| !a.starts_with("--")) else { usage("OUT.jsonl first") };
    let mut a = Args {
        out: out.into(),
        games: vec![],
        annotate: None,
        positions: 20000,
        per_game: 2,
        ref_nodes: 2000,
        jobs: std::thread::available_parallelism().map_or(4, |n| n.get()),
        seed: 1,
        decisions: false,
        types: None,
        independent: false,
        played: false,
    };
    let mut i = 1;
    while i < argv.len() {
        let k = argv[i].as_str();
        if let Some(flag) = match k {
            "--decisions" => Some(&mut a.decisions),
            "--independent" => Some(&mut a.independent),
            "--played" => Some(&mut a.played),
            _ => None,
        } {
            *flag = true;
            i += 1;
            continue;
        }
        let v = argv.get(i + 1).cloned().unwrap_or_else(|| usage(&format!("{k} needs a value")));
        let num = |s: &str| -> f64 { s.parse().unwrap_or_else(|_| usage(&format!("bad {k}: {s}"))) };
        match k {
            "--games" => a.games.push(v.into()),
            "--annotate" => a.annotate = Some(v.into()),
            "--positions" => a.positions = num(&v) as usize,
            "--per-game" => a.per_game = num(&v) as usize,
            "--ref-nodes" => a.ref_nodes = num(&v) as u64,
            "--jobs" => a.jobs = num(&v) as usize,
            "--seed" => a.seed = num(&v) as u64,
            "--types" => a.types = Some(v.split(',').map(str::to_string).collect()),
            _ => usage(&format!("unknown option {k}")),
        }
        i += 2;
    }
    if a.games.is_empty() && a.annotate.is_none() {
        usage("--games is required");
    }
    a
}

/// A game of a file: its record, and whether its responses are the players' views (records).
fn parse_game(line: &str) -> Option<(GameRecord, bool)> {
    if let Ok(g) = serde_json::from_str::<GameData>(line) {
        return Some((g.record, g.viewer_responses));
    }
    serde_json::from_str::<GameRecord>(line).ok().map(|r| (r, true))
}

/// Replays the game, calling `at` at each prompt with its index, the prompt, the select hint its
/// player got before it, and the duel; `at` returns whether to go on.
fn replay(record: &GameRecord, viewer: bool, mut at: impl FnMut(usize, &Msg, Option<u64>, &Duel) -> bool) -> Option<()> {
    let mut duel = record.setup(None).ok()?;
    duel.ocg_start_duel();
    let mut prompt: Option<Msg> = None;
    let mut hints: [Option<u64>; 2] = [None, None];
    for (i, entry) in record.responses.iter().enumerate() {
        let step = run_until_prompt(&mut duel, prompt.as_ref()).ok()?;
        for m in &step.messages {
            if let Msg::Hint { hint_type, player, data } = m
                && *hint_type == HINT_SELECTMSG
                && *player < 2
            {
                hints[*player as usize] = Some(*data);
            }
        }
        let p = step.prompt?;
        let hint = p.player().and_then(|q| hints.get_mut(q as usize)).and_then(|h| h.take());
        if !at(i, &p, hint, &duel) {
            return Some(());
        }
        let core = if viewer { to_core_response(&p, entry.player, &entry.response).ok()? } else { entry.response.clone() };
        duel.ocg_set_response(&encode(&p, &core).ok()?);
        prompt = Some(p);
    }
    Some(())
}

fn search(duel: &Duel, prompt: &Msg, moves: &[Response], hint: Option<u64>, nodes: u64, depth: Option<i32>, exact_root: bool) -> (Vec<Option<f64>>, i32) {
    let mut ab = AlphaBeta::default();
    ab.tune = Tune { root_card_width: REF_ROOT_WIDTH, ..Tune::default() };
    ab.prepare();
    let params = SearchParams { budget: None, elapsed: 0.0, clock_remaining: 1000.0, hint, seeds: [1, 2], max_nodes: Some(nodes), depth, exact_root };
    let (_, done) = ab.search(duel, prompt, moves, &params);
    (std::mem::take(&mut ab.last_root_values), done)
}

/// Every move's value searched with the full window to `depth`: in one search, or with
/// `independent` each in a search of its own (fresh tables: a move searched first in a shared
/// search ends up with another value than the same move later, where the moves' choice does not
/// matter, by the tables' state).
fn exact_values(duel: &Duel, prompt: &Msg, moves: &[Response], hint: Option<u64>, ref_nodes: u64, depth: i32, independent: bool) -> Option<Vec<f64>> {
    let exact = |ms: &[Response]| search(duel, prompt, ms, hint, REF_EXACT_NODES_FACTOR * ref_nodes, Some(depth.max(1)), true).0;
    if independent {
        moves.iter().map(|m| exact(std::slice::from_ref(m)).into_iter().next().flatten()).collect()
    } else {
        exact(moves).into_iter().collect()
    }
}

/// Whether the rules answer `m` below the root (`--decisions`), or a set policy orders it (several
/// cards, a sum), and its moves at the root with the rules' answer's index.
fn rules_decision(m: &Msg, hint: Option<u64>) -> Option<(Vec<Response>, usize)> {
    if is_searched(m) && !matches!(m, Msg::SelectCard { min, max, .. } if (*min, *max) != (1, 1)) && !matches!(m, Msg::SelectSum { .. }) {
        return None;
    }
    let player = m.player()?;
    let mut rules = Heuristic::new(1, player);
    rules.hint = hint;
    let mut moves = match m {
        // (one zone: every zone, for the place policy)
        Msg::SelectPlace { player, count: 1, flag } | Msg::SelectDisfield { player, count: 1, flag } => {
            available_places(*player, *flag).into_iter().map(|z| Response { places: Some(vec![z]), ..Response::default() }).collect()
        }
        _ => root_candidates(m, &rules, None, &Tune::from_env()),
    };
    let answer = rules.respond_to(m, None).ok()?;
    let at = match moves.iter().position(|r| *r == answer) {
        Some(i) => i,
        None => {
            moves.insert(0, answer);
            0
        }
    };
    (moves.len() > 1).then_some((moves, at))
}

/// The rows of a game (`--decisions`): up to `per_game` of each type of the decisions the rules
/// answer below the root, at random ("count": the game's decisions of that type).
fn decision_rows(file: &str, line: usize, text: &str, a: &Args) -> Vec<String> {
    let Some((record, viewer)) = parse_game(text) else { return Vec::new() };
    let mut by_type: std::collections::BTreeMap<&'static str, Vec<usize>> = Default::default();
    let wanted = |p: &Msg| a.types.as_ref().is_none_or(|t| t.iter().any(|t| t == p.name()));
    replay(&record, viewer, |i, p, hint, _| {
        if wanted(p) && rules_decision(p, hint).is_some() {
            by_type.entry(p.name()).or_default().push(i);
        }
        true
    });
    let mut rng = PyRandom::new((a.seed as i128) << 32 | line as i128);
    let mut eligible = Vec::new();
    for ks in by_type.values_mut() {
        let count = ks.len();
        rng.shuffle(ks);
        eligible.extend(ks.iter().take(a.per_game).map(|&k| (k, count)));
    }
    let mut rows = Vec::new();
    for (k, count) in eligible {
        let mut found = None;
        replay(&record, viewer, |i, p, hint, duel| {
            if i == k {
                found = Some((duel.clone(), p.clone(), hint));
            }
            i < k
        });
        let Some((duel, prompt, hint)) = found else { continue };
        let Some((moves, at)) = rules_decision(&prompt, hint) else { continue };
        let (_, depth) = search(&duel, &prompt, &moves, hint, a.ref_nodes, None, false);
        let Some(values) = exact_values(&duel, &prompt, &moves, hint, a.ref_nodes, depth, a.independent) else { continue };
        let player = prompt.player();
        let mut row = json!({"file": file, "line": line, "k": k, "type": prompt.name(), "count": count, "player": player, "values": values, "rules": at, "depth": depth});
        if let Some((cards, &p)) = selection_cards(&prompt) {
            let mut rules_player = Heuristic::new(1, p);
            rules_player.hint = hint;
            let order = rules_player.card_order(cards);
            let features: Vec<Vec<f32>> = card_features(&duel, &prompt, hint, &order).iter().map(|x| x.to_vec()).collect();
            let sets: Vec<Vec<i64>> = moves.iter().map(|m| m.indices.clone().or(m.index.map(|i| vec![i])).unwrap_or_default()).collect();
            row["hint"] = json!(hint);
            row["order"] = json!(order);
            row["features"] = json!(features);
            row["position"] = json!(position_features(&duel, &prompt).to_vec());
            row["sets"] = json!(sets);
        }
        if let Msg::SelectPlace { player, flag, .. } | Msg::SelectDisfield { player, flag, .. } = &prompt {
            let places = available_places(*player, *flag);
            let features: Vec<Vec<f32>> = place_features(&duel, &prompt, hint).iter().map(|x| x.to_vec()).collect();
            let sets: Vec<Vec<usize>> = moves.iter().map(|m| m.places.iter().flatten().filter_map(|z| places.iter().position(|p| p == z)).collect()).collect();
            row["hint"] = json!(hint);
            row["features"] = json!(features);
            row["sets"] = json!(sets);
        }
        rows.push(row.to_string());
    }
    rows
}

/// The rows of a game (`--played`): every decision the card policy or the set policy orders, with
/// the player's answer.
fn played_rows(file: &str, line: usize, text: &str) -> Vec<String> {
    let Some((record, viewer)) = parse_game(text) else { return Vec::new() };
    let mut rows = Vec::new();
    replay(&record, viewer, |i, p, hint, duel| {
        let (one, sets) = (card_policy_applies(p), set_policy_applies(p));
        let Some((cards, &player)) = selection_cards(p).filter(|_| one || sets) else { return true };
        let entry = &record.responses[i];
        let Some(answer) = (if viewer { to_core_response(p, entry.player, &entry.response).ok() } else { Some(entry.response.clone()) }) else { return false };
        let chosen = |r: &Response| -> Vec<i64> {
            let mut c = r.indices.clone().or(r.index.map(|i| vec![i])).unwrap_or_default();
            c.sort_unstable();
            c
        };
        let mut rules = Heuristic::new(1, player);
        rules.hint = hint;
        let order = rules.card_order(cards);
        let mut row = json!({"file": file, "line": line, "k": i, "type": p.name(), "player": player, "hint": hint, "order": order});
        if one {
            let [c] = chosen(&answer)[..] else { return true };
            row["played"] = json!(c);
        } else {
            let mut sets: Vec<Vec<i64>> = root_candidates(p, &rules, None, &Tune::default()).iter().map(chosen).collect();
            let played = chosen(&answer);
            let at = sets.iter().position(|s| *s == played).unwrap_or_else(|| {
                sets.push(played);
                sets.len() - 1
            });
            if sets.len() < 2 {
                return true;
            }
            row["sets"] = json!(sets);
            row["played"] = json!(at);
        }
        let features: Vec<Vec<f32>> = card_features(duel, p, hint, &order).iter().map(|x| x.to_vec()).collect();
        row["features"] = json!(features);
        row["position"] = json!(position_features(duel, p).to_vec());
        let eval = LearnedEval::from_env();
        let strengths: Vec<Option<[f64; 3]>> = cards.iter().map(|c| eval.card_strength(c.code)).collect();
        row["strengths"] = json!(strengths);
        rows.push(row.to_string());
        true
    });
    rows
}

/// The rows of a game: up to `per_game` of its selections at random.
fn game_rows(file: &str, line: usize, text: &str, a: &Args) -> Vec<String> {
    if a.played {
        return played_rows(file, line, text);
    }
    if a.decisions {
        return decision_rows(file, line, text, a);
    }
    let Some((record, viewer)) = parse_game(text) else { return Vec::new() };
    let mut eligible = Vec::new();
    replay(&record, viewer, |i, p, _, _| {
        if card_policy_applies(p) {
            eligible.push(i);
        }
        true
    });
    let mut rng = PyRandom::new((a.seed as i128) << 32 | line as i128);
    rng.shuffle(&mut eligible);
    eligible.truncate(a.per_game);
    let mut rows = Vec::new();
    for k in eligible {
        let mut found = None;
        replay(&record, viewer, |i, p, hint, duel| {
            if i == k {
                found = Some((duel.clone(), p.clone(), hint));
            }
            i < k
        });
        let Some((duel, prompt, hint)) = found else { continue };
        let Msg::SelectCard { cards, player, .. } = &prompt else { continue };
        let mut rules_player = Heuristic::new(1, *player);
        rules_player.hint = hint;
        let rules = rules_player.card_order(cards);
        let moves = candidates(&prompt);
        let (_, depth) = search(&duel, &prompt, &moves, hint, a.ref_nodes, None, false);
        let Some(values) = exact_values(&duel, &prompt, &moves, hint, a.ref_nodes, depth, a.independent) else { continue };
        let features: Vec<Vec<f32>> = card_features(&duel, &prompt, hint, &rules).iter().map(|x| x.to_vec()).collect();
        rows.push(
            json!({"file": file, "line": line, "k": k, "hint": hint, "player": player, "values": values, "rules": rules, "depth": depth, "features": features, "position": position_features(&duel, &prompt).to_vec()})
                .to_string(),
        );
    }
    rows
}

/// `--annotate`: ROWS's rows with "strengths" and "position", in ROWS's order (rows whose position
/// differs left out).
fn annotate(a: &Args, path: &std::path::Path) {
    let rows: Vec<serde_json::Value> = std::io::BufReader::new(std::fs::File::open(path).unwrap_or_else(|e| usage(&format!("{}: {e}", path.display()))))
        .lines()
        .map(|l| serde_json::from_str(&l.unwrap()).expect("a row"))
        .collect();
    let mut by_game: std::collections::BTreeMap<(String, usize), Vec<usize>> = Default::default();
    for (i, r) in rows.iter().enumerate() {
        by_game.entry((r["file"].as_str().unwrap_or_default().to_string(), r["line"].as_u64().unwrap_or(0) as usize)).or_default().push(i);
    }
    let mut texts: std::collections::HashMap<(String, usize), String> = Default::default();
    for f in by_game.keys().map(|(f, _)| f.clone()).collect::<std::collections::BTreeSet<_>>() {
        let file = std::fs::File::open(&f).unwrap_or_else(|e| usage(&format!("{f}: {e}")));
        for (i, l) in std::io::BufReader::new(file).lines().enumerate() {
            if by_game.contains_key(&(f.clone(), i)) {
                texts.insert((f.clone(), i), l.unwrap());
            }
        }
    }
    let games: Vec<_> = by_game.into_iter().collect();
    let next = AtomicUsize::new(0);
    let new: Mutex<Vec<Option<serde_json::Value>>> = Mutex::new(vec![None; rows.len()]);
    let eval = LearnedEval::from_env();
    std::thread::scope(|s| {
        for _ in 0..a.jobs {
            s.spawn(|| {
                while let Some((key, idx)) = games.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Some((record, viewer)) = texts.get(key).and_then(|t| parse_game(t)) else { continue };
                    let k_of = |i: usize| rows[i]["k"].as_u64().unwrap_or(u64::MAX) as usize;
                    let last = idx.iter().map(|&i| k_of(i)).max().unwrap_or(0);
                    let mut done = Vec::new();
                    replay(&record, viewer, |k, p, _, duel| {
                        for &i in idx.iter().filter(|&&i| k_of(i) == k) {
                            let row = &rows[i];
                            let Some((cards, _)) = selection_cards(p) else { continue };
                            let order_key = if row.get("order").is_some() { "order" } else { "rules" };
                            let order: Vec<usize> = row[order_key].as_array().map_or(Vec::new(), |o| o.iter().filter_map(|v| v.as_u64().map(|v| v as usize)).collect());
                            let old = row["features"].as_array().map_or(&[][..], |v| v.as_slice());
                            let features = card_features(duel, p, row["hint"].as_u64(), &order);
                            let same = features.len() == old.len()
                                && features.iter().zip(old).all(|(n, o)| o.as_array().is_some_and(|o| o.len() == n.len() && o.iter().zip(n).all(|(a, b)| a.as_f64().is_some_and(|a| (a - *b as f64).abs() < 1e-5))));
                            if same {
                                let mut r = row.clone();
                                r["strengths"] = json!(cards.iter().map(|c| eval.card_strength(c.code)).collect::<Vec<_>>());
                                r["position"] = json!(position_features(duel, p).to_vec());
                                done.push((i, r));
                            }
                        }
                        k < last
                    });
                    let mut new = new.lock().unwrap();
                    done.into_iter().for_each(|(i, r)| new[i] = Some(r));
                }
            });
        }
    });
    let new = new.into_inner().unwrap();
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a.out).unwrap_or_else(|e| usage(&format!("{}: {e}", a.out.display()))));
    let written = new.iter().flatten().map(|r| writeln!(out, "{r}").unwrap()).count();
    eprintln!("bot-card-refs --annotate: {written} of {} rows written, {} left out (position differs)", rows.len(), rows.len() - written);
}

fn main() {
    bot::search::panic_messages_once();
    let a = parse_args();
    init(None).unwrap();
    if let Some(path) = &a.annotate {
        annotate(&a, path);
        return;
    }
    let mut games: Vec<(String, usize, String)> = Vec::new();
    for f in &a.games {
        let file = std::fs::File::open(f).unwrap_or_else(|e| usage(&format!("{}: {e}", f.display())));
        for (i, l) in std::io::BufReader::new(file).lines().enumerate() {
            games.push((f.display().to_string(), i, l.unwrap()));
        }
    }
    let mut rng = PyRandom::new(a.seed as i128);
    rng.shuffle(&mut games);
    let out = Mutex::new(std::io::BufWriter::new(std::fs::File::create(&a.out).unwrap_or_else(|e| usage(&format!("{}: {e}", a.out.display())))));
    let (next, written) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let start = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..a.jobs {
            s.spawn(|| {
                while written.load(Ordering::Relaxed) < a.positions {
                    let g = next.fetch_add(1, Ordering::Relaxed);
                    let Some((file, line, text)) = games.get(g) else { break };
                    let rows = game_rows(file, *line, text, &a);
                    let mut o = out.lock().unwrap();
                    for r in &rows {
                        writeln!(o, "{r}").unwrap();
                    }
                    o.flush().unwrap();
                    let n = written.fetch_add(rows.len(), Ordering::Relaxed) + rows.len();
                    if n / 100 > (n - rows.len()) / 100 {
                        eprintln!("{n} positions, {:.0} s", start.elapsed().as_secs_f64());
                    }
                }
            });
        }
    });
    eprintln!("bot-card-refs: {} positions in {:.0} s", written.load(Ordering::Relaxed), start.elapsed().as_secs_f64());
}
