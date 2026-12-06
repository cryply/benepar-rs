//! Readings: trees that differ in what they say, not only in how a flat
//! node is binarized or which of two near-synonymous labels it carries.
//!
//! k-best over derivations fills up with trees that print the same or differ
//! in one label. Here every alternative comes from one decision about one
//! span: a span the best tree does not have is forced in ("the man with the
//! telescope" as one noun phrase), or a span it has is forbidden. Forcing is
//! guided by max-marginals: the best score of any tree that contains the
//! span, from one inside and one outside pass, so only spans that some
//! reasonable tree uses are tried. Trees are then grouped by their bracketing
//! with coarse labels (S and SBAR are one, NP and NML are one), and each
//! group keeps its best tree.

use crate::chart::Chart;
use crate::tree::Node;

const BIG: f32 = 1000.0;

#[derive(Clone, Debug)]
pub struct Reading {
    pub score: f32,
    pub tree: Node,
}

// Score of the best label of a span against the empty label; for the root
// with force_root the empty label is not allowed.
fn label_score(s: &[f32], nonempty: bool) -> f32 {
    let best = s[1..].iter().cloned().fold(f32::NEG_INFINITY, f32::max) - s[0];
    if nonempty {
        best
    } else {
        best.max(0.0)
    }
}

// Best score of any tree that has (i, j) as a labeled constituent, for every
// span: outside score plus inside score with a non-empty label.
fn max_marginals(scores: &[Vec<Vec<f32>>], force_root: bool) -> Vec<Vec<f32>> {
    let n = scores.len();
    let lab = |i: usize, j: usize| label_score(&scores[i][j], force_root && i == 0 && j == n - 1);
    let mut split = vec![vec![0.0f32; n]; n];
    let mut inside = vec![vec![0.0f32; n]; n];
    for len in 1..=n {
        for i in 0..=n - len {
            let j = i + len - 1;
            if len > 1 {
                split[i][j] = (i + 1..=j).map(|m| inside[i][m - 1] + inside[m][j]).fold(f32::NEG_INFINITY, f32::max);
            }
            inside[i][j] = lab(i, j) + split[i][j];
        }
    }
    let mut outside = vec![vec![f32::NEG_INFINITY; n]; n];
    outside[0][n - 1] = 0.0;
    for len in (1..n).rev() {
        for i in 0..=n - len {
            let j = i + len - 1;
            let mut best = f32::NEG_INFINITY;
            for k in j + 1..n {
                best = best.max(outside[i][k] + lab(i, k) + inside[j + 1][k]);
            }
            for k in 0..i {
                best = best.max(outside[k][j] + lab(k, j) + inside[k][i - 1]);
            }
            outside[i][j] = best;
        }
    }
    let mut m = vec![vec![f32::NEG_INFINITY; n]; n];
    for i in 0..n {
        for j in i..n {
            m[i][j] = outside[i][j] + label_score(&scores[i][j], true) + split[i][j];
        }
    }
    m
}

fn coarse(label: &str) -> &str {
    match label {
        "NP" | "NML" | "NX" | "QP" | "WHNP" => "N",
        "VP" => "V",
        "S" | "SBAR" | "SINV" | "SQ" | "SBARQ" => "S",
        "PP" | "WHPP" => "P",
        "ADJP" | "WHADJP" => "A",
        "ADVP" | "WHADVP" | "PRT" => "R",
        x => x,
    }
}

fn spans(t: &Node, at: &mut usize, out: &mut Vec<(usize, usize, String)>) {
    match t {
        Node::Leaf(..) => *at += 1,
        Node::Phrase(label, kids) => {
            let start = *at;
            for k in kids {
                spans(k, at, out);
            }
            for l in label.split("::").filter(|l| !l.is_empty()) {
                out.push((start, *at - 1, l.to_string()));
            }
        }
    }
}

/// What a reading says, as far as the tree shows it: each bracket with its
/// coarse labels, except a verb phrase or clause that only repeats the kind
/// of phrase it sits in ("saw the man" as a VP inside the VP "saw the man
/// with the telescope" is adjunction, the same reading as the flat VP).
pub fn signature(t: &Node) -> Vec<(usize, usize, Vec<String>)> {
    let mut sp = Vec::new();
    spans(t, &mut 0, &mut sp);
    let mut by_span: Vec<(usize, usize, Vec<String>)> = Vec::new();
    for (i, j, l) in sp {
        let c = coarse(&l).to_string();
        match by_span.iter_mut().find(|(a, b, _)| (*a, *b) == (i, j)) {
            Some((_, _, ls)) => {
                if !ls.contains(&c) {
                    ls.push(c);
                }
            }
            None => by_span.push((i, j, vec![c])),
        }
    }
    // a clause that is only a verb phrase says what the verb phrase says
    for (_, _, ls) in by_span.iter_mut() {
        if ls.iter().any(|l| l == "V") {
            ls.retain(|l| l != "S");
        }
    }
    let mut sig = Vec::new();
    for (i, j, ls) in &by_span {
        let parent = by_span
            .iter()
            .filter(|(a, b, _)| a <= i && j <= b && (a, b) != (i, j))
            .min_by_key(|(a, b, _)| b - a);
        // a noun phrase inside a noun phrase can group differently ("old
        // (men and women)"), so it always counts
        let inside_same = parent.is_some_and(|(_, _, pl)| ls.iter().all(|l| pl.contains(l) && l != "N"));
        if !inside_same {
            let mut ls = ls.clone();
            ls.sort();
            sig.push((*i, *j, ls));
        }
    }
    sig.sort();
    sig
}

static POS: std::sync::LazyLock<std::collections::HashMap<&'static str, &'static str>> = std::sync::LazyLock::new(|| {
    include_str!("../data/pos.txt").lines().filter_map(|l| l.split_once(' ')).collect()
});

/// Can a word be this part of speech (n, v, a, r) besides the one its tag
/// says, by WordNet: only words WordNet has in several parts of speech are
/// listed, inflected forms are reduced by their regular endings.
pub fn can_be(word: &str, pos: char) -> bool {
    let w = word.to_lowercase();
    let mut forms = vec![w.clone()];
    for (end, rep) in [("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"), ("ied", "y")] {
        if let Some(stem) = w.strip_suffix(end) {
            if stem.len() > 1 {
                forms.push(format!("{stem}{rep}"));
            }
        }
    }
    forms.iter().any(|f| POS.get(f.as_str()).is_some_and(|p| p.contains(pos)))
}

fn verbish(tag: &str) -> bool {
    tag.starts_with("VB") || matches!(tag, "MD" | "TO")
}

fn leaf(n: &Node) -> Option<(&str, &str)> {
    match n {
        Node::Leaf(t, w) => Some((t.as_str(), w.as_str())),
        _ => None,
    }
}

fn phrase_label(n: &Node) -> &str {
    match n {
        Node::Phrase(l, _) => l.split("::").next().unwrap_or(""),
        _ => "",
    }
}

fn leaves_of<'a>(n: &'a Node, out: &mut Vec<(&'a str, &'a str)>) {
    match n {
        Node::Leaf(t, w) => out.push((t.as_str(), w.as_str())),
        Node::Phrase(_, kids) => kids.iter().for_each(|k| leaves_of(k, out)),
    }
}

// Could this phrase be what its label says. A rough check of the first and
// last word and of what the phrase must contain, to drop alternatives where
// a span was forced into a kind of phrase it cannot be. A word tagged as a
// noun may start a verb phrase, and one tagged as a verb may end a noun
// phrase, if WordNet has it in that part of speech: those are the readings
// that change a word's part of speech.
fn plausible(label: &str, kids: &[Node], whole: bool) -> bool {
    let mut lv = Vec::new();
    kids.iter().for_each(|k| leaves_of(k, &mut lv));
    let (first_tag, first_word) = lv[0];
    let (last_tag, _) = lv[lv.len() - 1];
    if !whole && (last_tag == "." || matches!(last_tag, "DT" | "CC" | "TO" | "PRP$" | "POS")) {
        return false;
    }
    if !whole && last_tag == "," {
        return false;
    }
    if !whole && last_tag == "IN" && !(matches!(label, "PRT" | "ADVP") && lv.len() == 1) {
        return false;
    }
    let kid_label = |k: &Node| phrase_label(k).to_string();
    let has_kid = |want: &[&str]| kids.iter().any(|k| want.contains(&kid_label(k).as_str()));
    let leaf_kid = |f: &dyn Fn(&str, &str) -> bool| kids.iter().filter_map(leaf).any(|(t, w)| f(t, w));
    match label {
        "NP" if lv.iter().any(|(t, w)| *t == "PRP" && !w.eq_ignore_ascii_case("her")) && lv.len() > 1 && !lv.iter().any(|(t, _)| *t == "CC") => false,
        "NP" => {
            let head = lv.iter().rev().find(|(t, _)| !matches!(*t, "," | "." | "POS")).copied().unwrap_or(lv[0]);
            !matches!(first_tag, "TO" | "IN" | "CC" | "MD" | "RP")
                && !matches!(last_tag, "JJ" | "DT" | "IN" | "CC")
                && !(verbish(first_tag) && !matches!(first_tag, "VBG" | "VBN") && !can_be(first_word, 'n'))
                && !(verbish(head.0) && !matches!(head.0, "VBG" | "VBN") && !can_be(head.1, 'n'))
                && !kids[..kids.len() - 1].iter().filter_map(leaf).any(|(t, _)| verbish(t) && !matches!(t, "VBG" | "VBN"))
                && !has_kid(&["S"])
                && !(has_kid(&["VP"]) && phrase_label(&kids[0]) != "NP")
        }
        // a copula or a modal with nothing after it
        "VP" if lv.len() == 1 && (first_tag == "MD" || matches!(first_word.to_lowercase().as_str(), "is" | "was" | "are" | "were" | "be" | "been" | "am")) => false,
        "VP" => match &kids[0] {
            Node::Leaf(t, w) => verbish(t) || t.starts_with("RB") || (!matches!(t.as_str(), "DT" | "PRP" | "PRP$" | "CC") && can_be(w, 'v')),
            k => matches!(phrase_label(k), "VP" | "ADVP"),
        },
        "PP" => kids.len() > 1 && leaf(&kids[0]).is_some_and(|(t, _)| matches!(t, "IN" | "TO" | "RP" | "VBG" | "RB")),
        "S" => has_kid(&["VP"]),
        "SBAR" if kids.len() == 1 && phrase_label(&kids[0]) != "S" => false,
        "SBAR" => match &kids[0] {
            Node::Leaf(t, _) => matches!(t.as_str(), "IN" | "WDT" | "WP" | "WRB" | "DT"),
            k => matches!(phrase_label(k), "WHNP" | "WHADVP" | "WHPP" | "WHADJP") || (kids.len() == 1 && phrase_label(k) == "S"),
        },
        "ADJP" => {
            (leaf_kid(&|t, _| t.starts_with("JJ") || t == "VBN" || t == "VBG") || has_kid(&["ADJP"]))
                && !matches!(first_tag, "RP" | "IN" | "DT")
                && (last_tag.starts_with("JJ") || last_tag.starts_with("RB") || matches!(last_tag, "VBN" | "VBG") || has_kid(&["PP", "S", "SBAR"]))
                && !(verbish(first_tag) && !matches!(first_tag, "VBN" | "VBG"))
        }
        "ADVP" => leaf_kid(&|t, _| t.starts_with("RB") || t == "RP" || t == "IN") || has_kid(&["ADVP"]),
        // a group of nouns inside a noun phrase
        "NML" => !matches!(first_tag, "DT" | "IN" | "CC") && last_tag.starts_with("NN") && !lv.iter().any(|(t, _)| verbish(t)),
        "PRT" => lv.len() == 1 && matches!(first_tag, "RP" | "RB" | "IN"),
        "QP" => leaf_kid(&|t, _| t == "CD"),
        _ => false,
    }
}

// Every bracket of the tree that the best tree does not have must be
// plausible; at is the position of the node's first word.
fn new_brackets_plausible(t: &Node, at: &mut usize, n: usize, have: &[(usize, usize, String)]) -> bool {
    match t {
        Node::Leaf(..) => {
            *at += 1;
            true
        }
        Node::Phrase(label, kids) => {
            let start = *at;
            let mut ok = true;
            for k in kids {
                ok &= new_brackets_plausible(k, at, n, have);
            }
            let end = *at - 1;
            let chain: Vec<&str> = label.split("::").filter(|l| !l.is_empty()).collect();
            for (x, l) in chain.iter().enumerate() {
                if have.iter().any(|(i, j, h)| (*i, *j) == (start, end) && h == l) {
                    continue;
                }
                ok &= match chain.get(x + 1) {
                    // a unary chain: the upper label sits on one phrase
                    Some(lower) => matches!((*l, *lower), ("S", "VP") | ("SBAR", "S") | ("NP", "NP") | ("VP", "VP")),
                    None => plausible(l, kids, start == 0 && end == n - 1),
                };
            }
            ok
        }
    }
}

// Labels a reading may not bring in unless the best tree has them: they
// mark a span the model could not make sense of, or a construction
// (question, inversion) the sentence does not have.
const ODD: &[&str] = &["FRAG", "X", "UCP", "PRN", "INTJ", "LST", "NAC", "RRC", "CONJP", "SBARQ", "SQ", "SINV", "WHNP", "WHPP", "WHADVP", "WHADJP"];

// Score of a tree under the unconstrained scores: the sum over its spans of
// the label score against the empty label.
fn tree_score(scores: &[Vec<Vec<f32>>], labels: &[String], t: &Node) -> f32 {
    let mut sp = Vec::new();
    spans_joined(t, &mut 0, &mut sp);
    sp.iter()
        .map(|(i, j, l)| {
            let x = labels.iter().position(|y| y == l).unwrap_or(0);
            scores[*i][*j][x] - scores[*i][*j][0]
        })
        .sum()
}

// Like spans(), but a unary chain stays one label ("S::VP"), as the label
// vocabulary has it.
fn spans_joined(t: &Node, at: &mut usize, out: &mut Vec<(usize, usize, String)>) {
    match t {
        Node::Leaf(..) => *at += 1,
        Node::Phrase(label, kids) => {
            let start = *at;
            for k in kids {
                spans_joined(k, at, out);
            }
            if !label.is_empty() {
                out.push((start, *at - 1, label.clone()));
            }
        }
    }
}

// One constraint of a try: span (i, j) must be a phrase of this kind
// (coarse label), or with None must not be a phrase.
type Constraint = (usize, usize, Option<&'static str>);

const FORCE_KINDS: &[&str] = &["N", "V", "S", "P", "A", "R"];

fn kind_of(label: &str) -> &'static str {
    match coarse(label) {
        "N" => "N",
        "V" => "V",
        "S" => "S",
        "P" => "P",
        "A" => "A",
        "R" => "R",
        _ => "?",
    }
}

// The labels a forced kind may take: the plain phrase labels, not the
// internal ones (NML inside a noun phrase, SBAR is the clause it holds).
fn forced_label(label: &str, kind: &str) -> bool {
    matches!((kind, label), ("N", "NP") | ("M", "NML") | ("V", "VP") | ("S", "S") | ("S", "SBAR") | ("P", "PP") | ("A", "ADJP") | ("R", "ADVP") | ("R", "PRT"))
}

fn apply(scores: &mut [Vec<Vec<f32>>], labels: &[String], cs: &[Constraint]) {
    for &(i, j, kind) in cs {
        let zero = scores[i][j][0];
        for (x, v) in scores[i][j].iter_mut().enumerate().skip(1) {
            let single = !labels[x].contains("::") || labels[x] == "S::VP";
            let top = labels[x].split("::").next().unwrap_or("");
            let fits = kind.is_some_and(|k| single && forced_label(top, k));
            *v = if fits { *v + BIG } else { zero - BIG * 10.0 };
        }
    }
}

// Alternative attachments of each phrase on the right frontier of its left
// neighbour: "with the telescope" attached to "the man" instead of "saw",
// "who was on the balcony" to "the actress" instead of "the servant of the
// actress". Every bracket that ends where the phrase starts, from the new
// host up to the old parent, is stretched over the phrase.
fn attachments(have: &[(usize, usize, String)]) -> Vec<Vec<Constraint>> {
    let mut out = Vec::new();
    for (ci, cj, cl) in have {
        if !matches!(coarse(cl), "P" | "S" | "V" | "R" | "N") || *ci == 0 {
            continue;
        }
        let Some((pi, pj, _)) = have.iter().filter(|(a, b, _)| a <= ci && cj <= b && (a, b) != (ci, cj)).min_by_key(|(a, b, _)| b - a) else {
            continue;
        };
        let mut ending: Vec<&(usize, usize, String)> = have.iter().filter(|(a, b, _)| *b + 1 == *ci && pi <= a && (a, b) != (pi, pj)).collect();
        ending.sort_by_key(|(a, b, _)| b - a);
        ending.dedup_by_key(|(a, b, _)| (*a, *b));
        // higher: the phrase leaves its parent (and every bracket above that
        // ends with it) for an ancestor further up
        let mut chain: Vec<&(usize, usize, String)> = have.iter().filter(|(a, b, _)| a <= ci && cj <= b && (a, b) != (ci, cj)).collect();
        chain.sort_by_key(|(a, b, _)| b - a);
        chain.dedup_by_key(|(a, b, _)| (*a, *b));
        for m in 1..chain.len() {
            if chain[m - 1].1 != *cj || chain[m - 1].0 >= *ci {
                break;
            }
            let cs: Vec<Constraint> = chain[..m]
                .iter()
                .map(|(a, _, l)| (*a, ci - 1, Some(kind_of(l))))
                .chain(chain[..m].iter().map(|(a, b, _)| (*a, *b, None)))
                .chain(std::iter::once((chain[m].0, chain[m].1, Some(kind_of(&chain[m].2)))))
                .filter(|c| c.2 != Some("?"))
                .collect();
            out.push(cs);
        }
        for h in 0..ending.len() {
            let cs: Vec<Constraint> = ending[h..]
                .iter()
                .map(|(a, _, l)| (*a, *cj, Some(kind_of(l))))
                .filter(|c| c.2 != Some("?"))
                .collect();
            if !cs.is_empty() {
                out.push(cs);
            }
        }
    }
    out
}

// Readings where a word takes another part of speech that WordNet allows:
// a noun at the end of a noun phrase becomes the verb of a clause ("I saw
// her duck": her | duck), a verb right after a noun phrase becomes that
// phrase's head noun and the rest of its verb phrase the new verb phrase
// ("Time flies like an arrow": Time flies | like an arrow).
fn part_of_speech(have: &[(usize, usize, String)], tags: &[(String, String)]) -> Vec<Vec<Constraint>> {
    let mut out = Vec::new();
    for (w, (tag, word)) in tags.iter().enumerate() {
        if tag.starts_with("NN") && can_be(word, 'v') {
            for (a, b, l) in have {
                if coarse(l) == "N" && *b == w && *a < w {
                    out.push(vec![(*a, w - 1, Some("N")), (w, w, Some("V")), (*a, w, Some("S"))]);
                }
            }
        }
        if verbish(tag) && can_be(word, 'n') && w > 0 {
            for (a, b, l) in have {
                if coarse(l) == "N" && *b + 1 == w {
                    let vp = have.iter().filter(|(x, y, l)| *x == w && *y > w && coarse(l) == "V").map(|(_, y, _)| *y).max();
                    let mut cs = vec![(*a, w, Some("N"))];
                    if let Some(y) = vp {
                        cs.push((w + 1, y, Some("V")));
                    }
                    out.push(cs);
                }
            }
        }
    }
    out
}

// The two scopes of a modifier before a coordination of nouns in a flat
// noun phrase: "the old men and women" as (the old men) and (women), or
// the old (men and women).
fn coordination(have: &[(usize, usize, String)], tags: &[(String, String)]) -> Vec<Vec<Constraint>> {
    let mut out = Vec::new();
    for (a, b, l) in have {
        if coarse(l) != "N" || have.iter().any(|(x, y, _)| a <= x && y <= b && (x, y) != (a, b)) {
            continue;
        }
        for c in a + 1..*b {
            if tags[c].0 != "CC" || !tags[c - 1].0.starts_with("NN") || c - 1 == *a {
                continue;
            }
            out.push(vec![(*a, c - 1, Some("N")), (c + 1, *b, Some("N"))]);
            out.push(vec![(c - 1, *b, Some("M"))]);
        }
    }
    out
}

// Tags that fit a reading: the first word of a new verb phrase tagged as
// something else becomes a verb, the last word of a new noun phrase tagged
// as a verb becomes a noun.
fn retag(t: &Node, at: &mut usize, have: &[(usize, usize, String)], out: &mut Vec<(usize, String)>) {
    if let Node::Phrase(label, kids) = t {
        let start = *at;
        for k in kids {
            retag(k, at, have, out);
        }
        let end = *at - 1;
        let fresh = |l: &str| !have.iter().any(|(i, j, h)| (*i, *j) == (start, end) && h == l);
        let bottom = label.split("::").last().unwrap_or("");
        if bottom == "VP" && fresh("VP") {
            if let Some((tag, word)) = leaf(&kids[0]) {
                if !verbish(tag) {
                    let w = word.to_lowercase();
                    let v = if w.ends_with('s') { "VBZ" } else if w.ends_with("ed") { "VBD" } else { "VBP" };
                    out.push((start, v.into()));
                }
            }
        }
        if bottom == "NP" && fresh("NP") {
            if let Some((tag, word)) = kids.last().and_then(leaf) {
                if verbish(tag) && !matches!(tag, "VBG" | "VBN") {
                    out.push((end, if word.ends_with('s') { "NNS" } else { "NN" }.into()));
                }
            }
        }
    } else {
        *at += 1;
    }
}

fn set_tags(t: &Node, at: &mut usize, new: &[(usize, String)]) -> Node {
    match t {
        Node::Leaf(tag, word) => {
            let i = *at;
            *at += 1;
            let tag = new.iter().find(|(j, _)| *j == i).map_or(tag.clone(), |(_, t)| t.clone());
            Node::Leaf(tag, word.clone())
        }
        Node::Phrase(l, kids) => Node::Phrase(l.clone(), kids.iter().map(|k| set_tags(k, at, new)).collect()),
    }
}

/// Up to k readings, best first, each within max_gap of the best tree.
pub fn readings(scores: &[Vec<Vec<f32>>], labels: &[String], leaves: &[Node], force_root: bool, k: usize, max_gap: f32) -> Vec<Reading> {
    let n = scores.len();
    let decode = |s: &[Vec<Vec<f32>>]| {
        let c = Chart::decode(s, 1, 1, force_root);
        c.tree(0, labels, leaves)
    };
    let t0 = decode(scores);
    let s0 = tree_score(scores, labels, &t0);
    let mut found: Vec<(f32, Node)> = vec![(s0, t0.clone())];
    let mut have = Vec::new();
    spans(&t0, &mut 0, &mut have);
    if n > 1 {
        // scores for alternatives: no odd label the best tree does not use
        let mut base = scores.to_vec();
        let odd: Vec<usize> = (1..labels.len())
            .filter(|&l| labels[l].split("::").any(|p| ODD.contains(&p) && !have.iter().any(|(_, _, h)| h == p)))
            .collect();
        for row in base.iter_mut() {
            for cell in row.iter_mut() {
                if cell.is_empty() {
                    continue;
                }
                let zero = cell[0];
                for &l in &odd {
                    cell[l] = zero - BIG * 10.0;
                }
            }
        }
        let scores = &base;
        let m = max_marginals(scores, force_root);
        let tags: Vec<(String, String)> = leaves.iter().map(|l| leaf(l).map(|(t, w)| (t.to_string(), w.to_string())).unwrap_or_default()).collect();
        let mut tries: Vec<Vec<Constraint>> = Vec::new();
        for i in 0..n {
            for j in i..n {
                if (i, j) == (0, n - 1) {
                    continue;
                }
                let own: Vec<&str> = have.iter().filter(|(a, b, _)| (*a, *b) == (i, j)).map(|(_, _, l)| kind_of(l)).collect();
                if !own.is_empty() {
                    tries.push(vec![(i, j, None)]);
                    // the same words as another kind of phrase: only noun
                    // phrase, verb phrase and clause tell different stories
                    // ("Visiting relatives" as people or as an activity)
                    if own.iter().all(|k| matches!(*k, "N" | "V" | "S")) {
                        for &k in ["N", "V", "S"].iter().filter(|k| !own.contains(k)) {
                            tries.push(vec![(i, j, Some(k))]);
                        }
                    }
                } else if j > i && m[i][j] >= s0 - max_gap {
                    for &k in FORCE_KINDS {
                        tries.push(vec![(i, j, Some(k))]);
                    }
                }
            }
        }
        tries.extend(attachments(&have));
        tries.extend(part_of_speech(&have, &tags));
        tries.extend(coordination(&have, &tags));
        for cs in tries {
            let mut s = scores.to_vec();
            apply(&mut s, labels, &cs);
            let t = decode(&s);
            let score = tree_score(scores, labels, &t);
            if score >= s0 - max_gap {
                found.push((score, t));
            }
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out: Vec<Reading> = Vec::new();
    let mut seen = Vec::new();
    let sig0 = signature(&t0);
    for (score, tree) in found {
        if !new_brackets_plausible(&tree, &mut 0, n, &have) || !orphans_ok(&tree, &t0) {
            continue;
        }
        let mut new_tags = Vec::new();
        retag(&tree, &mut 0, &have, &mut new_tags);
        let tree = set_tags(&tree, &mut 0, &new_tags);
        let sig = signature(&tree);
        // a reading must say something the best tree does not: a tree that
        // only drops brackets is the same reading, parsed worse
        if seen.contains(&sig) || (!seen.is_empty() && sig.iter().all(|x| sig0.contains(x))) {
            continue;
        }
        seen.push(sig);
        out.push(Reading { score, tree });
        if out.len() == k {
            break;
        }
    }
    out
}

// Words that only make sense inside a phrase of their own: a determiner
// outside a noun phrase, a preposition outside a prepositional phrase or
// clause. A reading may not leave more of them than the best tree.
fn orphans(t: &Node, parent: &str, count: &mut usize) {
    match t {
        Node::Leaf(tag, _) => {
            let bad = match tag.as_str() {
                "DT" | "PRP$" => matches!(parent, "VP" | "S" | "PP" | "SBAR"),
                "IN" => matches!(parent, "VP" | "NP" | "S"),
                "JJ" | "JJR" | "JJS" => matches!(parent, "S" | "PP" | "SBAR"),
                "MD" => parent != "VP",
                // a verb belongs to a verb phrase
                "VB" | "VBD" | "VBP" | "VBZ" => parent == "S",
                _ => false,
            };
            *count += usize::from(bad);
        }
        Node::Phrase(l, kids) => {
            let top = l.split("::").next().unwrap_or("");
            if (top.starts_with("WH") && !matches!(parent, "SBAR" | "SBARQ" | "WHNP" | "WHPP")) || (top == "PRT" && parent != "VP") {
                *count += 1;
            }
            // a relative clause belongs to a noun phrase, not to a clause
            if top == "SBAR" && parent == "S" && kids.first().is_some_and(|k| phrase_label(k) == "WHNP") {
                *count += 1;
            }
            // a noun after a noun phrase inside a noun phrase: "(the
            // plant) grounds" is not a grouping
            if top == "NP" && kids.windows(2).any(|w| phrase_label(&w[0]) == "NP" && leaf(&w[1]).is_some_and(|(t, _)| t.starts_with("NN"))) {
                *count += 1;
            }
            // a noun phrase holds no clause of its own
            if top == "NP" && kids.iter().any(|k| phrase_label(k) == "S") {
                *count += 1;
            }
            // a verb phrase cannot open a noun phrase
            if top == "NP" && kids.first().is_some_and(|k| phrase_label(k) == "VP") {
                *count += 1;
            }
            // an object left outside its verb phrase
            if top == "S" && kids.windows(2).any(|w| phrase_label(&w[0]) == "VP" && phrase_label(&w[1]) == "NP") {
                *count += 1;
            }
            // a clause needs its verb phrase
            if top == "S" && !l.contains("::") && kids.len() > 1 && !kids.iter().any(|k| matches!(phrase_label(k), "VP" | "S")) {
                *count += 1;
            }
            let p = l.split("::").last().unwrap_or("");
            kids.iter().for_each(|k| orphans(k, p, count));
        }
    }
}

fn orphans_ok(t: &Node, t0: &Node) -> bool {
    let (mut a, mut b) = (0, 0);
    orphans(t, "", &mut a);
    orphans(t0, "", &mut b);
    a <= b
}

#[cfg(test)]
mod tests {
    use super::*;

    // "saw man with glass": the best tree attaches the PP to the verb, the
    // other reading to the noun, 1.0 below.
    #[test]
    fn attachment_is_a_second_reading() {
        let labels: Vec<String> = ["", "VP", "NP", "PP"].iter().map(|s| s.to_string()).collect();
        // every label scores below the empty label unless set here
        let mut s = vec![vec![vec![0.0f32, -5.0, -5.0, -5.0]; 4]; 4];
        s[0][3][1] = 2.0;
        s[1][1][2] = 3.0;
        s[3][3][2] = 3.0;
        s[2][3][3] = 3.0;
        s[1][3][2] = -1.0;
        let leaves: Vec<Node> = [("VBD", "saw"), ("NN", "man"), ("IN", "with"), ("NN", "glass")].iter().map(|(t, w)| Node::leaf(t, w)).collect();
        let m = max_marginals(&s, true);
        assert!((m[1][3] - 10.0).abs() < 1e-4);
        let r = readings(&s, &labels, &leaves, true, 5, 2.0);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].tree.to_string(), "(VP (VBD saw) (NP (NN man)) (PP (IN with) (NP (NN glass))))");
        assert_eq!(r[1].tree.to_string(), "(VP (VBD saw) (NP (NP (NN man)) (PP (IN with) (NP (NN glass)))))");
        assert!((r[1].score - 10.0).abs() < 1e-4);
    }

    #[test]
    fn parts_of_speech_from_wordnet() {
        assert!(can_be("flies", 'n') && can_be("flies", 'v'));
        assert!(can_be("duck", 'v'));
        assert!(!can_be("the", 'v'));
    }

    #[test]
    fn adjunction_is_not_a_new_reading() {
        let flat = crate::treebank::parse("(VP (VBD saw) (NP (NN man)) (PP (IN with) (NP (NN glass))))").unwrap();
        let adjoined = crate::treebank::parse("(VP (VP (VBD saw) (NP (NN man))) (PP (IN with) (NP (NN glass))))").unwrap();
        assert_eq!(signature(&flat), signature(&adjoined));
    }
}
