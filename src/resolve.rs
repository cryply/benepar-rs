//! Pronoun resolution from the parse tree, second version.
//!
//! The work is split into stages that do not know about each other:
//!
//! 1. `extract` walks the trees and produces mentions (names, descriptions,
//!    pronouns) with what the tree says about each: its clause, its
//!    grammatical role, the phrase it sits in, whether it is a subject, an
//!    object, a predicate, a possessor or a vocative, and whether an "it"
//!    is a dummy subject. Clauses are recorded with their subject so that
//!    binding can be checked later.
//! 2. `resolve` goes through the pronouns in text order. For each it takes
//!    the earlier mentions, drops those that agreement or binding rules
//!    out, scores the rest by role and distance, and keeps the best.
//!
//! The noun lexicon (`crate::lexicon`) says what a common noun names.
//! Direct speech, an entity store and clause antecedents are not here yet.

use crate::lexicon::{self, Class, Gender};
use crate::mentions;
use crate::tree::Node;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Name,
    Nominal,
    Pronoun,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Number {
    Singular,
    Plural,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Subject,
    Object,
    Predicate,
    Oblique,
    Possessor,
    Vocative,
    Other,
}

#[derive(Clone, Debug)]
pub struct Clause {
    pub sentence: usize,
    pub parent: Option<usize>,
    pub subject: Option<usize>,
    // under "if", "when", "whether", "unless": what is said is not asserted
    pub conditional: bool,
    // a relative clause: the mention it modifies
    pub relative_head: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct Mention {
    pub sentence: usize,
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub head: String,
    pub kind: Kind,
    pub number: Number,
    pub person: u8,
    pub gender: Option<Gender>,
    pub class: Option<Class>,
    pub reflexive: bool,
    pub possessive: bool,
    pub role: Role,
    pub clause: usize,
    // the mention of the phrase this one sits in ("the top" for "it" in
    // "the top of it")
    pub np_parent: Option<usize>,
    pub conjunct: bool,
    pub indefinite: bool,
    // "no servant", "none": not a thing that can be referred to
    pub negative: bool,
    // "it" that stands for nothing: dummy subject, weather, time, cleft
    pub expletive: bool,
    // for a resolved pronoun: the mention it refers to, after following
    // pronoun chains
    pub antecedent: Option<usize>,
    // mention index and score, best first
    pub candidates: Vec<(usize, f32)>,
}

#[derive(Clone, Debug, Default)]
pub struct Doc {
    pub mentions: Vec<Mention>,
    pub clauses: Vec<Clause>,
}

pub fn analyze(trees: &[Node]) -> Doc {
    let mut doc = Doc::default();
    for (i, t) in trees.iter().enumerate() {
        extract(&expand(t), i, &mut doc);
    }
    resolve(&mut doc);
    doc
}

// A node whose label is a unary chain ("S::VP") becomes nested nodes.
fn expand(t: &Node) -> Node {
    match t {
        Node::Leaf(..) => t.clone(),
        Node::Phrase(l, kids) => {
            let kids: Vec<Node> = kids.iter().map(expand).collect();
            let labels: Vec<&str> = l.split("::").filter(|s| !s.is_empty()).collect();
            if labels.is_empty() {
                return Node::Phrase(String::new(), kids);
            }
            let mut node = Node::Phrase(labels[labels.len() - 1].to_string(), kids);
            for l in labels[..labels.len() - 1].iter().rev() {
                node = Node::Phrase(l.to_string(), vec![node]);
            }
            node
        }
    }
}

fn label(t: &Node) -> &str {
    match t {
        Node::Phrase(l, _) => l,
        Node::Leaf(..) => "",
    }
}

fn kids(t: &Node) -> &[Node] {
    match t {
        Node::Phrase(_, k) => k,
        Node::Leaf(..) => &[],
    }
}

fn leaf(t: &Node) -> Option<(&str, &str)> {
    match t {
        Node::Leaf(tag, word) => Some((tag, word)),
        _ => None,
    }
}

fn leaves<'a>(t: &'a Node, out: &mut Vec<(&'a str, &'a str)>) {
    match t {
        Node::Leaf(tag, word) => out.push((tag, word)),
        Node::Phrase(_, k) => k.iter().for_each(|k| leaves(k, out)),
    }
}

fn width(t: &Node) -> usize {
    match t {
        Node::Leaf(..) => 1,
        Node::Phrase(_, k) => k.iter().map(width).sum(),
    }
}

fn is_clause(l: &str) -> bool {
    matches!(l, "S" | "SINV" | "SQ" | "SBARQ")
}

fn is_np(l: &str) -> bool {
    matches!(l, "NP" | "NML" | "WHNP")
}

// the head verb of a VP: its first verb leaf, looking into a VP child
fn verb(vp: &Node) -> Option<String> {
    for k in kids(vp) {
        if let Some((t, w)) = leaf(k)
            && (t.starts_with("VB") || t == "MD")
        {
            return Some(w.to_lowercase());
        }
        if label(k) == "VP" {
            return verb(k);
        }
    }
    None
}

const COPULAS: &[&str] = &[
    "is", "was", "are", "were", "be", "been", "being", "am", "'s", "'re", "'m", "seems", "seemed", "seem", "became", "become",
    "becomes", "remains", "remained", "remain",
];
const RAISING: &[&str] = &["seems", "seemed", "seem", "appears", "appeared", "appear", "happens", "happened", "turned", "follows", "matters"];
const WEATHER: &[&str] = &["raining", "snowing", "cold", "hot", "warm", "dark", "late", "early", "light", "wet", "dry", "windy", "foggy", "chilly"];
const PLACE_PREPOSITIONS: &[&str] = &["in", "at", "to", "from", "into", "near", "through", "across", "towards", "toward", "within", "beside", "behind", "beyond", "outside", "inside", "around", "round", "along", "past", "onto", "upon"];
const TITLES: &[&str] = &["mr", "mrs", "ms", "miss", "dr", "sir", "lady", "lord", "prof", "professor", "captain", "colonel", "major", "general", "king", "queen", "prince", "princess"];

fn ends_with_pos(t: &Node) -> bool {
    let mut lv = Vec::new();
    leaves(t, &mut lv);
    matches!(lv.last(), Some((tag, _)) if *tag == "POS")
}

// The subject position of a clause: the first NP child before the VP, or
// after it in an inverted clause.
fn subject_child(c: &Node) -> Option<usize> {
    let k = kids(c);
    let vp = k.iter().position(|x| label(x) == "VP");
    let before = k.iter().take(vp.unwrap_or(k.len())).position(|x| is_np(label(x)));
    if before.is_some() {
        return before;
    }
    if label(c) == "SINV" {
        return vp.and_then(|v| k.iter().skip(v + 1).position(|x| is_np(label(x))).map(|p| p + v + 1));
    }
    None
}

fn is_it(t: &Node) -> bool {
    let mut lv = Vec::new();
    leaves(t, &mut lv);
    lv.len() == 1 && lv[0].1.eq_ignore_ascii_case("it")
}

fn is_there(t: &Node) -> bool {
    let mut lv = Vec::new();
    leaves(t, &mut lv);
    lv.len() == 1 && lv[0].0 == "EX"
}

// "it" as a dummy subject: the clause says something about a clause
// ("it is my belief that", "it seems that", "it was his custom to"), the
// weather or the time, or is a cleft ("it was a sight which met our eyes").
fn expletive_subject(c: &Node) -> bool {
    let k = kids(c);
    let Some(s) = subject_child(c) else { return false };
    if !is_it(&k[s]) {
        return false;
    }
    let Some(vp) = k.iter().find(|x| label(x) == "VP") else { return false };
    expletive_vp(vp)
}

fn expletive_vp(vp: &Node) -> bool {
    let k = kids(vp);
    let v = verb(vp).unwrap_or_default();
    if RAISING.contains(&v.as_str()) {
        return true;
    }
    // look through auxiliaries: "it may be that", "it would be possible"
    if let Some(inner) = k.iter().find(|x| label(x) == "VP")
        && (v == "may" || v == "might" || v == "would" || v == "will" || v == "must" || v == "could" || v == "can" || v == "had" || v == "has" || v == "have" || v == "is" || v == "was")
        && expletive_vp(inner)
    {
        return true;
    }
    let complement = k.iter().any(|x| matches!(label(x), "SBAR" | "S"));
    if COPULAS.contains(&v.as_str()) {
        if complement {
            return true;
        }
        for x in k {
            match label(x) {
                "ADJP" => {
                    let mut lv = Vec::new();
                    leaves(x, &mut lv);
                    if lv.iter().any(|(_, w)| WEATHER.contains(&w.to_lowercase().as_str())) {
                        return true;
                    }
                    if kids(x).iter().any(|y| matches!(label(y), "SBAR" | "S" | "PP")) {
                        return true;
                    }
                }
                "NP" => {
                    // cleft or a clause inside the predicate, or a time
                    if kids(x).iter().any(|y| matches!(label(y), "SBAR" | "S")) {
                        return true;
                    }
                    let mut lv = Vec::new();
                    leaves(x, &mut lv);
                    if lv.iter().any(|(t, w)| *t == "CD" || w.contains("o'clock") || lexicon::class(w) == Some(Class::Time)) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        return false;
    }
    // "it happened that", any verb with only a clause after it
    complement && !k.iter().any(|x| is_np(label(x)))
}

// "I take it that", "I thought it as well that": an object "it" followed
// by a clause in the same VP
fn expletive_object(vp: &Node, at: usize) -> bool {
    let k = kids(vp);
    k.iter().skip(at + 1).any(|x| matches!(label(x), "SBAR" | "S"))
}

struct Ctx {
    clause: usize,
    role: Role,
    np_parent: Option<usize>,
    conditional: bool,
    relative_head: Option<usize>,
    vocative: bool,
}

fn extract(t: &Node, sentence: usize, doc: &mut Doc) {
    doc.clauses.push(Clause { sentence, parent: None, subject: None, conditional: false, relative_head: None });
    let root = doc.clauses.len() - 1;
    let ctx = Ctx { clause: root, role: Role::Other, np_parent: None, conditional: false, relative_head: None, vocative: false };
    // a sentence that is just a name: "Helen!"
    let vocative = is_np(label(t)) && !kids(t).iter().any(|k| is_clause(label(k)) || label(k) == "VP");
    walk(t, 0, sentence, Ctx { vocative, ..ctx }, doc);
}

fn walk(t: &Node, start: usize, sentence: usize, ctx: Ctx, doc: &mut Doc) {
    let l = label(t);
    let k = kids(t);
    if k.is_empty() {
        return;
    }
    if is_clause(l) {
        doc.clauses.push(Clause {
            sentence,
            parent: Some(ctx.clause),
            subject: None,
            conditional: ctx.conditional,
            relative_head: ctx.relative_head,
        });
        let clause = doc.clauses.len() - 1;
        let subj = subject_child(t);
        let existential = subj.is_some_and(|s| is_there(&k[s]));
        let dummy = expletive_subject(t);
        let vp_at = k.iter().position(|x| label(x) == "VP");
        let mut pos = start;
        for (i, x) in k.iter().enumerate() {
            let role = if Some(i) == subj && !existential {
                Role::Subject
            } else if is_np(label(x)) && vp_at.is_some_and(|v| i > v) && i > 0 && leaf(&k[i - 1]).is_some_and(|(t, _)| t == ",") {
                Role::Vocative
            } else {
                Role::Other
            };
            let before = doc.mentions.len();
            let c = Ctx { clause, role, np_parent: None, conditional: false, relative_head: None, vocative: role == Role::Vocative };
            if label(x) == "VP" && existential {
                walk_vp(x, pos, sentence, c, true, doc);
            } else {
                walk(x, pos, sentence, c, doc);
            }
            if Some(i) == subj && !existential && doc.mentions.len() > before {
                let m = &mut doc.mentions[before];
                if m.start == pos {
                    doc.clauses[clause].subject = Some(before);
                    if dummy && m.kind == Kind::Pronoun {
                        m.expletive = true;
                    }
                }
            }
            pos += width(x);
        }
        return;
    }
    match l {
        "VP" => walk_vp(t, start, sentence, ctx, false, doc),
        "PP" => {
            let prep = k.first().and_then(leaf).map(|(_, w)| w.to_lowercase()).unwrap_or_default();
            let mut pos = start;
            for x in k {
                let before = doc.mentions.len();
                walk(x, pos, sentence, Ctx { role: Role::Oblique, np_parent: ctx.np_parent, ..ctx_same(&ctx) }, doc);
                // "in Evanston", "to Leatherhead": a name with no title and no
                // known gender after a preposition of place is a place
                if is_np(label(x)) && PLACE_PREPOSITIONS.contains(&prep.as_str()) && doc.mentions.len() > before {
                    let m = &mut doc.mentions[before];
                    if m.start == pos && m.kind == Kind::Name && m.class.is_none() {
                        m.class = Some(Class::Location);
                    }
                }
                pos += width(x);
            }
        }
        "SBAR" => {
            let first = k.first();
            let wh = first.is_some_and(|x| label(x).starts_with("WH"));
            let conditional = first
                .and_then(leaf)
                .is_some_and(|(_, w)| matches!(w.to_lowercase().as_str(), "if" | "when" | "whether" | "unless" | "whenever"));
            let mut pos = start;
            for x in k {
                let c = Ctx {
                    role: Role::Other,
                    np_parent: None,
                    conditional: conditional || ctx.conditional,
                    relative_head: if wh { ctx.relative_head } else { None },
                    ..ctx_same(&ctx)
                };
                walk(x, pos, sentence, c, doc);
                pos += width(x);
            }
        }
        _ if is_np(l) => walk_np(t, start, sentence, ctx, doc),
        _ => {
            let mut pos = start;
            for x in k {
                let c = Ctx { role: Role::Other, np_parent: None, relative_head: None, ..ctx_same(&ctx) };
                stray_pronoun(x, pos, sentence, &c, doc);
                walk(x, pos, sentence, c, doc);
                pos += width(x);
            }
        }
    }
}

// A pronoun leaf with no NP of its own ("was his custom" with PRP$ right
// under the VP) is still a mention.
fn stray_pronoun(x: &Node, pos: usize, sentence: usize, ctx: &Ctx, doc: &mut Doc) {
    if let Node::Leaf(tag, word) = x
        && matches!(tag.as_str(), "PRP" | "PRP$")
    {
        let m = word_mention(word, tag, pos, sentence, ctx, doc);
        doc.mentions.push(m);
    }
}

fn ctx_same(c: &Ctx) -> Ctx {
    Ctx { clause: c.clause, role: c.role, np_parent: c.np_parent, conditional: c.conditional, relative_head: c.relative_head, vocative: c.vocative }
}

fn walk_vp(t: &Node, start: usize, sentence: usize, ctx: Ctx, existential: bool, doc: &mut Doc) {
    let k = kids(t);
    let v = verb(t).unwrap_or_default();
    let copula = COPULAS.contains(&v.as_str());
    let mut pos = start;
    let mut seen_np = false;
    for (i, x) in k.iter().enumerate() {
        let role = if is_np(label(x)) {
            if existential && !seen_np {
                Role::Subject
            } else if i > 0 && leaf(&k[i - 1]).is_some_and(|(t, _)| t == ",") && k[..i].iter().any(|y| label(y) == "VP") {
                Role::Vocative
            } else if copula {
                Role::Predicate
            } else {
                Role::Object
            }
        } else {
            Role::Other
        };
        let before = doc.mentions.len();
        let c = Ctx { role, np_parent: None, relative_head: None, vocative: role == Role::Vocative, ..ctx_same(&ctx) };
        stray_pronoun(x, pos, sentence, &c, doc);
        if label(x) == "VP" {
            walk_vp(x, pos, sentence, c, existential && !seen_np, doc);
        } else {
            walk(x, pos, sentence, c, doc);
        }
        if is_np(label(x)) {
            seen_np = true;
            if existential && doc.clauses[ctx.clause].subject.is_none() && doc.mentions.len() > before {
                doc.clauses[ctx.clause].subject = Some(before);
            }
            if role == Role::Object && doc.mentions.len() > before && is_it(x) && expletive_object(t, i) {
                doc.mentions[before].expletive = true;
            }
        }
        pos += width(x);
    }
}

fn walk_np(t: &Node, start: usize, sentence: usize, ctx: Ctx, doc: &mut Doc) {
    let k = kids(t);
    let base = !k.iter().any(|x| is_np(label(x)) && !ends_with_pos(x));
    let mut own: Option<usize> = None;
    if base && let Some(m) = base_np(t, start, sentence, &ctx, doc) {
        doc.mentions.push(m);
        own = Some(doc.mentions.len() - 1);
    }
    // a flat coordination: "John and Mary" are mentions of their own
    let coordination = k.iter().any(|x| leaf(x).is_some_and(|(t, _)| t == "CC"))
        && k.iter().filter(|x| is_np(label(x)) || leaf(x).is_some_and(|(t, _)| t == "PRP" || t.starts_with("NNP"))).count() > 1;
    let mut pos = start;
    let mut last_np: Option<usize> = own;
    for x in k {
        let before = doc.mentions.len();
        match x {
            Node::Leaf(tag, word) if coordination && (tag == "PRP" || tag.starts_with("NNP")) => {
                let m = word_mention(word, tag, pos, sentence, &ctx, doc);
                doc.mentions.push(Mention { conjunct: true, ..m });
            }
            // "his hat": the possessive is a pronoun of its own
            Node::Leaf(tag, word) if tag == "PRP$" && own.is_none_or(|o| doc.mentions[o].kind != Kind::Pronoun) => {
                let c = Ctx { role: Role::Possessor, np_parent: own, ..ctx_same(&ctx) };
                let m = word_mention(word, tag, pos, sentence, &c, doc);
                doc.mentions.push(m);
            }
            Node::Leaf(..) => {}
            _ => {
                let l = label(x);
                let role = if is_np(l) {
                    if ends_with_pos(x) { Role::Possessor } else { ctx.role }
                } else {
                    Role::Other
                };
                let c = Ctx {
                    role,
                    np_parent: if is_np(l) { ctx.np_parent } else { last_np.or(ctx.np_parent) },
                    relative_head: if l == "SBAR" { last_np } else { None },
                    conditional: ctx.conditional,
                    clause: ctx.clause,
                    vocative: ctx.vocative && is_np(l),
                };
                walk(x, pos, sentence, c, doc);
                if is_np(l) && !ends_with_pos(x) && doc.mentions.len() > before && !coordination {
                    last_np = Some(before);
                }
                if is_np(l) && coordination && doc.mentions.len() > before && doc.mentions[before].start == pos {
                    doc.mentions[before].conjunct = true;
                }
            }
        }
        pos += width(x);
    }
}

fn base_np(t: &Node, start: usize, sentence: usize, ctx: &Ctx, doc: &Doc) -> Option<Mention> {
    let k = kids(t);
    // the words before any phrase attached below the NP
    let mut core: Vec<(&str, &str)> = Vec::new();
    for x in k {
        match x {
            Node::Leaf(tag, word) => core.push((tag, word)),
            _ if matches!(label(x), "PP" | "SBAR" | "S" | "VP" | "RRC" | "PRN" | "ADVP") => break,
            _ if is_np(label(x)) && ends_with_pos(x) => {
                let mut lv = Vec::new();
                leaves(x, &mut lv);
                core.extend(lv);
            }
            _ => {
                let mut lv = Vec::new();
                leaves(x, &mut lv);
                core.extend(lv);
            }
        }
    }
    while matches!(core.last(), Some((tag, _)) if matches!(*tag, "," | "." | ":" | "POS" | "''" | "``" | "-LRB-" | "-RRB-")) {
        core.pop();
    }
    if core.is_empty() {
        return None;
    }
    let text = core.iter().map(|(_, w)| *w).collect::<Vec<_>>().join(" ");
    if core.len() == 1 && (matches!(core[0].0, "PRP" | "PRP$") || (core[0].0 == "DT" && matches!(core[0].1.to_lowercase().as_str(), "this" | "that" | "these" | "those"))) {
        return Some(word_mention(core[0].1, core[0].0, start, sentence, ctx, doc));
    }
    let coordinated = core.iter().any(|(t, w)| *t == "CC" && matches!(w.to_lowercase().as_str(), "and" | "both"));
    let negative = core.first().is_some_and(|(_, w)| matches!(w.to_lowercase().as_str(), "no" | "none" | "neither" | "nobody" | "nothing"));
    // a name: the run of NNP at the end, with its title
    let names: Vec<&(&str, &str)> = core.iter().filter(|(t, _)| t.starts_with("NNP")).collect();
    if !names.is_empty() && core.iter().all(|(t, _)| t.starts_with("NNP") || matches!(*t, "DT" | "CC" | "JJ" | "CD" | "POS")) {
        let name_text = names.iter().map(|(_, w)| *w).collect::<Vec<_>>().join(" ");
        let first = names[0].1.trim_matches('.').to_lowercase();
        let titled = TITLES.contains(&first.as_str());
        let gender = mentions::gender_of_name(&name_text).map(|g| match g {
            mentions::Gender::Male => Gender::Male,
            mentions::Gender::Female => Gender::Female,
        });
        let class = if titled || gender.is_some() {
            Some(Class::Person)
        } else if names.len() == 1 && lexicon::class(&name_text.to_lowercase()) == Some(Class::Location) {
            Some(Class::Location)
        } else {
            None
        };
        let number = if coordinated || names.iter().any(|(t, _)| *t == "NNPS") { Number::Plural } else { Number::Singular };
        return Some(Mention {
            sentence,
            start,
            end: start + core.len(),
            text,
            head: name_text,
            kind: Kind::Name,
            number,
            person: 3,
            gender,
            class,
            reflexive: false,
            possessive: false,
            role: ctx.role,
            clause: ctx.clause,
            np_parent: ctx.np_parent,
            conjunct: false,
            indefinite: false,
            negative,
            expletive: false,
            antecedent: None,
            candidates: Vec::new(),
        });
    }
    let (ht, hw) = *core.iter().rev().find(|(t, _)| matches!(*t, "NN" | "NNS" | "NNP" | "NNPS"))?;
    let head = hw.to_lowercase();
    let number = if coordinated || ht.ends_with('S') { Number::Plural } else { Number::Singular };
    let det = core.first().map(|(_, w)| w.to_lowercase()).unwrap_or_default();
    let indefinite = matches!(det.as_str(), "a" | "an" | "some" | "any" | "another" | "every" | "each") || !matches!(core[0].0, "DT" | "PRP$" | "POS") && core.len() == 1;
    Some(Mention {
        sentence,
        start,
        end: start + core.len(),
        text,
        kind: Kind::Nominal,
        number,
        person: 3,
        gender: lexicon::gender(&head),
        class: lexicon::class(&head),
        head,
        reflexive: false,
        possessive: false,
        role: ctx.role,
        clause: ctx.clause,
        np_parent: ctx.np_parent,
        conjunct: false,
        indefinite,
        negative,
        expletive: false,
        antecedent: None,
        candidates: Vec::new(),
    })
}

fn word_mention(word: &str, tag: &str, start: usize, sentence: usize, ctx: &Ctx, _doc: &Doc) -> Mention {
    let w = word.to_lowercase();
    if tag.starts_with("NNP") {
        let gender = mentions::gender_of_name(word).map(|g| match g {
            mentions::Gender::Male => Gender::Male,
            mentions::Gender::Female => Gender::Female,
        });
        return Mention {
            sentence,
            start,
            end: start + 1,
            text: word.to_string(),
            head: word.to_string(),
            kind: Kind::Name,
            number: if tag == "NNPS" { Number::Plural } else { Number::Singular },
            person: 3,
            class: if gender.is_some() { Some(Class::Person) } else { None },
            gender,
            reflexive: false,
            possessive: false,
            role: ctx.role,
            clause: ctx.clause,
            np_parent: ctx.np_parent,
            conjunct: false,
            indefinite: false,
            negative: false,
            expletive: false,
            antecedent: None,
            candidates: Vec::new(),
        };
    }
    let person = match w.as_str() {
        "i" | "me" | "my" | "mine" | "myself" | "we" | "us" | "our" | "ours" | "ourselves" => 1,
        "you" | "your" | "yours" | "yourself" | "yourselves" => 2,
        _ => 3,
    };
    let number = match w.as_str() {
        "we" | "us" | "our" | "ours" | "ourselves" | "they" | "them" | "their" | "theirs" | "themselves" | "these" | "those" | "yourselves" => Number::Plural,
        "you" | "your" | "yours" => Number::Unknown,
        _ => Number::Singular,
    };
    let gender = match w.as_str() {
        "he" | "him" | "his" | "himself" => Some(Gender::Male),
        "she" | "her" | "hers" | "herself" => Some(Gender::Female),
        _ => None,
    };
    Mention {
        sentence,
        start,
        end: start + 1,
        text: word.to_string(),
        head: w.clone(),
        kind: Kind::Pronoun,
        number,
        person,
        gender,
        class: None,
        reflexive: w.ends_with("self") || w.ends_with("selves"),
        possessive: tag == "PRP$" || matches!(w.as_str(), "his" | "hers" | "mine" | "yours" | "ours" | "theirs"),
        role: ctx.role,
        clause: ctx.clause,
        np_parent: ctx.np_parent,
        conjunct: false,
        indefinite: false,
        negative: false,
        expletive: false,
        antecedent: None,
        candidates: Vec::new(),
    }
}

// The mention a chain of pronouns ends in.
fn root(doc: &Doc, mut i: usize) -> usize {
    let mut n = 0;
    while let Some(a) = doc.mentions[i].antecedent {
        if a == i || n > 100 {
            break;
        }
        i = a;
        n += 1;
    }
    i
}

fn is_person(m: &Mention) -> bool {
    match m.kind {
        Kind::Name => m.class != Some(Class::Location),
        Kind::Nominal => m.gender.is_some() || m.class == Some(Class::Person),
        Kind::Pronoun => m.gender.is_some() || m.person < 3,
    }
}

fn agrees(p: &Mention, c: &Mention) -> bool {
    let neuter = matches!(p.head.as_str(), "it" | "its" | "itself" | "this" | "that" | "these" | "those");
    let plural = p.number == Number::Plural;
    if plural {
        return c.number == Number::Plural || c.class == Some(Class::Group) || (c.kind == Kind::Pronoun && c.number == Number::Plural);
    }
    if c.number == Number::Plural && c.kind != Kind::Pronoun {
        return false;
    }
    if c.kind == Kind::Pronoun && c.number == Number::Plural {
        return false;
    }
    if neuter {
        if c.kind == Kind::Pronoun {
            return c.gender.is_none() && c.person == 3;
        }
        if is_person(c) {
            return false;
        }
        if c.kind == Kind::Name && c.class != Some(Class::Location) {
            return false;
        }
        return c.class != Some(Class::Time);
    }
    // he, she
    match (p.gender, c.gender) {
        (Some(a), Some(b)) if a != b => return false,
        _ => {}
    }
    match c.kind {
        Kind::Pronoun => c.gender == p.gender,
        Kind::Name => c.class != Some(Class::Location),
        Kind::Nominal => is_person(c) || c.gender.is_some(),
    }
}

fn role_score(r: Role) -> f32 {
    match r {
        Role::Subject => 2.0,
        Role::Object => 1.2,
        Role::Oblique => 0.8,
        Role::Predicate => 0.3,
        Role::Possessor => 0.6,
        Role::Vocative => -5.0,
        Role::Other => 0.8,
    }
}

fn score(doc: &Doc, p: &Mention, ci: usize) -> f32 {
    let c = &doc.mentions[ci];
    let mut s = role_score(c.role);
    let d = p.sentence - c.sentence;
    s += match d {
        0 => 1.5 + if c.clause == p.clause { 0.3 } else { 0.0 },
        1 => 1.0,
        2 => 0.5,
        _ => (0.5 - 0.3 * (d - 2) as f32).max(-3.0),
    };
    if c.indefinite && doc.clauses[c.clause].conditional {
        s -= 1.5;
    }
    if c.kind == Kind::Pronoun {
        s -= 0.2;
    }
    if c.kind == Kind::Name && p.gender.is_some() {
        s += 0.3;
        if c.gender == p.gender {
            s += 1.0;
        }
    }
    if c.kind == Kind::Nominal && p.gender.is_some() && c.gender == p.gender {
        s += 0.5;
    }
    if c.role == p.role && c.role != Role::Other {
        s += 0.3;
    }
    s
}

pub fn resolve(doc: &mut Doc) {
    for i in 0..doc.mentions.len() {
        let p = doc.mentions[i].clone();
        if p.kind != Kind::Pronoun || p.person != 3 || p.expletive {
            continue;
        }
        // the subject of the pronoun's clause, or of the clause an
        // infinitive or participle hangs on
        let mut own_subject = None;
        let mut cl = Some(p.clause);
        while let Some(c) = cl {
            if let Some(s) = doc.clauses[c].subject {
                own_subject = Some(s).filter(|&s| s != i);
                break;
            }
            cl = doc.clauses[c].parent;
        }
        let mut cands: Vec<(usize, f32)> = Vec::new();
        if p.reflexive {
            if let Some(s) = own_subject {
                let m = &doc.mentions[s];
                if m.kind != Kind::Pronoun || m.antecedent.is_some() || m.person < 3 {
                    cands.push((s, 1.0));
                }
            }
        } else {
            let rel_head = doc.clauses[p.clause].relative_head;
            for j in (0..i).rev() {
                let c = &doc.mentions[j];
                if c.conjunct || c.negative || c.expletive || c.role == Role::Vocative {
                    continue;
                }
                if c.kind == Kind::Pronoun && (c.person != 3 || c.antecedent.is_none()) {
                    continue;
                }
                if !p.possessive && (Some(j) == own_subject || Some(j) == p.np_parent || Some(j) == rel_head) {
                    continue;
                }
                if !agrees(&p, c) {
                    continue;
                }
                if p.sentence - c.sentence > 30 {
                    break;
                }
                cands.push((j, score(doc, &p, j)));
            }
        }
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let m = &mut doc.mentions[i];
        m.candidates = cands;
        m.antecedent = m.candidates.first().map(|&(j, _)| j);
        if let Some(a) = m.antecedent {
            let r = root(doc, a);
            doc.mentions[i].antecedent = Some(r);
        }
    }
}

/// The result in the form of the first resolver, for the tools that
/// consume it: each pronoun carries its candidates, best first, named by
/// the mention a pronoun chain ends in.
pub fn to_mentions(doc: &Doc) -> Vec<mentions::Mention> {
    doc.mentions
        .iter()
        .map(|m| {
            let mut seen = Vec::new();
            let candidates = m
                .candidates
                .iter()
                .filter_map(|&(j, s)| {
                    let r = root(doc, j);
                    if seen.contains(&r) {
                        return None;
                    }
                    seen.push(r);
                    let c = &doc.mentions[r];
                    Some(mentions::Candidate { sentence: c.sentence, start: c.start, end: c.end, text: c.text.clone(), score: s, span: None })
                })
                .collect();
            mentions::Mention {
                sentence: m.sentence,
                start: m.start,
                end: m.end,
                text: m.text.clone(),
                kind: match m.kind {
                    Kind::Name => mentions::Kind::Name,
                    Kind::Nominal => mentions::Kind::Nominal,
                    Kind::Pronoun => mentions::Kind::Pronoun,
                },
                head: m.head.clone(),
                number: match m.number {
                    Number::Singular => mentions::Number::Singular,
                    Number::Plural => mentions::Number::Plural,
                    Number::Unknown => mentions::Number::Unknown,
                },
                subject: m.role == Role::Subject,
                span: None,
                conjunct: m.conjunct,
                locative: false,
                possessor: m.role == Role::Possessor,
                speaker: false,
                motion: false,
                oblique: m.role == Role::Oblique,
                predicate: m.role == Role::Predicate,
                mark_before: 0,
                last_mark: 0,
                candidates,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::treebank::parse;

    fn doc(trees: &[&str]) -> Doc {
        let trees: Vec<Node> = trees.iter().map(|t| parse(t).unwrap()).collect();
        analyze(&trees)
    }

    fn answer(d: &Doc, sentence: usize, word: &str) -> String {
        let p = d.mentions.iter().find(|m| m.sentence == sentence && m.kind == Kind::Pronoun && m.text.eq_ignore_ascii_case(word)).unwrap_or_else(|| panic!("{:?}", d.mentions.iter().map(|m| (m.sentence, m.text.clone(), m.kind)).collect::<Vec<_>>()));
        p.antecedent.map(|a| d.mentions[a].text.clone()).unwrap_or_default()
    }

    #[test]
    fn a_pronoun_is_not_the_subject_of_its_own_clause() {
        let d = doc(&["(S (NP (DT The) (NN light)) (VP (VBD revealed) (NP (PRP it)) (PP (TO to) (NP (DT the) (NN victim)))) (. .))", "(S (NP (NNP Holmes)) (VP (VBD saw) (NP (DT the) (NN snake))) (. .))"]);
        assert_eq!(answer(&d, 0, "it"), "");
        let d = doc(&["(S (NP (NNP Holmes)) (VP (VBD saw) (NP (DT the) (NN snake))) (. .))", "(S (NP (DT The) (NN light)) (VP (VBD revealed) (NP (PRP it)) (PP (TO to) (NP (DT the) (NN victim)))) (. .))"]);
        assert_eq!(answer(&d, 1, "it"), "the snake");
    }

    #[test]
    fn a_reflexive_takes_the_subject_also_when_it_is_a_pronoun() {
        let d = doc(&[
            "(S (NP (DT The) (NN doctor)) (VP (VBD came)) (. .))",
            "(S (NP (PRP He)) (VP (VBD shut) (NP (PRP himself)) (PRT (RP up)) (PP (IN in) (NP (PRP$ his) (NN house)))) (. .))",
        ]);
        assert_eq!(answer(&d, 1, "himself"), "The doctor");
        assert_eq!(answer(&d, 1, "his"), "The doctor");
    }

    #[test]
    fn the_object_of_a_coordinated_verb_is_the_nearest_thing() {
        let d = doc(&[
            "(S (NP (NNP Holmes)) (VP (VBD took) (NP (DT the) (NN lamp))) (. .))",
            "(S (NP (PRP He)) (VP (VP (VBD seized) (NP (DT the) (NN poker))) (CC and) (VP (VBD bent) (NP (PRP it)))) (. .))",
        ]);
        assert_eq!(answer(&d, 1, "it"), "the poker");
    }

    #[test]
    fn the_head_of_the_phrase_is_not_the_antecedent() {
        let d = doc(&[
            "(S (NP (NNP Holmes)) (VP (VBD took) (NP (DT the) (NN chair))) (. .))",
            "(S (NP (PRP He)) (VP (VBD examined) (NP (NP (DT the) (NN seat)) (PP (IN of) (NP (PRP it))))) (. .))",
        ]);
        assert_eq!(answer(&d, 1, "it"), "the chair");
    }

    #[test]
    fn a_relative_clause_does_not_refer_to_its_own_head() {
        let d = doc(&[
            "(S (NP (DT The) (NNS gipsies)) (VP (VBD came)) (. .))",
            "(S (NP (NP (DT the) (NNS handkerchiefs)) (SBAR (WHNP (WDT which)) (S (NP (NP (JJ many)) (PP (IN of) (NP (PRP them)))) (VP (VBP wear))))) (VP (VBD surprised) (NP (PRP me))) (. .))",
        ]);
        assert_eq!(answer(&d, 1, "them"), "The gipsies");
    }

    #[test]
    fn dummy_it_has_no_antecedent() {
        let d = doc(&[
            "(S (NP (NNP Holmes)) (VP (VBD took) (NP (DT the) (NN lamp))) (. .))",
            "(S (NP (PRP It)) (VP (VBZ is) (NP (PRP$ my) (NN impression)) (SBAR (IN that) (S (NP (PRP I)) (VP (VBD heard) (NP (PRP it)))))) (. .))",
            "(S (NP (PRP I)) (VP (VBP take) (NP (PRP it)) (SBAR (IN that) (S (NP (PRP you)) (VP (VBP are) (ADJP (JJ right)))))) (. .))",
            "(S (NP (PRP It)) (VP (VBD was) (NP (NP (DT a) (NN sight)) (SBAR (WHNP (WDT which)) (S (VP (VBD met) (NP (PRP$ our) (NNS eyes))))))) (. .))",
        ]);
        let its: Vec<&Mention> = d.mentions.iter().filter(|m| m.kind == Kind::Pronoun && m.head == "it").collect();
        assert_eq!(its.len(), 4);
        assert!(its[0].expletive && its[2].expletive && its[3].expletive);
        assert!(!its[1].expletive);
    }

    #[test]
    fn vocatives_and_negatives_are_not_antecedents() {
        let d = doc(&[
            "(S (NP (PRP$ My) (NN sister)) (VP (VBD screamed)) (. .))",
            "(NP (NNP Helen) (. !))",
            "(S (NP (DT No) (NN servant)) (VP (VBD came)) (. .))",
            "(S (NP (PRP She)) (VP (VBD died)) (. .))",
        ]);
        assert_eq!(answer(&d, 3, "she"), "My sister");
    }

    #[test]
    fn a_person_noun_from_the_lexicon() {
        let d = doc(&[
            "(S (NP (DT The) (NN coroner)) (VP (VBD gave) (NP (DT an) (NN answer))) (. .))",
            "(S (NP (PRP He)) (VP (VBD left)) (. .))",
        ]);
        assert_eq!(answer(&d, 1, "he"), "The coroner");
    }
}
