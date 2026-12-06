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
//! Between the two, `quotes` finds direct speech: which mentions are inside
//! which quote, who speaks it (the subject of a verb of speaking outside
//! the marks, or the other party of a two-way conversation) and who is
//! spoken to (a vocative inside the quote, or the other speakers around).
//! Inside a quote, the speaker and the addressees are not what a third
//! person pronoun refers to.
//!
//! Mentions are gathered into entities as the text is read: a name joins
//! the entity of the same name, a definite description the entity last
//! described by that noun (or, for "the woman", the last female person),
//! an apposition or a predicate nominal the entity it is predicated of,
//! and a resolved pronoun the entity of its antecedent. Gender, personhood
//! and how much the text has talked about something are then properties
//! of the entity, not of one mention.
//!
//! The noun lexicon (`crate::lexicon`) says what a common noun names.
//! Clause antecedents are not here yet.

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
    // a relative clause: the mention it modifies, and the words of the
    // whole phrase that mention heads
    pub relative_head: Option<usize>,
    pub relative_span: Option<(usize, usize)>,
    pub verb: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Quote {
    pub start: (usize, usize),
    // sentence and word after the closing mark; the last sentence if the
    // quote is never closed
    pub end: (usize, usize),
    pub parent: Option<usize>,
    pub speaker: Option<usize>,
    pub addressees: Vec<usize>,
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
    // "it" that stands for what was said, not for a thing: "it is for the
    // best", "it must be so", "think of it all"
    pub clausal: bool,
    // the innermost quote the mention is inside
    pub quote: Option<usize>,
    // the subject of a verb of speaking
    pub speaker: bool,
    // in a phrase that is a direct part of its clause but not of the verb
    // phrase: a fronted "To Holmes" or "In his eyes"
    pub fronted: bool,
    // "he placed it beside him": after a preposition of place, where the
    // pronoun may be the subject itself
    pub locative: bool,
    // the preposition the mention stands after, if any
    pub prep: Option<String>,
    // "my friend Sherlock Holmes", "his son, my stepfather": the mention
    // this one stands in apposition to
    pub apposed_to: Option<usize>,
    pub entity: Option<usize>,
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
    pub quotes: Vec<Quote>,
    // genders learnt for names: "Holmes ... he" makes Holmes male
    pub genders: Vec<(String, Gender)>,
    pub entities: Vec<Entity>,
    // the entity of "I" outside all quotes
    pub narrator: Option<usize>,
    // the first sentence of each paragraph
    pub paragraphs: Vec<usize>,
    // the sentences that end with a colon, announcing what follows
    pub announcing: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct Entity {
    pub mentions: Vec<usize>,
}

/// `paragraphs` lists the index of the first sentence of each paragraph;
/// a quote left open at the end of a paragraph closes there unless the
/// next paragraph opens with the same mark. Pass an empty slice when the
/// paragraphs are not known.
pub fn analyze(trees: &[Node], paragraphs: &[usize]) -> Doc {
    let mut doc = Doc { paragraphs: paragraphs.to_vec(), ..Doc::default() };
    let mut open: Vec<(String, usize)> = Vec::new();
    for (i, t) in trees.iter().enumerate() {
        let t = expand(t);
        extract(&t, i, &mut doc);
        quotes(&t, i, paragraphs.contains(&i), &mut open, &mut doc);
        let mut lv = Vec::new();
        leaves(&t, &mut lv);
        if lv.iter().rev().find(|(t, _)| !matches!(*t, "''" | "``")).is_some_and(|(_, w)| *w == ":") {
            doc.announcing.push(i);
        }
    }
    for q in &mut doc.quotes {
        if q.end == (usize::MAX, 0) {
            q.end = (trees.len(), 0);
        }
    }
    // speakers given by a pronoun ("said he") are known only once the
    // pronoun is resolved, so resolution runs twice
    for _ in 0..2 {
        doc.genders.clear();
        attribute(&mut doc);
        resolve(&mut doc);
    }
    doc
}

const PLURAL_PRONOUNS: &[&str] = &["they", "them", "their", "theirs", "themselves"];

// Coordinated noun phrases of a tree, as word spans [start, end), whose
// conjuncts name people or things: "the cab and the landau", not "pain and
// fear" (nothing a "they" in a story would mean).
fn coordinations(t: &Node, at: &mut usize, out: &mut Vec<(usize, usize)>) {
    match t {
        Node::Leaf(..) => *at += 1,
        Node::Phrase(l, kids) => {
            let start = *at;
            for k in kids {
                coordinations(k, at, out);
            }
            let is_np = l.split("::").any(|p| p == "NP");
            let joined = kids.iter().any(|k| matches!(k, Node::Leaf(t, _) if t == "CC"));
            let head = |k: &Node| -> Option<String> {
                match k {
                    Node::Leaf(t, w) if t.starts_with("NN") => Some(w.to_lowercase()),
                    Node::Phrase(l, kk) if l.split("::").any(|p| p == "NP") => kk.iter().rev().find_map(|x| match x {
                        Node::Leaf(t, w) if t.starts_with("NN") => Some(w.to_lowercase()),
                        _ => None,
                    }),
                    _ => None,
                }
            };
            let abstract_conjunct = kids.iter().filter_map(head).any(|w| lexicon::class(&lexicon::singular(&w)) == Some(Class::Abstract));
            // the conjuncts are nouns or noun phrases, not "a child of forty,
            // or thereabouts"; a clause or phrase after them may modify the
            // whole
            let nouns_only = kids.iter().all(|k| match k {
                Node::Leaf(t, _) => t.starts_with("NN") || matches!(t.as_str(), "CC" | "," | ":" | "DT" | "JJ" | "PRP$" | "POS" | "CD"),
                Node::Phrase(l, _) => !matches!(l.split("::").next().unwrap_or(""), "ADVP" | "ADJP" | "S" | "VP"),
            });
            if is_np && joined && !abstract_conjunct && nouns_only {
                out.push((start, *at));
            }
        }
    }
}

/// Analysis over several readings of each sentence (best first, as
/// `Parser::parse_readings` gives them). The best reading is kept unless
/// another one gives a plural pronoun within the next three sentences an
/// antecedent the best one cannot: a coordination of people or things that
/// only that reading has ("The cab and the landau with their steaming
/// horses": with the phrase attached to the landau, "their" is inside the
/// coordination and cannot point to it), while no other pronoun nearby
/// changes its antecedent. A reading is not taken for scoring better, only
/// for making a plural pronoun agree. Returns the analysis and, for each
/// sentence, the reading taken.
pub fn analyze_readings(readings: &[Vec<Node>], paragraphs: &[usize]) -> (Doc, Vec<usize>) {
    const WINDOW: usize = 3;
    let mut trees: Vec<Node> = readings.iter().map(|r| r[0].clone()).collect();
    let mut chosen = vec![0; trees.len()];
    let antecedents = |doc: &Doc| -> std::collections::HashMap<(usize, usize), Option<(usize, usize, usize)>> {
        to_mentions(doc)
            .into_iter()
            .filter(|m| m.kind == mentions::Kind::Pronoun)
            .map(|m| ((m.sentence, m.start), m.candidates.first().map(|c| (c.sentence, c.start, c.end))))
            .collect()
    };
    let base = analyze(&trees, paragraphs);
    let before = antecedents(&base);
    let plural: Vec<(usize, usize)> = base
        .mentions
        .iter()
        .filter(|m| m.kind == Kind::Pronoun && PLURAL_PRONOUNS.contains(&m.text.to_lowercase().as_str()))
        .map(|m| (m.sentence, m.start))
        .collect();
    let mut changed = false;
    for s in 0..trees.len() {
        if !plural.iter().any(|(ps, _)| (s..=s + WINDOW).contains(ps)) {
            continue;
        }
        let mut old = Vec::new();
        coordinations(&readings[s][0], &mut 0, &mut old);
        for (r, alt) in readings[s].iter().enumerate().skip(1) {
            let mut new = Vec::new();
            coordinations(alt, &mut 0, &mut new);
            new.retain(|x| !old.contains(x));
            if new.is_empty() {
                continue;
            }
            trees[s] = alt.clone();
            let after = antecedents(&analyze(&trees, paragraphs));
            let mut agrees = false;
            let mut elsewhere = false;
            for (k, v) in &after {
                if !(s..=s + WINDOW).contains(&k.0) || before.get(k) == Some(v) {
                    continue;
                }
                match v {
                    // the coordination may not hold the pronoun itself
                    Some((cs, ci, cj)) if *cs == s && new.contains(&(*ci, *cj)) && plural.contains(k) && !(k.0 == s && (*ci..*cj).contains(&k.1)) => agrees = true,
                    _ => elsewhere = true,
                }
            }
            if agrees && !elsewhere {
                chosen[s] = r;
                changed = true;
                break;
            }
            trees[s] = readings[s][0].clone();
        }
    }
    let doc = if changed { analyze(&trees, paragraphs) } else { base };
    (doc, chosen)
}

const SPEECH_VERBS: &[&str] = &[
    "said", "says", "say", "answered", "replied", "asked", "cried", "remarked", "observed", "continued", "added", "exclaimed",
    "murmured", "whispered", "shouted", "returned", "explained", "inquired", "demanded", "interrupted", "muttered", "declared",
    "announced", "told", "began", "suggested", "repeated", "called", "yelled", "snarled", "laughed", "sighed", "gasped",
    "screamed", "roared", "growled", "pleaded", "protested", "retorted", "responded", "insisted", "urged", "groaned", "sobbed",
    "stammered", "ejaculated", "rejoined", "resumed", "pursued", "echoed", "mused", "ventured", "hissed", "chuckled",
];

// Quote marks in the sentence, in order, carrying the open quotes over
// from the sentence before: a paragraph that carries on a speech opens
// a quote again without closing the previous one. Every mention gets the
// innermost quote it is inside.
fn quotes(t: &Node, sentence: usize, paragraph: bool, open: &mut Vec<(String, usize)>, doc: &mut Doc) {
    let mut lv = Vec::new();
    leaves(t, &mut lv);
    let first = doc.mentions.iter().position(|m| m.sentence == sentence).unwrap_or(doc.mentions.len());
    // a new paragraph closes what the last one left open, unless it
    // carries the speech on with the same mark
    if paragraph && sentence > 0 {
        let carried = lv.first().filter(|(tag, _)| *tag == "``").map(|(_, w)| if w.contains('\'') { "'" } else { "\"" });
        while let Some((k, q)) = open.last() {
            if carried == Some(k.as_str()) {
                break;
            }
            doc.quotes[*q].end = (sentence, 0);
            open.pop();
        }
    }
    for (pos, (tag, word)) in lv.iter().enumerate() {
        let w = word.trim_matches(|c: char| c != '"' && c != '\'');
        let mark = match *tag {
            "``" => 1,
            "''" => 2,
            _ => continue,
        };
        let kind = if w.contains('\'') { "'" } else { "\"" }.to_string();
        if mark == 1 {
            // the same mark again on a new paragraph continues the speech
            if let Some(&(_, q)) = open.last()
                && open.last().unwrap().0 == kind
                && pos == 0
                && doc.quotes[q].start.0 < sentence
            {
                continue;
            }
            let parent = open.last().map(|&(_, q)| q);
            doc.quotes.push(Quote { start: (sentence, pos), end: (usize::MAX, 0), parent, speaker: None, addressees: Vec::new() });
            open.push((kind, doc.quotes.len() - 1));
        } else if let Some(i) = open.iter().rposition(|(k, _)| *k == kind) {
            let (_, q) = open.remove(i);
            doc.quotes[q].end = (sentence, pos + 1);
        }
    }
    for m in &mut doc.mentions[first..] {
        m.quote = doc
            .quotes
            .iter()
            .enumerate()
            .rev()
            .find(|(_, q)| q.start <= (sentence, m.start) && (sentence, m.start) < q.end)
            .map(|(i, _)| i);
    }
}

fn same_paragraph(doc: &Doc, a: usize, b: usize) -> bool {
    let (a, b) = (a.min(b), a.max(b));
    !doc.paragraphs.iter().any(|&p| a < p && p <= b)
}

// Is the mention inside the quote, directly or inside a quote nested in it.
fn inside(doc: &Doc, m: &Mention, q: usize) -> bool {
    let mut cur = m.quote;
    while let Some(c) = cur {
        if c == q {
            return true;
        }
        cur = doc.quotes[c].parent;
    }
    false
}

// Who speaks each quote and who is spoken to.
fn attribute(doc: &mut Doc) {
    let n = doc.quotes.len();
    // which quotes got their speaker from a verb of speaking
    let mut attributed: Vec<bool> = Vec::new();
    for q in 0..n {
        let (a, b) = (doc.quotes[q].start.0, doc.quotes[q].end.0);
        // the subject of a verb of speaking in the quote's sentences,
        // outside the quote; a pronoun subject counts once resolved
        let named = doc
            .mentions
            .iter()
            .enumerate()
            .filter(|(_, m)| m.speaker && m.sentence >= a && m.sentence <= b && !inside(doc, m, q))
            .find_map(|(i, m)| match m.kind {
                Kind::Pronoun if m.person == 3 => m.antecedent,
                // "I gasped": the narrator speaks; inside a quote, the one
                // telling the story
                Kind::Pronoun if m.person == 1 && m.number != Number::Plural => match m.quote {
                    None => Some(i),
                    Some(pq) => doc.quotes[pq].speaker,
                },
                Kind::Pronoun => None,
                _ => Some(i),
            })
            // "he whispered into my ear the words:" and the quote in the
            // next paragraph
            .or_else(|| {
                let prev = a.checked_sub(1)?;
                if !doc.announcing.contains(&prev) {
                    return None;
                }
                doc.mentions.iter().enumerate().filter(|(_, m)| m.speaker && m.sentence == prev && m.quote.is_none()).find_map(|(i, m)| match m.kind {
                    Kind::Pronoun if m.person == 3 => m.antecedent,
                    Kind::Pronoun if m.person == 1 && m.number != Number::Plural => Some(i),
                    Kind::Pronoun => None,
                    _ => Some(i),
                })
            });
        // a vocative inside the quote names who is spoken to
        let mut addressees: Vec<usize> = doc
            .mentions
            .iter()
            .enumerate()
            .filter(|(_, m)| (m.role == Role::Vocative || (m.person == 2 && m.kind == Kind::Nominal)) && m.quote == Some(q))
            .map(|(i, _)| i)
            .collect();
        let goes_on = q > 0
            && named.is_none()
            && doc.quotes[q - 1].parent == doc.quotes[q].parent
            && attributed[q - 1]
            && same_paragraph(doc, doc.quotes[q - 1].end.0, doc.quotes[q].start.0)
            && doc.quotes[q].start.0 <= doc.quotes[q - 1].end.0 + 1;
        attributed.push(named.is_some());
        let speaker = match named {
            Some(s) => Some(s),
            None if goes_on => doc.quotes[q - 1].speaker,
            None => {
                // two people talking in turns: the speaker before the last
                // one; a note that "says" something is not in the talk, and
                // a talk retold inside a quote is a talk of its own
                let talks = |p: usize| {
                    doc.quotes[p].speaker.filter(|&s| {
                        doc.quotes[p].parent == doc.quotes[q].parent
                            && doc.quotes[q].start.0 - doc.quotes[p].end.0 <= TALK_GAP
                            && is_person(&doc.mentions[s])
                    })
                };
                let last = (0..q).rev().find_map(talks);
                let before = (0..q).rev().filter_map(talks).find(|&s| last.is_some_and(|l| !same(doc, l, s)));
                let last_quote = (0..q).rev().find(|&p| talks(p).is_some());
                let last_addressee = last_quote.and_then(|p| doc.quotes[p].addressees.first().copied());
                // "You did it nicely, Doctor": the one called by name
                // answers, also when the speaker went on in another quote
                let called = last_quote.and_then(|lp| {
                    (0..=lp).rev().take_while(|&p| talks(p).is_some_and(|s| last.is_some_and(|l| same(doc, l, s)))).find_map(|p| {
                        doc.quotes[p].addressees.iter().copied().find(|&a| (doc.mentions[a].role == Role::Vocative || doc.mentions[a].person == 2) && doc.mentions[a].quote == Some(p))
                    })
                });
                // whoever is called by name inside the quote is not saying it
                let own: Vec<usize> = addressees.iter().copied().filter(|&a| doc.mentions[a].role == Role::Vocative || doc.mentions[a].person == 2).collect();
                let not_own = |s: Option<usize>| s.filter(|&s| !own.iter().any(|&a| same(doc, a, s)));
                // "I nodded to show that I had heard." and the other goes on:
                // a turn taken in narration between the quotes is a turn
                let turned = |who: usize| {
                    last_quote.is_some_and(|lp| {
                        doc.mentions.iter().any(|m| {
                            m.quote.is_none()
                                && m.role == Role::Subject
                                && !m.speaker
                                && m.sentence > doc.quotes[lp].end.0
                                && m.sentence < doc.quotes[q].start.0
                                && m.kind == Kind::Pronoun
                                && m.person == 1
                                && doc.mentions[who].person == 1
                        })
                    })
                };
                match (last, before, last_addressee) {
                    (Some(_), _, _) if called.is_some() => called,
                    (Some(l), Some(b), _) if turned(b) => Some(l),
                    (Some(l), Some(b), _) => not_own(Some(b)).or_else(|| not_own(Some(l))),
                    // one speaker so far: the person spoken to answers,
                    // or the same speaker goes on
                    (Some(l), None, Some(a)) if turned(a) => Some(l),
                    (Some(l), None, Some(a)) => not_own(Some(a)).or_else(|| not_own(Some(l))),
                    (Some(l), None, None) => not_own(Some(l)),
                    _ => None,
                }
            }
        };
        // the same speaker going on talks to the same people
        if addressees.is_empty()
            && q > 0
            && let (Some(a), Some(b)) = (speaker, doc.quotes[q - 1].speaker)
            && same(doc, a, b)
        {
            addressees = doc.quotes[q - 1].addressees.clone();
        }
        // the other speakers of the last few quotes are spoken to
        for p in (0..q).rev().filter(|&p| doc.quotes[p].parent == doc.quotes[q].parent).take(4) {
            if let Some(s) = doc.quotes[p].speaker
                && is_person(&doc.mentions[s])
                && speaker.is_none_or(|sp| !same(doc, sp, s))
                && !addressees.iter().any(|&x| same(doc, x, s))
            {
                addressees.push(s);
            }
        }
        addressees.retain(|&a| {
            !doc.mentions.iter().enumerate().any(|(i, m)| {
                m.quote == Some(q) && m.kind != Kind::Pronoun && m.role != Role::Vocative && m.person == 3 && same(doc, i, a)
            })
        });
        doc.quotes[q].speaker = speaker;
        doc.quotes[q].addressees = addressees;
    }
}

// Two mentions that name the same thing, as far as pronoun chains and
// identical names tell.
fn same(doc: &Doc, a: usize, b: usize) -> bool {
    if let (Some(x), Some(y)) = (doc.mentions[a].entity, doc.mentions[b].entity) {
        return x == y;
    }
    let (a, b) = (root(doc, a), root(doc, b));
    if a == b {
        return true;
    }
    let (x, y) = (&doc.mentions[a], &doc.mentions[b]);
    x.kind == Kind::Name && y.kind == Kind::Name && mentions::same_name(&x.head, &y.head)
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
// prepositions that put a thing somewhere; "to" and "from" are left out,
// because one goes to a person as well as to a town
const PLACE_PREPOSITIONS: &[&str] = &["in", "at", "into", "near", "through", "across", "within", "beside", "behind", "beyond", "outside", "inside", "around", "round", "along", "past", "onto"];
const OUTCRY: &[&str] = &["god", "heavens", "heaven", "goodness", "gracious", "lord"];

const PLACE_WORDS: &[&str] = &[
    "avenue", "street", "road", "lodge", "square", "park", "wood", "lane", "hall", "house", "inn", "hotel", "station", "bridge",
    "castle", "court", "place", "terrace", "gardens", "mews", "row", "church", "temple", "abbey", "manor", "cross", "circus",
    "crescent", "villa", "cottage", "farm", "mill", "hill", "lake", "river", "bay", "island", "street", "city", "town", "village",
];

const SPATIAL_PREPOSITIONS: &[&str] = &[
    "on", "upon", "in", "into", "at", "over", "under", "beneath", "through", "round", "around", "across", "inside", "within",
    "behind", "beside", "near", "onto", "off", "along", "past", "beyond", "below", "above", "against", "towards", "toward",
];

const APPROACH_VERBS: &[&str] = &["draw", "drew", "drawn", "step", "stepped", "get", "got", "lead", "led", "bring", "brought", "take", "took", "turn", "turned", "point", "pointed"];

const HANDLING_VERBS: &[&str] = &[
    "see", "sees", "saw", "seen", "look", "looked", "examine", "examined", "touch", "touched", "take", "takes", "took", "taken",
    "hold", "held", "open", "opened", "close", "closed", "shut", "throw", "threw", "thrown", "pick", "picked", "carry", "carried",
    "put", "place", "placed", "lift", "lifted", "draw", "drew", "drawn", "push", "pushed", "pull", "pulled", "strike", "struck",
    "break", "broke", "broken", "bend", "bent", "cross", "crossed", "enter", "entered", "climb", "climbed", "wear", "wore", "worn",
    "stare", "stared", "watch", "watched", "reach", "reached", "drop", "dropped", "light", "lit", "lighted", "fasten", "fastened",
    "cut", "tear", "tore", "torn", "fold", "folded", "hang", "hung", "lay", "laid", "set", "seize", "seized", "grasp", "grasped",
];

const LOCATIVE_PREPOSITIONS: &[&str] = &["beside", "behind", "near", "around", "round", "before", "beneath", "below", "above", "under", "beyond", "opposite"];

const MOTION_VERBS: &[&str] = &[
    "go", "goes", "went", "gone", "going", "come", "comes", "came", "coming", "drive", "drives", "drove", "driven", "driving",
    "walk", "walks", "walked", "walking", "ride", "rides", "rode", "ridden", "riding", "travel", "travels", "travelled",
    "traveled", "travelling", "return", "returns", "returned", "returning", "hurry", "hurried", "run", "ran", "running",
    "start", "started", "set", "move", "moved", "proceed", "proceeded", "journey", "journeyed", "fly", "flew", "sail", "sailed",
    "rattle", "rattled", "escape", "escaped", "flee", "fled", "wander", "wandered", "pass", "passed", "cross", "crossed",
];
const ARRIVE_VERBS: &[&str] = &["reach", "reaches", "reached", "reaching", "enter", "enters", "entered", "entering"];
// name particles: "Clotilde Lothman von Saxe-Meningen"
const PARTICLES: &[&str] = &["von", "van", "de", "da", "di", "del", "della", "la", "le", "du", "of", "y"];
const TITLES: &[&str] = &["mr", "mrs", "ms", "miss", "dr", "sir", "lady", "lord", "prof", "professor", "captain", "colonel", "major", "general", "king", "queen", "prince", "princess"];

// An NP after a comma that could be an address: a bare name ("Watson",
// "Miss Stoner"), a person noun with no article ("sir"), or "my dear
// fellow".
fn looks_vocative(t: &Node) -> bool {
    let mut lv = Vec::new();
    leaves(t, &mut lv);
    lv.retain(|(tag, _)| !matches!(*tag, "," | "." | ":" | "``" | "''"));
    if lv.is_empty() {
        return false;
    }
    // "Yesterday." is an answer, "nee Adler" a signature, "Serpentine
    // Avenue" a place
    if lv.iter().all(|(tag, w)| tag.starts_with("NNP") && w.chars().next().is_some_and(|c| c.is_uppercase())) {
        let last = lv[lv.len() - 1].1.to_lowercase();
        if PLACE_WORDS.contains(&last.as_str()) || OUTCRY.contains(&last.as_str()) {
            return false;
        }
        return lv.len() > 1 || !matches!(lexicon::class(&last), Some(Class::Time) | Some(Class::Abstract) | Some(Class::Other) | Some(Class::Location));
    }
    if lv.len() == 1 && lexicon::is_person(lv[0].1) {
        return true;
    }
    if OUTCRY.contains(&lv[lv.len() - 1].1.to_lowercase().as_str()) {
        return false;
    }
    lv.len() >= 2
        && (lv[0].1.eq_ignore_ascii_case("my") || lv[0].1.eq_ignore_ascii_case("old"))
        && (lv[1].1.eq_ignore_ascii_case("dear") || lexicon::is_person(lv[lv.len() - 1].1))
}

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
    let nps: Vec<usize> = k.iter().take(vp.unwrap_or(k.len())).enumerate().filter(|(_, x)| is_np(label(x))).map(|(i, _)| i).collect();
    // "Watson, you see": a name set off by a comma before the subject is
    // an address, not the subject
    let comma = |i: usize| i < k.len() && leaf(&k[i]).is_some_and(|(t, _)| t == ",");
    // "The instant that we heard it, Holmes sprang": a phrase of time in
    // front is when, and the name after it is the subject
    let time_np = |i: usize| {
        let mut lv = Vec::new();
        leaves(&k[i], &mut lv);
        lv.iter().find(|(t, _)| matches!(*t, "NN" | "NNS")).is_some_and(|(_, w)| lexicon::class(&w.to_lowercase()) == Some(Class::Time))
    };
    let adjunct = |i: usize| time_np(i) && nps.iter().any(|&j| j > i);
    let address = |i: usize| {
        looks_vocative(&k[i]) && ((i > 0 && comma(i - 1) && !nps.iter().any(|&j| j < i && adjunct(j))) || (comma(i + 1) && (nps.len() > 1 || vp.is_none())))
    };
    // "said Holmes, springing to his feet", '"I believe?" said she': the
    // one who speaks comes right after a bare verb of speaking
    let bare = |v: usize| {
        kids(&k[v]).iter().all(|x| leaf(x).is_some_and(|(t, _)| t.starts_with("VB") || t == "RB"))
            && verb(&k[v]).is_some_and(|w| SPEECH_VERBS.contains(&w.as_str()))
    };
    if let Some(v) = (0..k.len()).find(|&v| label(&k[v]) == "VP" && bare(v) && k.get(v + 1).is_some_and(|x| is_np(label(x)))) {
        return Some(v + 1);
    }
    let before = nps.iter().copied().find(|&i| !address(i) && !adjunct(i));
    if before.is_some() {
        return before;
    }
    if let Some(v) = vp
        && label(c) == "SINV"
    {
        return k.iter().skip(v + 1).position(|x| is_np(label(x))).map(|p| p + v + 1);
    }
    None
}

fn is_it(t: &Node) -> bool {
    let mut lv = Vec::new();
    leaves(t, &mut lv);
    lv.len() == 1 && lv[0].1.eq_ignore_ascii_case("it")
}

fn is_reflexive(t: &Node) -> bool {
    let mut lv = Vec::new();
    leaves(t, &mut lv);
    lv.len() == 1 && lv[0].0 == "PRP" && (lv[0].1.ends_with("self") || lv[0].1.ends_with("selves"))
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

// Predicates that are said of a state of affairs, not of a thing.
const CLAUSAL_ADJ: &[&str] = &[
    "true", "false", "so", "possible", "impossible", "likely", "unlikely", "probable", "certain", "clear", "evident", "obvious",
    "strange", "odd", "curious", "enough", "over", "done", "right", "wrong", "best", "worst", "natural", "necessary", "useless",
    "well", "better", "worse", "plain", "all",
];
const CLAUSAL_NOUN: &[&str] = &["pity", "shame", "wonder", "matter", "fact", "truth", "question", "best", "worst", "same", "all"];
// Verbs whose "of it", "about it", "upon it" is about what was said.
const CLAUSAL_VERB: &[&str] = &[
    "think", "thought", "thinks", "know", "knew", "knows", "speak", "spoke", "talk", "talked", "hear", "heard", "tell", "told",
    "say", "said", "believe", "believed", "doubt", "doubted", "depend", "depended", "depends", "sure", "certain", "read",
    "remember", "remembered", "forget", "forgot", "mention", "mentioned", "understand", "understood", "see", "saw",
];

// "it is for the best", "it must be so", "it is true": a copula whose
// predicate is said of a state of affairs
fn clausal_subject(c: &Node) -> bool {
    let k = kids(c);
    let Some(s) = subject_child(c) else { return false };
    if !is_it(&k[s]) {
        return false;
    }
    let Some(vp) = k.iter().find(|x| label(x) == "VP") else { return false };
    clausal_vp(vp)
}

fn clausal_vp(vp: &Node) -> bool {
    let k = kids(vp);
    let v = verb(vp).unwrap_or_default();
    if let Some(inner) = k.iter().find(|x| label(x) == "VP")
        && !COPULAS.contains(&v.as_str())
    {
        return clausal_vp(inner);
    }
    if !COPULAS.contains(&v.as_str()) {
        return false;
    }
    for x in k.iter().skip(1) {
        let mut lv = Vec::new();
        leaves(x, &mut lv);
        let words: Vec<String> = lv.iter().map(|(_, w)| w.to_lowercase()).collect();
        match label(x) {
            "ADJP" | "ADVP" => return words.iter().any(|w| CLAUSAL_ADJ.contains(&w.as_str())),
            "PP" => return words.len() >= 2 && matches!(words[0].as_str(), "for" | "of") && words.iter().any(|w| CLAUSAL_NOUN.contains(&w.as_str()) || CLAUSAL_ADJ.contains(&w.as_str())),
            "NP" => {
                let core = kids(x).iter().take_while(|y| !matches!(label(y), "SBAR" | "S" | "PP")).count();
                let mut cl = Vec::new();
                for y in kids(x).iter().take(core) {
                    leaves(y, &mut cl);
                }
                let words: Vec<String> = cl.iter().map(|(_, w)| w.to_lowercase()).collect();
                return words.len() <= 3 && words.iter().any(|w| CLAUSAL_NOUN.contains(&w.as_str()));
            }
            _ if leaf(x).is_some_and(|(t, _)| t == "RB") => continue,
            _ => {}
        }
    }
    false
}

// "think of it", "depend upon it", "what do you think of it all": "it"
// after a preposition of a verb of thinking or saying
fn clausal_object(vp: &Node, pp: &Node) -> bool {
    let v = verb(vp).unwrap_or_default();
    if !CLAUSAL_VERB.contains(&v.as_str()) {
        return false;
    }
    let mut lv = Vec::new();
    leaves(pp, &mut lv);
    lv.len() >= 2 && matches!(lv[0].1.to_lowercase().as_str(), "of" | "about" | "upon" | "on") && lv[1].1.eq_ignore_ascii_case("it")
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
    let complement = k.iter().any(|x| label(x) == "S" || (label(x) == "SBAR" && !adverbial(x)));
    if COPULAS.contains(&v.as_str()) {
        if complement {
            return true;
        }
        for x in k {
            // "it was close upon four": a number with a word of the clock
            if matches!(label(x), "ADJP" | "ADVP" | "PP" | "NP") {
                let mut lv = Vec::new();
                leaves(x, &mut lv);
                if lv.iter().any(|(t, _)| *t == "CD")
                    && lv.iter().any(|(_, w)| matches!(w.to_lowercase().as_str(), "upon" | "past" | "to" | "nearly" | "close" | "half" | "quarter" | "about") || w.contains("o'clock"))
                {
                    return true;
                }
            }
            match label(x) {
                "ADJP" => {
                    let mut lv = Vec::new();
                    leaves(x, &mut lv);
                    if lv.iter().any(|(_, w)| WEATHER.contains(&w.to_lowercase().as_str())) {
                        return true;
                    }
                    // "it is kind of you", "it is possible that": not "it
                    // was full of papers"
                    if kids(x).iter().any(|y| matches!(label(y), "SBAR" | "S")) {
                        return true;
                    }
                    if kids(x).iter().any(|y| of_pronoun(y)) {
                        return true;
                    }
                }
                "NP" => {
                    let mut lv = Vec::new();
                    leaves(x, &mut lv);
                    // cleft or a clause inside the predicate, or a time;
                    // "it was a smart little landau which rattled up" only
                    // describes what "it" is
                    let indefinite = lv.first().is_some_and(|(_, w)| matches!(w.to_lowercase().as_str(), "a" | "an"));
                    if !indefinite && kids(x).iter().any(|y| matches!(label(y), "SBAR" | "S")) {
                        return true;
                    }
                    if kids(x).iter().any(|y| label(y) == "ADJP") && kids(x).iter().any(|y| of_pronoun(y)) {
                        return true;
                    }
                    // "a quarter-past seven", "ten o'clock", "the time of
                    // the year": not "a small one"
                    let clock = |(t, w): &(&str, &str)| {
                        *t == "CD" || *t == "DT" || w.contains("o'clock") || matches!(w.to_lowercase().as_str(), "half" | "quarter" | "past" | "to" | "-")
                    };
                    if lv.iter().all(clock) || lv.iter().any(|(_, w)| w.contains("o'clock") || lexicon::class(w) == Some(Class::Time)) {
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

// "of you" in "kind of you"
fn of_pronoun(y: &Node) -> bool {
    label(y) == "PP" && {
        let mut pl = Vec::new();
        leaves(y, &mut pl);
        pl.len() == 2 && pl[0].1.eq_ignore_ascii_case("of") && pl[1].0 == "PRP"
    }
}

// "before she shot out", "when he came": a clause that says when or
// why, not what
fn adverbial(sbar: &Node) -> bool {
    kids(sbar).first().and_then(leaf).is_some_and(|(t, w)| {
        t == "IN" && !matches!(w.to_lowercase().as_str(), "that" | "whether" | "if" | "for")
    })
}

// "I take it that", "I thought it as well that": an object "it" followed
// by a that-clause in the same VP ("trained it to return" is not one)
fn expletive_object(vp: &Node, at: usize) -> bool {
    let k = kids(vp);
    // "This, I take it, belongs": nothing after "it" at all
    if k.len() == at + 1 && verb(vp).as_deref() == Some("take") {
        return true;
    }
    k.iter().skip(at + 1).find(|x| !matches!(label(x), "ADVP" | "ADJP" | "PRN" | "")).is_some_and(|x| {
        label(x) == "SBAR" && kids(x).first().and_then(leaf).is_some_and(|(_, w)| matches!(w.to_lowercase().as_str(), "that" | "as" | "whether" | "if"))
    })
}

struct Ctx {
    clause: usize,
    role: Role,
    np_parent: Option<usize>,
    conditional: bool,
    relative_head: Option<usize>,
    relative_span: Option<(usize, usize)>,
    vocative: bool,
    fronted: bool,
}

fn extract(t: &Node, sentence: usize, doc: &mut Doc) {
    doc.clauses.push(Clause { sentence, parent: None, subject: None, conditional: false, relative_head: None, relative_span: None, verb: None });
    let root = doc.clauses.len() - 1;
    let ctx = Ctx { clause: root, role: Role::Other, np_parent: None, conditional: false, relative_head: None, relative_span: None, vocative: false, fronted: false };
    // a sentence that is just a name: "Helen!"
    let vocative = is_np(label(t)) && looks_vocative(t);
    walk(t, 0, sentence, Ctx { vocative, ..ctx }, doc);
}

fn walk(t: &Node, start: usize, sentence: usize, ctx: Ctx, doc: &mut Doc) {
    let l = label(t);
    let k = kids(t);
    if k.is_empty() {
        return;
    }
    if is_clause(l) {
        // '"I believe?" said she': the verb of the subject is the one it
        // follows when it comes after a verb
        let subj_at = subject_child(t);
        let vp = subj_at
            .and_then(|s| s.checked_sub(1))
            .map(|v| &k[v])
            .filter(|x| label(x) == "VP")
            .or_else(|| k.iter().find(|x| label(x) == "VP"));
        let verb_word = vp.and_then(verb).or_else(|| verb(t));
        let speech = verb_word.as_deref().is_some_and(|v| SPEECH_VERBS.contains(&v));
        doc.clauses.push(Clause {
            sentence,
            parent: Some(ctx.clause),
            subject: None,
            conditional: ctx.conditional,
            relative_head: ctx.relative_head,
            relative_span: ctx.relative_span,
            verb: verb_word,
        });
        let clause = doc.clauses.len() - 1;
        let subj = subject_child(t);
        if subj.is_none() && k.first().is_some_and(|x| label(x) == "VP") {
            doc.clauses[clause].subject = ctx.relative_head;
        }
        let existential = subj.is_some_and(|s| is_there(&k[s]));
        let dummy = expletive_subject(t);
        let clausal = !dummy && clausal_subject(t);
        let mut pos = start;
        for (i, x) in k.iter().enumerate() {
            let role = if Some(i) == subj && !existential {
                Role::Subject
            } else if is_np(label(x)) && looks_vocative(x) && ((i > 0 && leaf(&k[i - 1]).is_some_and(|(t, _)| t == ",")) || (i + 1 < k.len() && leaf(&k[i + 1]).is_some_and(|(t, _)| t == ","))) {
                Role::Vocative
            } else {
                Role::Other
            };
            let before = doc.mentions.len();
            // "(IN if) (S ...)" without an SBAR around it: the parser drops
            // the SBAR now and then
            let conditional = i > 0
                && leaf(&k[i - 1]).is_some_and(|(_, w)| matches!(w.to_lowercase().as_str(), "if" | "when" | "whether" | "unless" | "whenever"));
            let c = Ctx {
                clause,
                role,
                np_parent: None,
                conditional,
                relative_head: None,
                relative_span: None,
                vocative: role == Role::Vocative,
                fronted: label(x) == "PP",
            };
            if label(x) == "VP" && existential {
                walk_vp(x, pos, sentence, c, true, doc);
            } else {
                walk(x, pos, sentence, c, doc);
            }
            if Some(i) == subj && !existential && doc.mentions.len() > before {
                let m = &mut doc.mentions[before];
                if m.start == pos {
                    doc.clauses[clause].subject = Some(before);
                    m.speaker = speech;
                    if dummy && m.kind == Kind::Pronoun {
                        m.expletive = true;
                    }
                    if clausal && m.kind == Kind::Pronoun {
                        m.clausal = true;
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
                // "as a lover": what something is taken for, not a thing
                let role = if prep == "as" { Role::Predicate } else { Role::Oblique };
                // "more cunning than himself": the one compared is the
                // subject of the clause above
                let clause = match doc.clauses[ctx.clause].parent {
                    Some(up) if matches!(prep.as_str(), "than" | "as") && is_reflexive(x) => up,
                    _ => ctx.clause,
                };
                walk(x, pos, sentence, Ctx { role, np_parent: ctx.np_parent, clause, ..ctx_same(&ctx) }, doc);
                if doc.mentions.len() > before && doc.mentions[before].start == pos {
                    doc.mentions[before].prep = Some(prep.clone());
                    if LOCATIVE_PREPOSITIONS.contains(&prep.as_str()) && doc.mentions[before].kind == Kind::Pronoun {
                        doc.mentions[before].locative = true;
                    }
                }
                // "in Evanston", "Roylott of Stoke Moran": a
                // name with no title and no known gender after a preposition
                // of place, or after "of" behind another name, is a place
                let of_name = prep == "of" && ctx.np_parent.is_some_and(|n| doc.mentions[n].kind == Kind::Name);
                // "drove to Leatherhead": where one goes after a verb of
                // motion
                let motion = matches!(prep.as_str(), "to" | "from" | "towards" | "toward")
                    && doc.clauses[ctx.clause].verb.as_deref().is_some_and(|v| MOTION_VERBS.contains(&v));
                if is_np(label(x)) && (PLACE_PREPOSITIONS.contains(&prep.as_str()) || of_name || motion) && doc.mentions.len() > before {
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
            let mut after_comma = false;
            for x in k {
                let c = Ctx {
                    role: Role::Other,
                    np_parent: None,
                    conditional: conditional || ctx.conditional,
                    relative_head: if wh { ctx.relative_head } else { None },
                    relative_span: if wh { ctx.relative_span } else { None },
                    vocative: after_comma && is_np(label(x)) && looks_vocative(x),
                    ..ctx_same(&ctx)
                };
                walk(x, pos, sentence, c, doc);
                after_comma = leaf(x).is_some_and(|(t, _)| t == ",");
                pos += width(x);
            }
        }
        _ if is_np(l) => walk_np(t, start, sentence, ctx, doc),
        _ => {
            let mut pos = start;
            let mut after_comma = false;
            for x in k {
                let vocative = after_comma && is_np(label(x)) && looks_vocative(x);
                let c = Ctx { role: Role::Other, np_parent: None, relative_head: None, relative_span: None, vocative, ..ctx_same(&ctx) };
                stray_pronoun(x, pos, sentence, &c, doc);
                walk(x, pos, sentence, c, doc);
                after_comma = leaf(x).is_some_and(|(t, _)| t == ",");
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
    Ctx {
        clause: c.clause,
        role: c.role,
        np_parent: c.np_parent,
        conditional: c.conditional,
        relative_head: c.relative_head,
        relative_span: c.relative_span,
        vocative: c.vocative,
        fronted: c.fronted,
    }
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
            } else if i > 0 && leaf(&k[i - 1]).is_some_and(|(t, _)| t == ",") && looks_vocative(x) {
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
        let c = Ctx { role, np_parent: None, relative_head: None, relative_span: None, vocative: role == Role::Vocative, fronted: false, ..ctx_same(&ctx) };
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
            // "reached Leatherhead": where one arrives
            if role == Role::Object && doc.mentions.len() > before && ARRIVE_VERBS.contains(&v.as_str()) {
                let m = &mut doc.mentions[before];
                if m.start == pos && m.kind == Kind::Name && m.class.is_none() && m.gender.is_none() {
                    m.class = Some(Class::Location);
                }
            }
            if role == Role::Object && doc.mentions.len() > before && is_it(x) && expletive_object(t, i) {
                doc.mentions[before].expletive = true;
            }
        }
        if label(x) == "PP" && doc.mentions.len() > before && clausal_object(t, x) {
            for m in &mut doc.mentions[before..] {
                if m.kind == Kind::Pronoun && m.head == "it" {
                    m.clausal = true;
                }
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
        doc.mentions.push(Mention { fronted: ctx.fronted, ..m });
        own = Some(doc.mentions.len() - 1);
    }
    // a flat coordination: "John and Mary" are mentions of their own
    let coordination = k.iter().any(|x| leaf(x).is_some_and(|(t, _)| t == "CC"))
        && k.iter().filter(|x| is_np(label(x)) || leaf(x).is_some_and(|(t, _)| t == "PRP" || t.starts_with("NNP"))).count() > 1;
    let mut pos = start;
    let mut last_np: Option<usize> = own;
    let np_children = k.iter().filter(|x| is_np(label(x)) && !ends_with_pos(x)).count();
    let mut first_np: Option<usize> = None;
    // what stood between the first phrase and this one: nothing or a comma
    // for an apposition, anything else breaks it
    let mut adjacent = true;
    let mut after_comma = false;
    for x in k {
        let before = doc.mentions.len();
        // only in a sentence with no clause: "Dr. Roylott, my stepfather"
        // inside a clause is an apposition
        let address = after_comma && is_np(label(x)) && looks_vocative(x) && doc.clauses[ctx.clause].parent.is_none();
        after_comma = leaf(x).is_some_and(|(t, _)| t == ",");
        if !is_np(label(x)) && !leaf(x).is_some_and(|(t, _)| t == ",") {
            adjacent = false;
        }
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
                    relative_span: if l == "SBAR" && last_np.is_some() { Some((start, pos)) } else { None },
                    conditional: ctx.conditional,
                    clause: ctx.clause,
                    vocative: (ctx.vocative || address) && is_np(l),
                    fronted: ctx.fronted,
                };
                walk(x, pos, sentence, c, doc);
                if is_np(l) && !ends_with_pos(x) && doc.mentions.len() > before && !coordination {
                    let whole = (before..doc.mentions.len()).find(|&g| !doc.mentions[g].conjunct && doc.mentions[g].start == pos && doc.mentions[g].end == pos + width(x));
                    last_np = Some(whole.unwrap_or(before));
                    // two phrases side by side name one thing
                    if doc.mentions[before].start == pos {
                        match first_np {
                            None => first_np = Some(before),
                            Some(f) if np_children == 2 && adjacent && doc.mentions[before].kind != Kind::Pronoun => doc.mentions[before].apposed_to = Some(f),
                            _ => {}
                        }
                    }
                }
                if is_np(l) && coordination && doc.mentions.len() > before && doc.mentions[before].start == pos {
                    doc.mentions[before].conjunct = true;
                }
            }
        }
        pos += width(x);
    }
    // "Holmes and I", "a bed, a shelf and a chair": the group is a mention
    // too, for "they" and "them"
    if coordination && own.is_none() {
        let mut lv = Vec::new();
        leaves(t, &mut lv);
        while matches!(lv.last(), Some((tag, _)) if matches!(*tag, "," | "." | ":")) {
            lv.pop();
        }
        let conjuncts: Vec<&Mention> = doc.mentions.iter().filter(|m| m.sentence == sentence && m.conjunct && m.start >= start && m.end <= start + lv.len()).collect();
        if conjuncts.len() >= 2 {
            let person = conjuncts.iter().map(|m| m.person).min().unwrap_or(3);
            let class = if conjuncts.iter().all(|m| is_person(m)) { Some(Class::Person) } else { Some(Class::Group) };
            let text = lv.iter().map(|(_, w)| *w).collect::<Vec<_>>().join(" ");
            doc.mentions.push(Mention {
                sentence,
                start,
                end: start + lv.len(),
                head: conjuncts.last().unwrap().head.clone(),
                text,
                kind: Kind::Nominal,
                number: Number::Plural,
                person,
                gender: None,
                class,
                reflexive: false,
                possessive: false,
                role: if ctx.vocative { Role::Vocative } else { ctx.role },
                clause: ctx.clause,
                np_parent: ctx.np_parent,
                conjunct: false,
                indefinite: false,
                negative: false,
                expletive: false,
                clausal: false,
                quote: None,
                speaker: false,
                fronted: false,
                locative: false,
                prep: None,
                apposed_to: None,
                entity: None,
                antecedent: None,
                candidates: Vec::new(),
            });
        }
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
    while matches!(core.first(), Some((tag, _)) if matches!(*tag, "``" | "''" | "-LRB-")) {
        core.remove(0);
    }
    if core.is_empty() {
        return None;
    }
    let text = core.iter().map(|(_, w)| *w).collect::<Vec<_>>().join(" ");
    if core.len() == 1 && (matches!(core[0].0, "PRP" | "PRP$") || (core[0].0 == "DT" && matches!(core[0].1.to_lowercase().as_str(), "this" | "that" | "these" | "those"))) {
        return Some(word_mention(core[0].1, core[0].0, start, sentence, ctx, doc));
    }
    // "John and Mary" is plural, "a clever and ruthless man" is not
    let coordinated = core
        .iter()
        .enumerate()
        .any(|(i, (t, w))| *t == "CC" && matches!(w.to_lowercase().as_str(), "and" | "both") && core[..i].iter().any(|(t, _)| t.starts_with("NN")));
    let negative = core.first().is_some_and(|(_, w)| matches!(w.to_lowercase().as_str(), "no" | "none" | "neither" | "nobody" | "nothing"));
    // a name: the run of NNP at the end, with its title
    let has_name = core.iter().any(|(t, _)| t.starts_with("NNP"));
    let names: Vec<&(&str, &str)> =
        core.iter().filter(|(t, w)| t.starts_with("NNP") || (has_name && (*t == "HYPH" || PARTICLES.contains(&w.to_lowercase().as_str())))).collect();
    // "Wedlock suits you", "Thursday": a capitalised common noun at the
    // start of a sentence is not a name
    let common = names.len() == 1
        && core.len() == 1
        && !names[0].1.contains('.')
        && mentions::gender_of_name(names[0].1).is_none()
        && match lexicon::class(&names[0].1.to_lowercase()) {
            Some(Class::Time) => true,
            Some(Class::Person) | Some(Class::Location) | None => false,
            _ => start <= 1,
        };
    if !names.is_empty()
        && !common
        && core.iter().all(|(t, w)| t.starts_with("NNP") || PARTICLES.contains(&w.to_lowercase().as_str()) || matches!(*t, "DT" | "CC" | "JJ" | "CD" | "POS" | "HYPH"))
    {
        let name_text = names.iter().map(|(_, w)| *w).collect::<Vec<_>>().join(" ");
        let first = names[0].1.trim_matches('.').to_lowercase();
        let titled = TITLES.contains(&first.as_str());
        let gender = mentions::gender_of_name(&name_text).map(|g| match g {
            mentions::Gender::Male => Gender::Male,
            mentions::Gender::Female => Gender::Female,
        });
        let last = names.last().map(|(_, w)| w.to_lowercase()).unwrap_or_default();
        let the = core[0].0 == "DT" && core[0].1.eq_ignore_ascii_case("the");
        let class = if titled || gender.is_some() {
            Some(Class::Person)
        } else if (names.len() == 1 && lexicon::class(&name_text.to_lowercase()) == Some(Class::Location)) || (the && !lexicon::is_person(&last)) {
            Some(Class::Location)
        } else {
            None
        };
        let number = if coordinated || names.iter().any(|(t, _)| *t == "NNPS") { Number::Plural } else { Number::Singular };
        let indefinite = matches!(core[0].1.to_lowercase().as_str(), "a" | "an");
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
            role: if ctx.vocative { Role::Vocative } else { ctx.role },
            clause: ctx.clause,
            np_parent: ctx.np_parent,
            conjunct: false,
            indefinite,
            negative,
            expletive: false,
            clausal: false,
            quote: None,
            speaker: false,
            fronted: false,
            locative: false,
            prep: None,
            apposed_to: None,
            entity: None,
            antecedent: None,
            candidates: Vec::new(),
        });
    }
    // "my sister Julia": the common noun says what the thing is, the name
    // after it only names it
    let (ht, hw) = *core
        .iter()
        .rev()
        .find(|(t, _)| matches!(*t, "NN" | "NNS"))
        .or_else(|| core.iter().rev().find(|(t, _)| matches!(*t, "NNP" | "NNPS")))?;
    let head = hw.to_lowercase();
    let number = if coordinated || ht.ends_with('S') { Number::Plural } else { Number::Singular };
    let det = core.first().map(|(_, w)| w.to_lowercase()).unwrap_or_default();
    let exclamative = det == "what" && core.get(1).is_some_and(|(_, w)| matches!(w.to_lowercase().as_str(), "a" | "an"));
    let indefinite =
        exclamative || matches!(det.as_str(), "a" | "an" | "some" | "any" | "another" | "every" | "each") || !matches!(core[0].0, "DT" | "PRP$" | "POS") && core.len() == 1;
    let negative = negative || exclamative;
    let honorific = core.len() == 2 && matches!(det.as_str(), "your" | "his" | "her") && HONORIFICS.contains(&head.as_str());
    let (person, gender, class) = if honorific {
        let g = match det.as_str() {
            "his" => Some(Gender::Male),
            "her" => Some(Gender::Female),
            _ => None,
        };
        (if det == "your" { 2 } else { 3 }, g, Some(Class::Person))
    } else {
        (3, lexicon::gender(&head), lexicon::class(&head))
    };
    Some(Mention {
        sentence,
        start,
        end: start + core.len(),
        text,
        kind: Kind::Nominal,
        number,
        person,
        gender,
        class,
        head,
        reflexive: false,
        possessive: false,
        role: if ctx.vocative { Role::Vocative } else if exclamative { Role::Predicate } else { ctx.role },
        clause: ctx.clause,
        np_parent: ctx.np_parent,
        conjunct: false,
        indefinite,
        negative,
        expletive: false,
        clausal: false,
        quote: None,
        speaker: false,
        fronted: false,
        locative: false,
        prep: None,
        apposed_to: None,
        entity: None,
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
            role: if ctx.vocative { Role::Vocative } else { ctx.role },
            clause: ctx.clause,
            np_parent: ctx.np_parent,
            conjunct: false,
            indefinite: false,
            negative: false,
            expletive: false,
            clausal: false,
            quote: None,
            speaker: false,
            fronted: false,
            locative: false,
            prep: None,
            apposed_to: None,
            entity: None,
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
        role: if ctx.vocative { Role::Vocative } else { ctx.role },
        clause: ctx.clause,
        np_parent: ctx.np_parent,
        conjunct: false,
        indefinite: false,
        negative: false,
        expletive: false,
        clausal: false,
        quote: None,
        speaker: false,
        fronted: false,
        locative: false,
        prep: None,
        apposed_to: None,
        entity: None,
        antecedent: None,
        candidates: Vec::new(),
    }
}

// The mention that stands for what mention `i` refers to, as seen from
// mention `at`: the latest name of its entity before that point, else its
// latest description, else the end of its pronoun chain.
fn canonical(doc: &Doc, i: usize, at: usize) -> usize {
    if let Some(e) = doc.mentions[i].entity {
        let ms = &doc.entities[e].mentions;
        // a predicate ("he is a hard man") or an indefinite ("a Roylott")
        // says what a thing is like, not which thing it is
        for (kind, indefinite) in [(Kind::Name, false), (Kind::Nominal, false), (Kind::Name, true), (Kind::Nominal, true)] {
            if let Some(&n) = ms.iter().rev().find(|&&m| {
                let o = &doc.mentions[m];
                m < at && o.kind == kind && o.role != Role::Predicate && (indefinite || !o.indefinite)
            }) {
                return n;
            }
        }
        if let Some(&n) = ms.iter().rev().find(|&&m| m < at && doc.mentions[m].kind != Kind::Pronoun) {
            return n;
        }
    }
    root(doc, i)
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

// Two forms of a name that must be one person: the same words, or a bare
// surname against a fuller name ("Holmes" and "Sherlock Holmes"). "Mrs.
// Roylott" and "Dr. Roylott" are not.
fn same_form(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let last = |n: &str| n.split_whitespace().last().unwrap_or("").trim_matches('.').to_string();
    (!a.contains(' ') && a == last(b)) || (!b.contains(' ') && b == last(a))
}

// The gender of a mention, with what earlier pronouns taught about its name.
fn gender_of(doc: &Doc, m: &Mention) -> Option<Gender> {
    if m.gender.is_some() || m.kind != Kind::Name {
        return m.gender;
    }
    let h = m.head.to_lowercase();
    doc.genders.iter().find(|(n, _)| same_form(n, &h)).map(|(_, g)| *g)
}

fn join(doc: &mut Doc, i: usize, e: usize) {
    doc.mentions[i].entity = Some(e);
    doc.entities[e].mentions.push(i);
}

fn new_entity(doc: &mut Doc, i: usize) -> usize {
    doc.entities.push(Entity { mentions: vec![i] });
    let e = doc.entities.len() - 1;
    doc.mentions[i].entity = Some(e);
    e
}

fn entity_gender(doc: &Doc, e: usize) -> Option<Gender> {
    doc.entities[e].mentions.iter().find_map(|&m| {
        let m = &doc.mentions[m];
        if m.kind == Kind::Pronoun { None } else { gender_of(doc, m) }
    })
}

fn entity_person(doc: &Doc, e: usize) -> bool {
    doc.entities[e].mentions.iter().any(|&m| {
        let m = &doc.mentions[m];
        m.kind != Kind::Pronoun && (is_person(m) || m.class == Some(Class::Person))
    })
}

// A place, unless the same thing is also spoken of as a person ("to
// Holmes" marks a name as a place only when nothing else is known).
fn entity_place(doc: &Doc, e: usize) -> bool {
    doc.entities[e].mentions.iter().any(|&m| doc.mentions[m].class == Some(Class::Location)) && !entity_person(doc, e)
}

// the title a person noun stands for: "the doctor" is "Dr. Roylott"
const TITLE_NOUNS: &[(&str, &str)] = &[
    ("dr", "doctor"),
    ("prof", "professor"),
    ("professor", "professor"),
    ("captain", "captain"),
    ("colonel", "colonel"),
    ("major", "major"),
    ("general", "general"),
    ("king", "king"),
    ("queen", "queen"),
    ("prince", "prince"),
    ("princess", "princess"),
    ("lord", "lord"),
    ("lady", "lady"),
    ("sir", "sir"),
];

// Whose a thing is, as the phrase says it: "my" for "my sister", "my
// mother" for "my mother's maiden sister". Two descriptions with the same
// noun but different owners are different things.
fn possessor_of(m: &Mention) -> Option<String> {
    let t = m.text.to_lowercase();
    if let Some(i) = t.rfind(" 's ") {
        return Some(t[..i].to_string());
    }
    let first = t.split_whitespace().next()?;
    matches!(first, "my" | "your" | "his" | "her" | "its" | "our" | "their").then(|| first.to_string())
}

const CREATURE: &[&str] = &["creature", "animal", "beast", "brute"];

const COMPANION: &[&str] = &["companion", "friend", "associate", "colleague", "comrade", "fellow-lodger"];

// "your Majesty", "his Lordship": the person spoken to or of
const HONORIFICS: &[&str] = &["majesty", "highness", "lordship", "ladyship", "grace", "honour", "honor", "excellency", "worship", "eminence"];

const ROYALS: &[&str] = &["king", "queen", "prince", "princess", "majesty", "highness", "emperor", "empress", "duke", "duchess"];

const GENERIC_PERSON: &[&str] = &["woman", "lady", "girl", "man", "gentleman", "boy", "lad", "fellow", "chap", "guy", "lass", "maiden"];

fn title_noun(m: &Mention) -> Option<&'static str> {
    let first = m.head.split_whitespace().next()?.trim_matches('.').to_lowercase();
    TITLE_NOUNS.iter().find(|(t, _)| *t == first).map(|(_, n)| *n)
}

// The entity a name or a description belongs to, by the rules in the
// module documentation; a new one if none fits.
fn link(doc: &mut Doc, i: usize) {
    let m = doc.mentions[i].clone();
    if let Some(a) = m.apposed_to
        && let Some(e) = doc.mentions[a].entity
    {
        return join(doc, i, e);
    }
    let head = lexicon::singular(&m.head);
    let recent = |e: usize| m.sentence - doc.mentions[*doc.entities[e].mentions.last().unwrap()].sentence <= 60;
    let definite = m.kind == Kind::Nominal && !m.indefinite && !m.negative;
    let another = m.text.split_whitespace().any(|w| matches!(w.to_lowercase().as_str(), "new" | "other" | "another" | "next" | "second" | "third"));
    // entities by their last mention, latest first
    let mut order: Vec<usize> = (0..doc.entities.len()).filter(|&e| recent(e)).collect();
    order.sort_by_key(|&e| std::cmp::Reverse(*doc.entities[e].mentions.last().unwrap()));
    // "your Majesty", "his Highness": the last king or queen
    if HONORIFICS.contains(&head.as_str()) {
        let royal = order.iter().copied().find(|&e| {
            doc.entities[e].mentions.iter().any(|&j| {
                let o = &doc.mentions[j];
                o.kind != Kind::Pronoun && ROYALS.contains(&o.head.split_whitespace().next().unwrap_or("").to_lowercase().as_str())
            })
        });
        match royal {
            Some(e) => join(doc, i, e),
            None => {
                new_entity(doc, i);
            }
        }
        return;
    }
    // the same name; the same noun, or the title the noun stands for
    let mut found = order.iter().copied().find(|&e| {
        let fits = m.gender.is_none() || entity_gender(doc, e).is_none_or(|g| Some(g) == m.gender);
        doc.entities[e].mentions.iter().any(|&j| {
            let o = &doc.mentions[j];
            match m.kind {
                Kind::Name => o.kind == Kind::Name && same_form(&o.head.to_lowercase(), &m.head.to_lowercase()) && fits,
                Kind::Nominal if definite && !another => {
                    (o.kind == Kind::Nominal && o.role != Role::Vocative && lexicon::singular(&o.head) == head && o.number == m.number && possessor_of(o).is_none_or(|a| possessor_of(&m).is_none_or(|b| a == b)))
                        || (o.kind == Kind::Name && title_noun(o) == Some(head.as_str()))
                }
                _ => false,
            }
        })
    });
    // "my companion", "my friend": the one the narrator goes about with,
    // under whichever of these names
    if found.is_none() && definite && m.quote.is_none() && possessor_of(&m).as_deref() == Some("my") && COMPANION.contains(&head.as_str()) {
        found = order.iter().copied().find(|&e| {
            doc.entities[e].mentions.iter().any(|&j| {
                let o = &doc.mentions[j];
                o.kind == Kind::Nominal && o.quote.is_none() && possessor_of(o).as_deref() == Some("my") && COMPANION.contains(&lexicon::singular(&o.head).as_str())
            })
        });
    }
    // "I am Dr. Roylott", "this is the room": what the subject is; "he is
    // a hard man" only says what he is like, and "you are Holmes" names a
    // known person, who was found above
    if found.is_none()
        && m.role == Role::Predicate
        && !m.negative
        && !m.indefinite
        && let Some(sj) = doc.clauses[m.clause].subject
        && let Some(e) = doc.mentions[sj].entity
        && !doc.mentions[sj].expletive
        && doc.mentions[sj].person != 2
        && (m.gender.is_none() || entity_gender(doc, e).is_none_or(|g| g == m.gender.unwrap()))
    {
        found = Some(e);
    }
    // "the creature", "the reptile": the last animal
    if found.is_none() && definite && m.number == Number::Singular && (m.class == Some(Class::Animal) || CREATURE.contains(&head.as_str())) {
        found = order.iter().copied().find(|&e| doc.entities[e].mentions.iter().any(|&j| doc.mentions[j].class == Some(Class::Animal)));
    }
    // "the woman": the last person described (not only named) as female;
    // only for a noun that says nothing but the gender, not for "the
    // sister" or "my mother"
    if found.is_none() && definite && m.gender.is_some() && m.number == Number::Singular && GENERIC_PERSON.contains(&head.as_str()) {
        let speaker = m.quote.and_then(|q| doc.quotes[q].speaker).and_then(|s| doc.mentions[s].entity);
        found = order.iter().copied().find(|&e| {
            entity_gender(doc, e) == m.gender
                && Some(e) != speaker
                && doc.entities[e].mentions.iter().any(|&j| {
                    let o = &doc.mentions[j];
                    o.kind == Kind::Nominal && is_person(o) && o.number == Number::Singular
                })
        });
    }
    match found {
        Some(e) => join(doc, i, e),
        None => {
            new_entity(doc, i);
        }
    }
}

fn is_person(m: &Mention) -> bool {
    match m.kind {
        Kind::Name => m.class != Some(Class::Location),
        Kind::Nominal => m.gender.is_some() || m.class == Some(Class::Person),
        Kind::Pronoun => m.gender.is_some() || m.person < 3,
    }
}

fn agrees(doc: &Doc, p: &Mention, c: &Mention) -> bool {
    let cg = c.entity.and_then(|e| entity_gender(doc, e)).or_else(|| gender_of(doc, c));
    let person = c.entity.is_some_and(|e| entity_person(doc, e)) || is_person(c);
    // "the beautiful creature against whom I was conspiring": a creature
    // can be a person, and "it" as well
    let creature = c.kind == Kind::Nominal && CREATURE.contains(&c.head.as_str());
    let place = c.entity.is_some_and(|e| entity_place(doc, e)) || c.class == Some(Class::Location);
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
    // "your Majesty" is spoken to, like "you"
    if c.person == 2 {
        return false;
    }
    if neuter {
        if c.kind == Kind::Pronoun {
            return c.gender.is_none() && c.person == 3;
        }
        if person || cg.is_some() {
            return false;
        }
        if c.kind == Kind::Name && !place {
            return false;
        }
        return c.class != Some(Class::Time);
    }
    // he, she
    match (p.gender, cg) {
        (Some(a), Some(b)) if a != b => return false,
        _ => {}
    }
    match c.kind {
        Kind::Pronoun => cg == p.gender,
        Kind::Name => !place,
        Kind::Nominal => person || creature || cg.is_some(),
    }
}

// An entity whose every name or description is an indefinite inside a
// conditional clause.
fn hypothetical(doc: &Doc, e: usize) -> bool {
    let ms: Vec<&Mention> = doc.entities[e].mentions.iter().map(|&m| &doc.mentions[m]).filter(|m| m.kind != Kind::Pronoun).collect();
    !ms.is_empty() && ms.iter().all(|m| m.indefinite && doc.clauses[m.clause].conditional)
}

// Is `clause` the clause `ancestor` or one inside it.
fn inside_clause(doc: &Doc, clause: usize, ancestor: usize) -> bool {
    let mut cur = Some(clause);
    while let Some(c) = cur {
        if c == ancestor {
            return true;
        }
        cur = doc.clauses[c].parent;
    }
    false
}

const LEARN_MARGIN: f32 = 0.5;
const ENTITY_WEIGHT: f32 = 0.05;
const OWNER_BONUS: f32 = 0.5;
const THING_PENALTY: f32 = 1.0;
// sentences of narration after which a conversation is over
const TALK_GAP: usize = 12;
const PREDICATE_THRESHOLD: f32 = 2.0;
const JUST_SPOKE_BONUS: f32 = 2.0;
const TURN_PENALTY: f32 = 1.0;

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

fn score(doc: &Doc, pi: usize, ci: usize) -> f32 {
    let p = &doc.mentions[pi];
    let c = &doc.mentions[ci];
    let mut s = role_score(c.role);
    let d = p.sentence - c.sentence;
    s += match d {
        // in the same sentence the nearer candidate wins a tie
        0 => 2.0 + if c.clause == p.clause { 0.3 } else { 0.0 } - (0.02 * p.start.saturating_sub(c.end) as f32).min(0.5),
        1 => 1.0,
        2 => 0.5,
        _ => (0.5 - 0.3 * (d - 2) as f32).max(-3.0),
    };
    // "if a gentleman walks in ... he": somebody supposed exists only
    // inside the supposition, also for the pronouns that followed him there
    if let Some(e) = c.entity
        && hypothetical(doc, e)
        && !inside_clause(doc, p.clause, doc.mentions[doc.entities[e].mentions[0]].clause)
    {
        s -= 1.5;
    } else if c.indefinite && doc.clauses[c.clause].conditional {
        s -= 1.5;
    }
    if c.kind == Kind::Pronoun {
        s -= 0.2;
    }
    if p.gender.is_some() && gender_of(doc, c) == p.gender {
        s += if c.kind == Kind::Name { 1.0 } else { 0.7 };
    }
    if c.role == p.role && c.role != Role::Other {
        s += 0.3;
    }
    // "Holmes answered": the speaker is who the text is about next
    if c.speaker {
        s += 0.5;
    }
    // what somebody else said earlier is a weaker antecedent; what they
    // just said is what the answer is about
    if let Some(q) = c.quote
        && c.quote != p.quote
        && d > 1
        && doc.quotes[q].speaker.is_some_and(|s| p.quote.and_then(|pq| doc.quotes[pq].speaker).is_none_or(|t| !same(doc, s, t)))
    {
        s -= 0.5;
    }
    // "stared at it", "standing on it", "saw it": what one is at, on or
    // in, sees or holds, is a thing, not a thought
    if p.gender.is_none() && p.number != Number::Plural && !p.possessive {
        let verb = doc.clauses[p.clause].verb.as_deref();
        let spatial = p.prep.as_deref().is_some_and(|pr| {
            SPATIAL_PREPOSITIONS.contains(&pr) || (pr == "to" && verb.is_some_and(|v| MOTION_VERBS.contains(&v) || APPROACH_VERBS.contains(&v)))
        });
        let handled = p.role == Role::Object && verb.is_some_and(|v| HANDLING_VERBS.contains(&v));
        if spatial || handled {
            match c.kind {
                Kind::Nominal => {
                    let head = lexicon::singular(&c.head);
                    let classes = lexicon::classes(&head);
                    // "watch" is a thing before it is a time, "time" is not
                    let thing = classes.iter().any(|k| matches!(k, Class::Other | Class::Location | Class::Animal | Class::Group))
                        && classes.iter().position(|k| *k == Class::Time).is_none_or(|t| classes.iter().position(|k| *k == Class::Other).is_some_and(|o| o < t));
                    if !thing && !classes.is_empty() {
                        s -= THING_PENALTY;
                    }
                }
                // "this" and "that" mostly stand for what was said
                Kind::Pronoun if matches!(c.head.as_str(), "this" | "that") => s -= THING_PENALTY,
                _ => {}
            }
        }
    }
    // "it" doing or undergoing something is more likely an animal than an
    // idea
    if p.gender.is_none() && doc.clauses[p.clause].verb.as_deref().is_some_and(|v| !COPULAS.contains(&v)) {
        let animal = c.entity.is_some_and(|e| doc.entities[e].mentions.iter().any(|&j| doc.mentions[j].class == Some(Class::Animal)));
        if animal {
            s += if p.role == Role::Subject { 0.6 } else { 0.4 };
        } else if p.number == Number::Plural && p.role == Role::Subject && (is_person(c) || c.class == Some(Class::Person) || c.class == Some(Class::Group)) {
            // "they went": people do things, cigars and clouds do not
            s += 0.6;
        } else if c.class == Some(Class::Abstract) && p.role == Role::Subject {
            s -= 0.3;
        }
    }
    // "A man entered": somebody just introduced is who the next sentences
    // are about
    if c.indefinite
        && c.role == Role::Subject
        && c.kind == Kind::Nominal
        && is_person(c)
        && d <= 6
        && c.quote.is_none()
        && !doc.clauses[c.clause].conditional
        && !matches!(c.head.as_str(), "someone" | "somebody" | "anyone" | "anybody" | "one" | "everyone" | "everybody")
    {
        s += 0.8;
    }
    // who has just spoken is who the narrative goes on about, above all
    // when the pronoun is the subject of another verb of speaking ("as he
    // spoke")
    if p.quote.is_none()
        && let Some(e) = c.entity
        && doc
            .quotes
            .iter()
            .rev()
            .find(|q| q.end <= (p.sentence, p.start) && p.sentence - q.end.0 <= 1)
            .and_then(|q| q.speaker)
            .and_then(|s| doc.mentions[s].entity)
            == Some(e)
    {
        s += if p.speaker { 1.5 } else { 0.5 };
    }
    // what the text has talked about more
    if let Some(e) = c.entity {
        let n = doc.entities[e].mentions.iter().filter(|&&m| m < pi).count();
        s += ENTITY_WEIGHT * n.min(5) as f32;
    }
    // a thing the last sentences already referred to by "it" is in focus
    // (for people, gender and speech do this work)
    if p.gender.is_none() {
        let r = root(doc, ci);
        let referred = doc.mentions[..pi].iter().filter(|m| m.kind == Kind::Pronoun && m.antecedent == Some(r) && p.sentence - m.sentence <= 3).count();
        s += 0.4 * referred.min(2) as f32;
    }
    s
}

pub fn resolve(doc: &mut Doc) {
    doc.entities.clear();
    doc.narrator = None;
    for m in &mut doc.mentions {
        m.entity = None;
    }
    for i in 0..doc.mentions.len() {
        let p = doc.mentions[i].clone();
        if p.kind != Kind::Pronoun {
            if !p.expletive {
                link(doc, i);
            }
            continue;
        }
        if p.expletive {
            continue;
        }
        let (speaker, addressees) = match p.quote {
            Some(q) => (doc.quotes[q].speaker, doc.quotes[q].addressees.clone()),
            None => (None, Vec::new()),
        };
        // "...good morning." He bowed: the first word after a quote is
        // about the one who spoke it
        // '"Good-night, your Majesty," he added': not the one called
        let called: Vec<usize> = if p.speaker && p.quote.is_none() {
            doc.quotes
                .iter()
                .filter(|q| q.end.0 == p.sentence && q.end.1 <= p.start)
                .last()
                .map(|q| q.addressees.iter().copied().filter(|&a| doc.mentions[a].role == Role::Vocative || doc.mentions[a].person == 2).collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        // (spoke_before, acted): who spoke the quote before this one, and who
        // acted in narration between the two
        let (spoke_before, acted): (Option<usize>, Option<usize>) = if p.speaker && p.quote.is_none() {
            let this = doc.quotes.iter().position(|q| q.end.0 == p.sentence && q.end.1 <= p.start && q.parent.is_none());
            this.and_then(|q| {
                let r = (0..q).rev().find(|&r| doc.quotes[r].parent.is_none() && doc.quotes[q].start.0 - doc.quotes[r].end.0 <= 2)?;
                // "He stepped forward, seized the poker" between the quotes:
                // the one who acted is the one who goes on speaking
                let actor = doc.mentions.iter().position(|m| {
                    m.quote.is_none() && m.role == Role::Subject && is_person(m) && m.sentence > doc.quotes[r].end.0 && m.sentence < doc.quotes[q].start.0
                });
                Some(match actor {
                    Some(a) => (None, Some(a)),
                    None => (doc.quotes[r].speaker, None),
                })
            })
            .unwrap_or((None, None))
        } else {
            (None, None)
        };
        let just_spoke = if p.quote.is_none() && p.role == Role::Subject && !p.speaker {
            doc.quotes
                .iter()
                .filter(|q| q.end.0 == p.sentence && q.end.1 <= p.start && q.parent.is_none())
                .last()
                .or_else(|| doc.quotes.iter().filter(|q| q.end.0 + 1 == p.sentence && p.start == 0 && q.parent.is_none()).last())
                .and_then(|q| q.speaker)
        } else {
            None
        };
        // inside a quote, "I" is the speaker and "you" the person spoken to;
        // outside, "I" is the narrator
        if p.person < 3 {
            if p.person == 1 && p.number != Number::Plural && p.quote.is_none() {
                match doc.narrator {
                    Some(e) => join(doc, i, e),
                    None => doc.narrator = Some(new_entity(doc, i)),
                }
                continue;
            }
            let who = match p.person {
                1 if p.number != Number::Plural => speaker,
                2 => addressees.first().copied(),
                _ => None,
            };
            doc.mentions[i].antecedent = who.map(|w| canonical(doc, w, i));
            doc.mentions[i].candidates = who.map(|w| vec![(w, 1.0)]).unwrap_or_default();
            if let Some(e) = who.and_then(|w| doc.mentions[w].entity) {
                join(doc, i, e);
            }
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
            let rel_span = doc.clauses[p.clause].relative_span;
            for j in (0..i).rev() {
                let c = &doc.mentions[j];
                // a conjunct is one of the things coordinated, not the group
                if (c.conjunct && p.number == Number::Plural) || c.negative || c.expletive || c.role == Role::Vocative {
                    continue;
                }
                if c.kind == Kind::Pronoun && (c.person != 3 || c.antecedent.is_none()) {
                    continue;
                }
                // "his hat" may be the subject's, but it is never the hat's
                if Some(j) == p.np_parent || (!p.possessive && ((Some(j) == own_subject && !p.locative) || Some(j) == rel_head)) {
                    continue;
                }
                if !p.possessive && !p.locative && doc.clauses[p.clause].subject.is_some_and(|s| s != i && c.sentence == p.sentence && same(doc, s, j)) {
                    continue;
                }
                // "To Holmes she is always the woman": a phrase fronted in
                // the pronoun's own clause is not what it refers to
                if !p.possessive && c.fronted && c.clause == p.clause && c.kind != Kind::Pronoun {
                    continue;
                }
                // "a saucer of milk which stood on the top of it": nothing in
                // the phrase a relative clause modifies is its "it"
                if !p.possessive && c.sentence == p.sentence && rel_span.is_some_and(|(a, b)| c.start >= a && c.end <= b) {
                    continue;
                }
                if !agrees(doc, &p, c) {
                    continue;
                }
                if p.sentence - c.sentence > 30 {
                    break;
                }
                // the speaker says "I" and the addressee "you", so a third
                // person inside a quote is somebody else
                if p.gender.is_some() && (speaker.is_some_and(|s| same(doc, s, j)) || addressees.iter().any(|&a| same(doc, a, j))) {
                    continue;
                }
                if called.iter().any(|&a| same(doc, a, j)) {
                    continue;
                }
                // "his hat", "their master": the subject's before others'
                let own = if p.possessive && Some(j) == own_subject && !c.indefinite { OWNER_BONUS } else { 0.0 };
                let spoke = if just_spoke.is_some_and(|s| same(doc, s, j)) || acted.is_some_and(|a| same(doc, a, j)) {
                    JUST_SPOKE_BONUS
                } else if spoke_before.is_some_and(|s| same(doc, s, j)) {
                    -TURN_PENALTY
                } else {
                    0.0
                };
                cands.push((j, score(doc, i, j) + own + spoke));
            }
        }
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        // "it is for the best": what was said, not a thing
        if p.clausal {
            cands.clear();
        }
        // one candidate per entity: its best mention
        let mut seen: Vec<usize> = Vec::new();
        cands.retain(|&(j, _)| match doc.mentions[j].entity {
            Some(e) if seen.contains(&e) => false,
            Some(e) => {
                seen.push(e);
                true
            }
            None => true,
        });
        // a clear winner without a gender teaches one to its name
        if let (Some(g), Some(&(a, top))) = (p.gender, cands.first())
            && cands.get(1).is_none_or(|&(_, next)| top - next >= LEARN_MARGIN)
        {
            let r = root(doc, a);
            let m = &doc.mentions[r];
            if m.kind == Kind::Name && gender_of(doc, m).is_none() {
                doc.genders.push((m.head.to_lowercase(), g));
            }
        }
        // "It is fear", "It was the band!": "it" names what is just seen
        // or felt, so with nothing good before it the answer is what it
        // is said to be
        if p.head == "it" && p.role == Role::Subject && !p.clausal && cands.first().is_none_or(|&(_, top)| top < PREDICATE_THRESHOLD)
            && let Some(n) = doc.mentions.iter().position(|c| c.sentence == p.sentence && c.clause == p.clause && c.start >= p.end && c.role == Role::Predicate && c.kind != Kind::Pronoun)
        {
            cands.insert(0, (n, PREDICATE_THRESHOLD));
        }
        let m = &mut doc.mentions[i];
        m.candidates = cands;
        m.antecedent = m.candidates.first().map(|&(j, _)| j);
        if let Some(a) = m.antecedent {
            if let Some(e) = doc.mentions[a].entity {
                join(doc, i, e);
            }
            let r = canonical(doc, a, i);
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
        .enumerate()
        .map(|(i, m)| {
            let mut seen = Vec::new();
            let candidates = m
                .candidates
                .iter()
                .filter_map(|&(j, s)| {
                    let r = canonical(doc, j, i);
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
                speaker: m.speaker,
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
        analyze(&trees, &[])
    }

    fn answer(d: &Doc, sentence: usize, word: &str) -> String {
        let p = d.mentions.iter().find(|m| m.sentence == sentence && m.kind == Kind::Pronoun && m.text.eq_ignore_ascii_case(word)).unwrap_or_else(|| panic!("{:?}", d.mentions.iter().map(|m| (m.sentence, m.text.clone(), m.kind)).collect::<Vec<_>>()));
        p.antecedent.map(|a| d.mentions[a].text.clone()).unwrap_or_default()
    }

    #[test]
    fn a_reading_is_taken_when_a_plural_pronoun_needs_it() {
        let low = "(S (NP (NP (DT The) (NN cab)) (CC and) (NP (NP (DT the) (NN landau)) (PP (IN with) (NP (PRP$ their) (NNS horses))))) (VP (VBD waited)) (. .))";
        let high = "(S (NP (NP (NP (DT The) (NN cab)) (CC and) (NP (DT the) (NN landau))) (PP (IN with) (NP (PRP$ their) (NNS horses)))) (VP (VBD waited)) (. .))";
        let readings = vec![vec![parse(low).unwrap(), parse(high).unwrap()]];
        let (d, chosen) = analyze_readings(&readings, &[]);
        assert_eq!(chosen, [1]);
        assert_eq!(answer(&d, 0, "their"), "The cab and the landau");
        // a reading that changes nothing for a pronoun is not taken
        let readings = vec![vec![parse(high).unwrap(), parse(low).unwrap()]];
        assert_eq!(analyze_readings(&readings, &[]).1, [0]);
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
        assert!(its[0].expletive && its[2].expletive);
        // "a sight which met our eyes" describes what "it" was
        assert!(!its[1].expletive && !its[3].expletive);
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
    fn the_speaker_is_not_a_he_of_her_own_quote() {
        // "Good heavens!" she cried, "he has followed me."  He is cunning.
        let d = doc(&[
            "(S (NP (NNP Holmes)) (VP (VBD looked) (PP (IN at) (NP (DT the) (NN lady)))) (. .))",
            "(S (NP (PRP He)) (VP (VBD smiled)) (. .))",
            "(S (`` \") (FRAG (NP (JJ Good) (NNS heavens))) (. !) ('' \") (S (NP (PRP she)) (VP (VBD cried))) (, ,) (`` \") (S (NP (PRP he)) (VP (VBZ has) (VP (VBN followed) (NP (PRP me))))) (. .) ('' \"))",
            "(S (`` \") (NP (PRP He)) (VP (VBZ is) (ADJP (JJ cunning))) (. .) ('' \"))",
        ]);
        assert_eq!(d.quotes.len(), 3);
        // "He smiled" taught that Holmes is male, so "she" is the lady
        assert_eq!(d.quotes[1].speaker.map(|s| d.mentions[s].text.clone()), Some("the lady".to_string()));
        assert_eq!(answer(&d, 2, "me"), "the lady");
        assert_eq!(answer(&d, 2, "he"), "Holmes");
        // the third quote has no speech verb: the lady goes on talking
        assert_eq!(d.quotes[2].speaker.map(|s| d.mentions[s].text.clone()), Some("the lady".to_string()));
        assert_eq!(answer(&d, 3, "He"), "Holmes");
    }

    #[test]
    fn said_he_names_the_speaker_and_a_vocative_the_addressee() {
        // "Very sorry, Watson," said he. "You see it?" he yelled.
        let d = doc(&[
            "(S (NP (NNP Holmes)) (VP (VBD stood) (PP (IN by) (NP (DT the) (NN bed)))) (. .))",
            "(SINV (`` \") (S (ADJP (RB Very) (JJ sorry)) (, ,) (NP (NNP Watson))) (, ,) ('' \") (VP (VBD said)) (NP (PRP he)) (. .))",
            "(S (`` \") (S (NP (PRP You)) (VP (VBP see) (NP (PRP it)))) (. ?) ('' \") (NP (PRP he)) (VP (VBD yelled)) (. .))",
        ]);
        assert_eq!(answer(&d, 1, "he"), "Holmes");
        assert_eq!(d.quotes[0].speaker.map(|s| d.mentions[s].text.clone()), Some("Holmes".to_string()));
        assert_eq!(d.quotes[0].addressees.iter().map(|&a| d.mentions[a].text.clone()).collect::<Vec<_>>(), vec!["Watson"]);
        assert_eq!(answer(&d, 2, "You"), "Watson");
        assert_eq!(answer(&d, 2, "he"), "Holmes");
    }

    #[test]
    fn a_description_joins_the_entity_it_describes() {
        // A young lady came in. Mrs. Hudson left. The woman shivered. Her hands shook.
        let d = doc(&[
            "(S (NP (DT A) (JJ young) (NN lady)) (VP (VBD came) (PRT (RP in))) (. .))",
            "(S (NP (NNP Mrs.) (NNP Hudson)) (VP (VBD left)) (. .))",
            "(S (NP (DT The) (NN woman)) (VP (VBD shivered)) (. .))",
            "(S (NP (PRP$ Her) (NNS hands)) (VP (VBD shook)) (. .))",
        ]);
        let lady = d.mentions.iter().position(|m| m.text == "A young lady").unwrap();
        let woman = d.mentions.iter().position(|m| m.text == "The woman").unwrap();
        assert_eq!(d.mentions[lady].entity, d.mentions[woman].entity);
        assert_eq!(answer(&d, 3, "Her"), "The woman");
    }

    #[test]
    fn an_apposition_names_the_same_person() {
        // I studied the methods of my friend Sherlock Holmes. He worked.
        let d = doc(&[
            "(S (NP (PRP I)) (VP (VBD studied) (NP (NP (DT the) (NNS methods)) (PP (IN of) (NP (NP (PRP$ my) (NN friend)) (NP (NNP Sherlock) (NNP Holmes)))))) (. .))",
            "(S (NP (PRP He)) (VP (VBD worked)) (. .))",
        ]);
        let friend = d.mentions.iter().position(|m| m.text == "my friend").unwrap();
        let holmes = d.mentions.iter().position(|m| m.text == "Sherlock Holmes").unwrap();
        assert_eq!(d.mentions[friend].entity, d.mentions[holmes].entity);
    }

    #[test]
    fn it_can_stand_for_what_was_said() {
        // He took the lamp. It is for the best. It was a homely room.
        let d = doc(&[
            "(S (NP (PRP He)) (VP (VBD took) (NP (DT the) (NN lamp))) (. .))",
            "(S (NP (PRP It)) (VP (VBZ is) (PP (IN for) (NP (DT the) (JJS best)))) (. .))",
            "(S (NP (PRP It)) (VP (VBD was) (NP (DT a) (JJ homely) (NN room))) (. .))",
            "(S (NP (PRP I)) (VP (VBD thought) (PP (IN of) (NP (PRP it)))) (. .))",
        ]);
        assert_eq!(answer(&d, 1, "It"), "");
        // the lamp is two sentences back, so "it" is what it is said to be
        assert_eq!(answer(&d, 2, "It"), "a homely room");
        assert_eq!(answer(&d, 3, "it"), "");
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
