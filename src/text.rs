// Sentence splitting and word tokenization for raw English text.
//
// benepar expects treebank-style words plus a flag per word saying whether a
// space followed it in the original text. The Python package takes these from
// spaCy; this is a rule-based replacement that follows the same conventions
// for the common cases: punctuation split off, clitics such as 's and n't
// split from their host, abbreviations and numbers kept whole, quotes
// normalized, hyphenated words split at the hyphen.

#[derive(Clone, Debug, PartialEq)]
pub struct Sentence {
    pub words: Vec<String>,
    pub space_after: Vec<bool>,
}

const CLITICS: [&str; 7] = ["n't", "'s", "'re", "'ve", "'ll", "'d", "'m"];

// Words that end in a period which is part of the word, not a sentence end.
const ABBREVIATIONS: [&str; 42] = [
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "mt.", "vs.",
    "etc.", "e.g.", "i.e.", "cf.", "inc.", "ltd.", "co.", "corp.", "no.",
    "u.s.", "u.k.", "u.n.", "a.m.", "p.m.", "jan.", "feb.", "mar.", "apr.",
    "jun.", "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.", "gen.",
    "sen.", "rep.", "gov.", "lt.", "col.",
];

// Words spaCy splits in two.
const SPLITS: [(&str, &str, &str); 4] = [
    ("cannot", "can", "not"),
    ("gonna", "gon", "na"),
    ("wanna", "wan", "na"),
    ("gotta", "got", "ta"),
];

// A hyphenated word whose first part is one of these stays whole, as in
// the revised treebank: splitting would leave a piece that is not a word.
const HYPHEN_PREFIXES: [&str; 22] = [
    "anti", "co", "counter", "cross", "ex", "extra", "inter", "intra", "mid",
    "multi", "neo", "non", "post", "pre", "pro", "pseudo", "quasi", "re",
    "self", "semi", "sub", "ultra",
];

// Same mapping benepar applies to spaCy tokens before parsing.
pub fn normalize_word(w: &str) -> String {
    match w {
        "`" | "\u{2018}" | "\u{2019}" | "\u{2039}" | "\u{203a}" => "'".into(),
        "\u{ab}" | "\u{bb}" | "\u{201c}" | "\u{201d}" | "\u{201e}" => "\"".into(),
        "\u{2014}" => "--".into(),
        _ => w.to_string(),
    }
}

fn is_punct(c: char) -> bool {
    !c.is_alphanumeric() && c != '\'' && c != '\u{2019}' && c != '-' && c != '_'
}

fn is_abbreviation(w: &str) -> bool {
    let l = w.to_lowercase();
    if ABBREVIATIONS.contains(&l.as_str()) {
        return true;
    }
    // Single capital letter with a period ("J. Smith"), or letters separated
    // by periods ("U.S.A.").
    let mut chars = l.chars();
    if let (Some(a), Some('.'), None) = (chars.next(), chars.next(), chars.next()) {
        return a.is_alphabetic();
    }
    l.ends_with('.')
        && l.len() > 2
        && l.chars().any(|c| c.is_alphabetic())
        && l.split('.').all(|p| p.len() <= 1 && p.chars().all(|c| c.is_alphabetic()))
}

// Numbers like 190.58, 1,000, 3:30, 1/2 stay one word.
fn is_number(w: &str) -> bool {
    let mut digits = 0;
    for c in w.chars() {
        if c.is_ascii_digit() {
            digits += 1;
        } else if !matches!(c, '.' | ',' | ':' | '/' | '-') {
            return false;
        }
    }
    digits > 0 && w.chars().next().map_or(false, |c| c.is_ascii_digit())
}

fn is_url_or_email(w: &str) -> bool {
    w.contains("://") || w.starts_with("www.") || (w.contains('@') && w.contains('.'))
}

// Split one whitespace-free chunk into words.
fn split_chunk(chunk: &str) -> Vec<String> {
    if is_url_or_email(chunk) {
        // keep the address whole, but a sentence-final mark still splits off
        let trimmed = chunk.trim_end_matches(|c| matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ')'));
        let mut out = vec![trimmed.to_string()];
        out.extend(chunk[trimmed.len()..].chars().map(|c| c.to_string()));
        return out;
    }
    let chars: Vec<char> = chunk.chars().collect();
    let mut lo = 0;
    let mut hi = chars.len();
    let mut prefix = Vec::new();
    let mut suffix = Vec::new();

    while lo < hi && (is_punct(chars[lo]) || chars[lo] == '\'') {
        prefix.push(chars[lo].to_string());
        lo += 1;
    }
    loop {
        let core: String = chars[lo..hi].iter().collect();
        // a closing single quote after a mark: "night?'" is night ? '
        if hi > lo + 1 && chars[hi - 1] == '\'' && is_punct(chars[hi - 2]) {
            hi -= 1;
            suffix.push("'".into());
        } else if hi > lo && is_punct(chars[hi - 1]) {
            // A trailing period stays on abbreviations and on numbers that
            // are not the end of the chunk ("3.5" but not "3.").
            if chars[hi - 1] == '.' && is_abbreviation(&core) {
                break;
            }
            hi -= 1;
            suffix.push(chars[hi].to_string());
        } else {
            break;
        }
    }
    // "..." stays one word
    if suffix.len() >= 3 && suffix.iter().all(|s| s == ".") {
        let n = suffix.len();
        suffix = vec![".".repeat(n)];
    }

    let mut core: String = chars[lo..hi].iter().collect();
    let mut tail = Vec::new();
    if !is_number(&core) {
        let lower = core.to_lowercase();
        for c in CLITICS {
            if lower.len() > c.len() && lower.ends_with(c) {
                let cut = core.len() - c.len();
                if core.is_char_boundary(cut) {
                    tail.push(core[cut..].to_string());
                    core.truncate(cut);
                }
                break;
            }
        }
        if core.ends_with('\'') && core.len() > 1 {
            core.pop();
            tail.insert(0, "'".into());
        }
    }

    let mut out = prefix;
    if !core.is_empty() {
        let lower = core.to_lowercase();
        match SPLITS.iter().find(|(w, _, _)| *w == lower) {
            Some((_, a, _)) => {
                out.push(core[..a.len()].to_string());
                out.push(core[a.len()..].to_string());
            }
            None => out.push(core),
        }
    }
    out.extend(tail);
    out.extend(suffix.into_iter().rev());
    out
}

fn is_closer(w: &str) -> bool {
    matches!(w, "\"" | "'" | ")" | "]" | "}" | "''")
}

fn is_terminal(w: &str) -> bool {
    matches!(w, "." | "!" | "?" | "...") || w.ends_with("?!") || w.ends_with("!?")
}

// Does this chunk's word list end a sentence: a terminal mark, possibly
// followed by closing quotes or brackets.
fn chunk_ends_sentence(words: &[String]) -> bool {
    let mut i = words.len();
    while i > 0 && is_closer(&words[i - 1]) {
        i -= 1;
    }
    i > 0 && is_terminal(&words[i - 1]) && !is_abbreviation(&words[i - 1])
}

// Split "owner-controlled" into owner, -, controlled with no spaces, the
// way the revised Penn Treebank (and spaCy) tokenize it; the benepar_en3
// models were trained on that. Kept whole: numbers, URLs, words with a
// prefix from HYPHEN_PREFIXES or a one-letter first part (e-mail), and
// anything with an empty part ("--", "owner-" in "owner- and").
fn split_hyphenated(word: &str) -> Option<Vec<&str>> {
    if !word.contains('-') || is_number(word) || is_url_or_email(word) {
        return None;
    }
    let parts: Vec<&str> = word.split('-').collect();
    if parts.iter().any(|p| p.is_empty()) {
        return None;
    }
    let first = parts[0].to_lowercase();
    if first.chars().count() == 1 || HYPHEN_PREFIXES.contains(&first.as_str()) {
        return None;
    }
    Some(parts)
}

pub fn split_hyphens(sent: &Sentence) -> Sentence {
    let mut out = Sentence { words: Vec::new(), space_after: Vec::new() };
    for (w, &space) in sent.words.iter().zip(&sent.space_after) {
        // "client--", "Eglonitz--here": a dash is a word of its own
        if w.contains("--") && !is_url_or_email(w) {
            let mut pieces: Vec<String> = Vec::new();
            for (i, part) in w.split("--").enumerate() {
                if i > 0 {
                    pieces.push("--".into());
                }
                if !part.is_empty() {
                    pieces.push(part.to_string());
                }
            }
            for piece in &pieces {
                match split_hyphenated(piece) {
                    Some(parts) => {
                        for (i, p) in parts.iter().enumerate() {
                            if i > 0 {
                                out.words.push("-".into());
                                out.space_after.push(false);
                            }
                            out.words.push(p.to_string());
                            out.space_after.push(false);
                        }
                    }
                    None => {
                        out.words.push(piece.clone());
                        out.space_after.push(false);
                    }
                }
            }
            *out.space_after.last_mut().unwrap() = space;
            continue;
        }
        match split_hyphenated(w) {
            Some(parts) => {
                for (i, p) in parts.iter().enumerate() {
                    if i > 0 {
                        out.words.push("-".into());
                        out.space_after.push(false);
                    }
                    out.words.push(p.to_string());
                    out.space_after.push(false);
                }
                *out.space_after.last_mut().unwrap() = space;
            }
            None => {
                out.words.push(w.clone());
                out.space_after.push(space);
            }
        }
    }
    out
}

/// Sentences with hyphenated words split, as the models expect.
pub fn sentences(text: &str) -> Vec<Sentence> {
    sentences_keep_hyphens(text).iter().map(split_hyphens).collect()
}

/// Sentences with hyphenated words left as one word each.
pub fn sentences_keep_hyphens(text: &str) -> Vec<Sentence> {
    let mut out = Vec::new();
    let mut cur = Sentence { words: Vec::new(), space_after: Vec::new() };
    let chunks: Vec<&str> = text.split_whitespace().collect();
    for (ci, chunk) in chunks.iter().enumerate() {
        let words = split_chunk(chunk);
        let last = words.len().saturating_sub(1);
        let ends = chunk_ends_sentence(&words);
        for (wi, w) in words.into_iter().enumerate() {
            cur.words.push(normalize_word(&w));
            cur.space_after.push(wi == last);
        }
        let next_starts_sentence = chunks
            .get(ci + 1)
            .and_then(|c| c.chars().find(|ch| ch.is_alphanumeric() || *ch == '"'))
            .map(|ch| ch.is_uppercase() || ch == '"' || ch.is_numeric())
            .unwrap_or(true);
        if ends && next_starts_sentence {
            if let Some(s) = cur.space_after.last_mut() {
                *s = false;
            }
            out.push(std::mem::replace(
                &mut cur,
                Sentence { words: Vec::new(), space_after: Vec::new() },
            ));
        }
    }
    if !cur.words.is_empty() {
        if let Some(s) = cur.space_after.last_mut() {
            *s = false;
        }
        out.push(cur);
    }
    out
}

/// Byte span of every word in `text`, per sentence, for sentences made from
/// that text by `sentences` or `sentences_keep_hyphens`. Words are found in
/// order; a word changed by `normalize_word` (curly quotes, a long dash)
/// covers the one character it came from.
pub fn offsets(text: &str, sents: &[Sentence]) -> Vec<Vec<(usize, usize)>> {
    let mut cur = 0;
    let mut out = Vec::new();
    for s in sents {
        let mut spans = Vec::new();
        for w in &s.words {
            while let Some(c) = text[cur..].chars().next() {
                if !c.is_whitespace() {
                    break;
                }
                cur += c.len_utf8();
            }
            let rest = &text[cur..];
            let len = if rest.starts_with(w.as_str()) {
                w.len()
            } else {
                match rest.chars().next() {
                    Some(c) if normalize_word(&c.to_string()) == *w => c.len_utf8(),
                    _ => match rest.find(w.as_str()) {
                        Some(i) => {
                            cur += i;
                            w.len()
                        }
                        None => 0,
                    },
                }
            };
            spans.push((cur, cur + len));
            cur += len;
        }
        out.push(spans);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_point_back_into_the_text() {
        let text = "Alice\u{2019}s owner-run firm said \u{201c}no\u{201d}. He cannot go.";
        let sents = sentences(text);
        let offs = offsets(text, &sents);
        for (s, o) in sents.iter().zip(&offs) {
            for (w, &(a, b)) in s.words.iter().zip(o) {
                let orig = &text[a..b];
                assert!(orig == w || normalize_word(orig) == *w, "{w:?} vs {orig:?}");
            }
        }
        assert_eq!(&text[offs[1][1].0..offs[1][1].1], "can");
    }

    fn words(text: &str) -> Vec<Vec<String>> {
        sentences(text).into_iter().map(|s| s.words).collect()
    }

    #[test]
    fn readme_example() {
        let s = sentences("The time for action is now. It's never too late to do something.");
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].words, ["The", "time", "for", "action", "is", "now", "."]);
        assert_eq!(s[0].space_after, [true, true, true, true, true, false, false]);
        assert_eq!(
            s[1].words,
            ["It", "'s", "never", "too", "late", "to", "do", "something", "."]
        );
        assert_eq!(s[1].space_after[0], false);
    }

    #[test]
    fn punctuation_and_negation() {
        assert_eq!(
            words("I don't know (really), said Bob.")[0],
            ["I", "do", "n't", "know", "(", "really", ")", ",", "said", "Bob", "."]
        );
    }

    #[test]
    fn abbreviations_do_not_end_sentences() {
        let w = words("Dr. Smith met Mr. Jones in the U.S. last year. They talked.");
        assert_eq!(w.len(), 2);
        assert_eq!(
            w[0],
            ["Dr.", "Smith", "met", "Mr.", "Jones", "in", "the", "U.S.", "last", "year", "."]
        );
        assert_eq!(words("See J. Smith et al.")[0], ["See", "J.", "Smith", "et", "al", "."]);
    }

    #[test]
    fn closing_single_quote_after_a_mark() {
        let w = words("\"'Why not?' said she. 'It is late.' He left.");
        assert_eq!(w.len(), 3);
        assert_eq!(w[0], ["\"", "'", "Why", "not", "?", "'", "said", "she", "."]);
        assert_eq!(w[1], ["'", "It", "is", "late", ".", "'"]);
    }

    #[test]
    fn numbers_stay_whole() {
        assert_eq!(
            words("It rose 190.58 points, or 1,000 dollars, at 3:30.")[0],
            ["It", "rose", "190.58", "points", ",", "or", "1,000", "dollars", ",", "at", "3:30", "."]
        );
        assert_eq!(words("Pay $5 or 10% now.")[0], ["Pay", "$", "5", "or", "10", "%", "now", "."]);
    }

    #[test]
    fn quotes_and_closers() {
        let w = words("He said \"go now.\" Then he left (quickly). Done!");
        assert_eq!(w.len(), 3);
        assert_eq!(w[0], ["He", "said", "\"", "go", "now", ".", "\""]);
        assert_eq!(w[1], ["Then", "he", "left", "(", "quickly", ")", "."]);
        assert_eq!(w[2], ["Done", "!"]);
    }

    #[test]
    fn urls_hyphens_and_splits() {
        assert_eq!(
            words("Visit https://example.com/a.b or mail bob@example.com.")[0],
            ["Visit", "https://example.com/a.b", "or", "mail", "bob@example.com", "."]
        );
        assert_eq!(
            words("A well-known fact: you cannot win.")[0],
            ["A", "well", "-", "known", "fact", ":", "you", "can", "not", "win", "."]
        );
        assert_eq!(words("Wait... really?")[0], ["Wait", "...", "really", "?"]);
        assert_eq!(words("Wait... Really?").len(), 2);
    }

    #[test]
    fn hyphens_split_like_the_revised_treebank() {
        let s = &sentences("The owner-operator-controlled trucks, a self-governing e-mail.")[0];
        assert_eq!(
            s.words,
            ["The", "owner", "-", "operator", "-", "controlled", "trucks", ",", "a",
             "self-governing", "e-mail", "."]
        );
        assert_eq!(s.space_after[..7], [true, false, false, false, false, true, false]);
        assert_eq!(words("Call 555-1234 or see https://a-b.com now.")[0][1], "555-1234");
        assert_eq!(words("Call 555-1234 or see https://a-b.com now.")[0][4], "https://a-b.com");
        assert_eq!(words("owner- and manager-controlled")[0], ["owner-", "and", "manager", "-", "controlled"]);
        assert_eq!(
            sentences_keep_hyphens("The owner-controlled firms.")[0].words,
            ["The", "owner-controlled", "firms", "."]
        );
    }

    #[test]
    fn lowercase_after_period_does_not_split() {
        assert_eq!(words("v1. is out. see it.").len(), 1);
    }
}
