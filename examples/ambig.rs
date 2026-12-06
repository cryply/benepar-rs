// Checks --readings on sentences with two known readings (data/ambiguous.tsv):
// for each sentence, the rank of each reading among the readings found, and
// at the end in how many sentences both were found.
//
// usage: ambig --model-dir DIR [--k K] [--max-gap G] [--show] FILE
// FILE: type, sentence (space separated words), reading A, reading B, gloss.
// A reading is constraints separated by " | ": "NP:the man" says those words
// form a phrase with that label, "-:the man" says they form none.

use benepar_rs::{Node, Parser};

struct Constraint {
    label: Option<String>,
    i: usize,
    j: usize,
}

fn constraints(spec: &str, words: &[String]) -> Vec<Constraint> {
    spec.split(" | ")
        .map(|c| {
            let (label, span) = c.split_once(':').expect("LABEL:words");
            let span: Vec<&str> = span.split(' ').collect();
            let i = (0..=words.len() - span.len())
                .find(|&i| words[i..i + span.len()].iter().zip(&span).all(|(w, s)| w == s))
                .unwrap_or_else(|| panic!("span not found: {c}"));
            Constraint { label: (label != "-").then(|| label.to_string()), i, j: i + span.len() - 1 }
        })
        .collect()
}

// Labeled spans of a tree: (start, end inclusive, label).
fn spans(t: &Node, at: &mut usize, out: &mut Vec<(usize, usize, String)>) {
    match t {
        Node::Leaf(..) => *at += 1,
        Node::Phrase(label, kids) => {
            let start = *at;
            for k in kids {
                spans(k, at, out);
            }
            out.push((start, *at - 1, label.clone()));
        }
    }
}

fn satisfies(t: &Node, cs: &[Constraint]) -> bool {
    let mut sp = Vec::new();
    spans(t, &mut 0, &mut sp);
    cs.iter().all(|c| match &c.label {
        Some(l) => sp.iter().any(|(i, j, x)| *i == c.i && *j == c.j && x.split("::").any(|p| p == l)),
        None => !sp.iter().any(|(i, j, x)| *i == c.i && *j == c.j && !x.is_empty()),
    })
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone());
    let dir = opt("--model-dir").expect("--model-dir");
    let k: usize = opt("--k").map_or(10, |v| v.parse().expect("--k"));
    let max_gap: f32 = opt("--max-gap").map_or(8.0, |v| v.parse().expect("--max-gap"));
    let show = args.iter().any(|a| a == "--show");
    let file = args.last().unwrap();
    let mut parser = Parser::load(std::path::Path::new(&dir))?;
    let (mut n, mut both, mut readings) = (0, 0, 0);
    for line in std::fs::read_to_string(file)?.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let words: Vec<String> = f[1].split(' ').map(String::from).collect();
        let sent = benepar_rs::Sentence { space_after: vec![true; words.len()], words: words.clone() };
        let parse = parser.parse_readings(&sent, k, max_gap)?;
        let rank = |spec: &str| {
            let cs = constraints(spec, &words);
            parse.trees.iter().position(|(_, t)| satisfies(t, &cs)).map_or("-".to_string(), |p| (p + 1).to_string())
        };
        let (a, b) = (rank(f[2]), rank(f[3]));
        n += 1;
        readings += parse.trees.len();
        both += usize::from(a != "-" && b != "-");
        println!("{}\t{}\treadings={}\tA@{a} B@{b}\t{}", f[0], f[1], parse.trees.len(), f[4]);
        if show {
            for (score, t) in &parse.trees {
                println!("    {score:7.2} {t}");
            }
        }
    }
    eprintln!("{n} sentences, {:.1} readings each, both readings found in {both}", readings as f32 / n.max(1) as f32);
    Ok(())
}
