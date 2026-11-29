//! Print what the second resolver (resolve.rs) makes of a text: every
//! mention with its role, clause and candidates. For debugging.
//!
//!   cargo run --release --example resolve_dump -- --model-dir MODEL --text FILE --sentence 107

use anyhow::{Context, Result};
use benepar_rs::resolve::{self, Kind};
use benepar_rs::{model, text};
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long, env = "BENEPAR_MODEL")]
    model_dir: PathBuf,
    #[arg(long)]
    text: PathBuf,
    /// Only this sentence (index) and its candidates
    #[arg(long)]
    sentence: Option<usize>,
    #[arg(long, default_value_t = 4)]
    threads: usize,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let data = std::fs::read_to_string(&a.text)?;
    let mut sents = Vec::new();
    let mut paragraphs = Vec::new();
    for p in data.lines().map(str::trim).filter(|l| !l.is_empty()) {
        paragraphs.push(sents.len());
        sents.extend(text::sentences(p));
    }
    let mut parser = model::Parser::load(&a.model_dir).context("loading model")?;
    let mut trees = Vec::new();
    for chunk in sents.chunks(200) {
        for r in parser.parse_sentences_lenient(chunk, 1, 1, a.threads) {
            let p = r.map_err(|e| anyhow::anyhow!("parse failed: {e}"))?;
            trees.push(p.trees[0].1.clone());
        }
    }
    let doc = resolve::analyze(&trees, &paragraphs);
    for m in &doc.mentions {
        if a.sentence.is_some_and(|s| s != m.sentence) {
            continue;
        }
        let flags = [
            (m.conjunct, "conjunct"),
            (m.negative, "negative"),
            (m.expletive, "expletive"),
            (m.indefinite, "indefinite"),
            (m.reflexive, "reflexive"),
            (m.possessive, "possessive"),
        ]
        .iter()
        .filter(|(f, _)| *f)
        .map(|(_, n)| *n)
        .collect::<Vec<_>>()
        .join(",");
        println!(
            "s{} {}-{} {:?} {:?} {:?} {:?} {:?} clause={} np={:?} {}",
            m.sentence,
            m.start,
            m.end,
            m.text,
            m.kind,
            m.role,
            m.class,
            m.gender,
            m.clause,
            m.np_parent.map(|p| doc.mentions[p].text.clone()),
            flags
        );
        if m.kind == Kind::Pronoun {
            for (j, s) in m.candidates.iter().take(5) {
                let c = &doc.mentions[*j];
                println!("    {s:5.2} s{} {:?}", c.sentence, c.text);
            }
        }
    }
    Ok(())
}
