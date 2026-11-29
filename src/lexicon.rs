//! What a common noun names: a person, an animal, a time, a place, a
//! group, something abstract, or some other thing. The classes come from
//! the WordNet 3.0 lexicographer files (data/nouns.txt, built by
//! tools/wordnet_nouns.py); the gender of person nouns is a short list of
//! this crate's own.
//!
//! Each word carries one class per sense, most frequent sense first, so a
//! caller can ask for the usual reading ("driver" is a person) or for any
//! reading ("creature" can be a person).

use std::collections::HashMap;
use std::sync::LazyLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    Person,
    Animal,
    Time,
    Location,
    Group,
    Abstract,
    Other,
}

impl Class {
    fn from_letter(c: u8) -> Option<Class> {
        Some(match c {
            b'P' => Class::Person,
            b'A' => Class::Animal,
            b'T' => Class::Time,
            b'L' => Class::Location,
            b'G' => Class::Group,
            b'B' => Class::Abstract,
            b'O' => Class::Other,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gender {
    Male,
    Female,
}

static NOUNS: LazyLock<HashMap<&'static str, &'static str>> = LazyLock::new(|| {
    include_str!("../data/nouns.txt")
        .lines()
        .filter_map(|l| l.split_once(' '))
        .collect()
});

const FEMALE: &[&str] = &[
    "woman", "lady", "girl", "mother", "sister", "daughter", "wife", "widow", "aunt", "niece", "grandmother", "queen", "princess",
    "actress", "waitress", "nun", "bride", "stepmother", "stepdaughter", "madam", "mrs", "miss", "mistress", "maid", "heroine",
    "mother-in-law", "sister-in-law", "daughter-in-law", "goddess", "countess", "duchess", "empress", "lass", "maiden", "matron",
    "governess", "housewife", "nanny", "schoolgirl", "stepsister", "granddaughter", "godmother", "hostess", "spinster",
];
const MALE: &[&str] = &[
    "man", "gentleman", "boy", "father", "brother", "son", "husband", "widower", "uncle", "nephew", "grandfather", "king", "prince",
    "actor", "waiter", "monk", "groom", "stepfather", "stepson", "sir", "mr", "lad", "fellow", "chap", "guy", "hero",
    "father-in-law", "brother-in-law", "son-in-law", "god", "count", "duke", "emperor", "earl", "lord", "baron", "knight",
    "schoolboy", "stepbrother", "grandson", "godfather", "host", "bachelor", "priest", "bishop", "pope", "squire", "monsieur",
];

// Irregular plurals that a suffix rule cannot undo.
const PLURALS: &[(&str, &str)] = &[
    ("men", "man"),
    ("women", "woman"),
    ("children", "child"),
    ("people", "person"),
    ("feet", "foot"),
    ("teeth", "tooth"),
    ("geese", "goose"),
    ("mice", "mouse"),
    ("oxen", "ox"),
    ("wives", "wife"),
    ("lives", "life"),
    ("knives", "knife"),
    ("wolves", "wolf"),
    ("leaves", "leaf"),
    ("halves", "half"),
    ("gentlemen", "gentleman"),
    ("policemen", "policeman"),
];

/// The singular form of a noun, or the noun itself. A plural that is an
/// entry of its own ("acres", "glasses") still goes to its singular.
pub fn singular(word: &str) -> String {
    let w = word.to_lowercase();
    if let Some((_, s)) = PLURALS.iter().find(|(p, _)| *p == w) {
        return s.to_string();
    }
    let candidates: [Option<String>; 4] = [
        w.strip_suffix("ies").map(|s| format!("{s}y")),
        w.strip_suffix("es").filter(|s| s.ends_with('s') || s.ends_with('x') || s.ends_with("ch") || s.ends_with("sh") || s.ends_with('z')).map(str::to_string),
        w.strip_suffix("es").map(str::to_string),
        w.strip_suffix('s').filter(|s| !s.ends_with('s')).map(str::to_string),
    ];
    for c in candidates.into_iter().flatten() {
        if NOUNS.contains_key(c.as_str()) {
            return c;
        }
    }
    w
}

/// The classes of a noun, most frequent sense first; empty for a word
/// WordNet does not have.
pub fn classes(word: &str) -> Vec<Class> {
    let s = singular(word);
    NOUNS.get(s.as_str()).map(|c| c.bytes().filter_map(Class::from_letter).collect()).unwrap_or_default()
}

/// The class of the usual reading of a noun.
pub fn class(word: &str) -> Option<Class> {
    classes(word).first().copied()
}

/// Whether the noun has the class in any reading.
pub fn can_be(word: &str, c: Class) -> bool {
    classes(word).contains(&c)
}

pub fn gender(word: &str) -> Option<Gender> {
    let s = singular(word);
    if FEMALE.contains(&s.as_str()) {
        Some(Gender::Female)
    } else if MALE.contains(&s.as_str()) {
        Some(Gender::Male)
    } else {
        None
    }
}

/// A noun that names a person in its usual reading, or has a gender.
pub fn is_person(word: &str) -> bool {
    gender(word).is_some() || class(word) == Some(Class::Person)
}

/// A noun that names an animal in its usual reading.
pub fn is_animal(word: &str) -> bool {
    class(word) == Some(Class::Animal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usual_readings() {
        assert_eq!(class("driver"), Some(Class::Person));
        assert_eq!(class("answer"), Some(Class::Abstract));
        assert_eq!(class("poker"), Some(Class::Other));
        assert_eq!(class("reptile"), Some(Class::Animal));
        assert_eq!(class("instant"), Some(Class::Time));
        assert_eq!(class("calcutta"), Some(Class::Location));
        assert_eq!(class("inspection"), Some(Class::Abstract));
        assert_eq!(class("qwertyuiop"), None);
    }

    #[test]
    fn any_reading() {
        assert!(can_be("creature", Class::Person));
        assert!(!is_person("creature"));
        assert!(is_person("occupant"));
        assert!(is_person("coroner"));
    }

    #[test]
    fn plurals() {
        assert_eq!(singular("gipsies"), "gipsy");
        assert_eq!(singular("acres"), "acre");
        assert_eq!(singular("women"), "woman");
        assert_eq!(singular("glasses"), "glass");
        assert_eq!(singular("boxes"), "box");
        assert!(is_person("ladies"));
        assert_eq!(gender("ladies"), Some(Gender::Female));
    }
}
