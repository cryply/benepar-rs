#!/usr/bin/env python3
"""Build data/pos.txt from the WordNet 3.0 database files.

Usage: tools/wordnet_pos.py /path/to/WordNet-3.0/dict > data/pos.txt

One line per single word that WordNet has in more than one part of speech:
the word, a space, and its parts of speech as letters, n noun, v verb,
a adjective, r adverb ("duck nv", "left nvar"). Inflected forms from the
exception lists count for the part of speech of their lemma ("flies" from
"fly" is a verb, and a noun too since the noun list has "flies" -> "fly").
"""
import sys

dict_dir = sys.argv[1]
pos = {}
for letter, name in (("n", "noun"), ("v", "verb"), ("a", "adj"), ("r", "adv")):
    with open(f"{dict_dir}/index.{name}") as f:
        for line in f:
            if line.startswith(" "):
                continue
            word = line.split(" ", 1)[0]
            if "_" not in word and "-" not in word:
                pos.setdefault(word, set()).add(letter)
    with open(f"{dict_dir}/{name}.exc") as f:
        for line in f:
            form = line.split()[0]
            if "_" not in form and "-" not in form:
                pos.setdefault(form, set()).add(letter)

for word in sorted(pos):
    if len(pos[word]) > 1 and word.isalpha():
        print(word, "".join(l for l in "nvar" if l in pos[word]))
