#!/usr/bin/env python3
"""Build data/nouns.txt from the WordNet 3.0 database files.

Usage: tools/wordnet_nouns.py /path/to/WordNet-3.0/dict > data/nouns.txt

One line per single-word noun: the word, a space, and one letter per
sense in sense order (most frequent first), without repeats:

  P person   A animal   T time   L location   G group
  B abstract (act, attribute, cognition, communication, event, feeling,
    motive, phenomenon, process, relation, state)
  O other (artifact, body, food, object, plant, possession, quantity,
    shape, substance)

The letter comes from the lexicographer file of the synset. Synsets in
noun.Tops (entity, person, animal, ...) are classed by what they descend
from: person, animal, or other.
"""
import re
import sys

LEXFILE = {
    3: None, 4: 'B', 5: 'A', 6: 'O', 7: 'B', 8: 'O', 9: 'B', 10: 'B',
    11: 'B', 12: 'B', 13: 'O', 14: 'G', 15: 'L', 16: 'B', 17: 'O',
    18: 'P', 19: 'B', 20: 'O', 21: 'O', 22: 'B', 23: 'O', 24: 'B',
    25: 'O', 26: 'B', 27: 'O', 28: 'T',
}
PERSON = '00007846'
ANIMAL = '00015388'


def main(dict_dir):
    lexfile = {}
    hyper = {}
    for line in open(f'{dict_dir}/data.noun'):
        if line.startswith(' '):
            continue
        f = line.split()
        off = f[0]
        lexfile[off] = int(f[1])
        n = int(f[3], 16)
        i = 4 + 2 * n
        p = int(f[i])
        ups = []
        for k in range(p):
            sym, target, pos = f[i + 1 + 3 * k: i + 4 + 3 * k]
            if sym in ('@', '@i'):
                ups.append(target)
        hyper[off] = ups

    memo = {}

    def descends(off, root):
        key = (off, root)
        if key in memo:
            return memo[key]
        memo[key] = False
        r = off == root or any(descends(u, root) for u in hyper.get(off, ()))
        memo[key] = r
        return r

    def category(off):
        c = LEXFILE[lexfile[off]]
        if c is not None:
            return c
        if descends(off, PERSON):
            return 'P'
        if descends(off, ANIMAL):
            return 'A'
        return 'O'

    for line in open(f'{dict_dir}/index.noun'):
        if line.startswith(' '):
            continue
        f = line.split()
        word = f[0]
        if not re.fullmatch(r'[a-z]+', word):
            continue
        p = int(f[3])
        cats = ''
        for off in f[6 + p:]:
            c = category(off)
            if c not in cats:
                cats += c
        print(word, cats)


if __name__ == '__main__':
    main(sys.argv[1])
