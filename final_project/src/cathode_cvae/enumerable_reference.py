"""Finite vacancy catalogues and exact input contracts for reference calculations.

Codes are lexicographic vacancy masks: the first parent site is the highest bit.
Enumeration knows site geometry and symmetry, but never energies or role labels.
"""
from math import comb

import numpy as np

from .data import validate_permutation_group


def permutation_byte_tables(permutations):
    """Tables map an integer vacancy code through source-to-destination actions."""
    p = np.asarray(permutations, dtype=int)
    validate_permutation_group(p)
    n = p.shape[1]
    if not 1 <= n <= 30:
        raise ValueError("This bounded catalogue uses 1..30 sites and uint32 codes")
    tables = np.zeros(((n + 7) // 8, len(p), 256), dtype=np.uint32)
    for byte in range(len(tables)):
        for bit in range(8):
            numeric_bit = byte * 8 + bit
            if numeric_bit >= n:
                continue
            source_site = n - 1 - numeric_bit
            destination_weight = np.left_shift(np.uint32(1),
                                               (n - 1 - p[:, source_site]).astype(np.uint32))
            selected = np.flatnonzero((np.arange(256) >> bit) & 1)
            tables[byte, :, selected] |= destination_weight[None, :]
    return tables


def transform_code(code, tables):
    result = np.zeros(tables.shape[1], dtype=np.uint32)
    for byte in range(len(tables)):
        result |= tables[byte, :, (int(code) >> (8 * byte)) & 255]
    return result


def enumerate_catalogue(permutations, maximum_sites=24):
    """Visit each orbit once, retaining a full raw-code-to-orbit lookup.

    The largest array has 2**N int32 entries (64 MiB at N=24). Each orbit
    representative is expanded through its finite group rather than constructing
    all raw masks x operations x sites. First-unvisited integer is canonical.
    """
    p = np.asarray(permutations, dtype=int)
    n = p.shape[1]
    if not 1 <= n <= maximum_sites:
        raise ValueError("Site count exceeds explicit exhaustive catalogue cap")
    tables = permutation_byte_tables(p)
    lookup = np.full(1 << n, -1, dtype=np.int32)
    representatives, multiplicity = [], []
    for code in range(1 << n):
        if lookup[code] >= 0:
            continue
        orbit = np.unique(transform_code(code, tables))
        if int(orbit.min()) != code or np.any(lookup[orbit] >= 0):
            raise AssertionError("Actions disagree with canonical orbit traversal")
        lookup[orbit] = len(representatives)
        representatives.append(code)
        multiplicity.append(len(orbit))
    codes = np.asarray(representatives, dtype=np.uint32)
    weights = np.left_shift(np.uint32(1), np.arange(n - 1, -1, -1, dtype=np.uint32))
    masks = ((codes[:, None] & weights) != 0).astype(np.uint8)
    occupancy = 1 - masks
    counts = occupancy.sum(1).astype(np.int64)
    multiplicity = np.asarray(multiplicity, dtype=np.int64)
    table = []
    for retained in range(n + 1):
        take = counts == retained
        if int(multiplicity[take].sum()) != comb(n, retained):
            raise AssertionError("Multiplicity does not reproduce raw fixed-count space")
        table.append(dict(n_target=retained, labelled_masks=comb(n, retained),
                          symmetry_orbits=int(take.sum())))
    return dict(occupancy=occupancy, masks=masks,
                canonical_vacancy_codes=codes, raw_to_orbit=lookup,
                multiplicity=multiplicity, n_target=counts, counts=table)


def burnside_counts(permutations):
    """Independent cycle-polynomial orbit counts, by occupied-site count."""
    p = np.asarray(permutations, dtype=int)
    n = p.shape[1]
    sums = np.zeros(n + 1, dtype=np.int64)
    for action in p:
        seen, lengths = set(), []
        for start in range(n):
            if start in seen:
                continue
            current, length = start, 0
            while current not in seen:
                seen.add(current)
                current = int(action[current])
                length += 1
            lengths.append(length)
        coefficient = [1] + [0] * n
        for length in lengths:
            for count in range(n, length - 1, -1):
                coefficient[count] += coefficient[count - length]
        sums += coefficient
    if np.any(sums % len(p)):
        raise AssertionError("Burnside sum not divisible by group order")
    return sums // len(p)
