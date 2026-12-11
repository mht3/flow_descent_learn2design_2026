"""Prepare the Differometor-30k corpus with the Round 3 split and symmetries."""

import functools
import re

import h5py
import numpy as np
import torch
from dfbench.problems.uifo import topology_from_string, topology_to_string
from differometor.setups import constrain_inter_grid_cell_spaces, uifo

from submission import N_FEATS, label_of, tokenize

PERIOD_MIRROR = 180.0
PERIOD_ANGLE = 180.0
PERIOD_BS = 180.0 / np.cos(np.radians(45.0))
BOUND = 360.0
BOUNDS = {
    "reflectivity": (1e-12, 0.999999999999),
    "tuning": (-360.0, 360.0),
    "mass": (0.01, 200.0),
    "db": (0.0, 10.0),
    "angle": (-360.0, 360.0),
    "length": (0.1, 4000.0),
    "power": (0.0, 200.0),
}

ROLE_ROT = {"ml": "mt", "mt": "mr", "mr": "mb", "mb": "ml"}  # clockwise 90 degrees
ORIENT_ROT = {"left": "top", "top": "right", "right": "bottom", "bottom": "left"}
ROLE_REFL = {"ml": "mr", "mr": "ml", "mt": "mt", "mb": "mb"}  # left-right mirror image
ORIENT_REFL = {"left": "top", "top": "left", "right": "bottom", "bottom": "right"}


def names_of(pair):
    return [p[0] for p in pair] if not isinstance(pair[0], str) else [pair[0]]


def prop_of(pair):
    return pair[1] if isinstance(pair[0], str) else pair[0][1]


@functools.cache
def pairs_for(topology, size):
    """``optimization_pairs`` of a topology (same order as ``dfbench.Objective``), cached per topology."""
    centers, boundaries = topology_from_string(topology, size)
    setup, _ = uifo(size=size, mode="space_modulation", random=True, centers=centers, boundaries=boundaries)
    properties = ("reflectivity", "tuning", "db", "angle", "power", "mass", "length")
    pairs = constrain_inter_grid_cell_spaces(setup.parameters, properties)
    return tuple(tuple(p) if isinstance(p[0], str) else tuple(map(tuple, p)) for p in pairs)


def is_beamsplitter(name):
    """Components built as differometor ``beamsplitter`` (alpha = 45): centre cells and the homodyne ``bhbs``."""
    return name.startswith("center") or name.endswith("bhbs")


@functools.cache
def periods_for(pairs):
    """Per-parameter period in degrees (0 = not periodic)."""
    out = np.zeros(len(pairs))
    for i, p in enumerate(pairs):
        prop, name = prop_of(p), names_of(p)[0]
        if prop == "tuning":
            out[i] = PERIOD_BS if is_beamsplitter(name) else PERIOD_MIRROR
        elif prop == "angle":
            out[i] = PERIOD_ANGLE
    return out


def random_equivalent(params, pairs, rng):
    """Replace every periodic value by a uniformly chosen equivalent ``v + k * period`` inside [-360, 360]."""
    params = np.asarray(params, dtype=np.float64).copy()
    periods = periods_for(pairs)
    for i in np.nonzero(periods)[0]:
        P = periods[i]
        kmin = int(np.ceil((-BOUND - params[i]) / P))
        kmax = int(np.floor((BOUND - params[i]) / P))
        params[i] += P * rng.integers(kmin, kmax + 1)
    return params


def is_reflectable(topology):
    return not any(ch in "EFGH" for ch in topology.split("-")[0])


def _coord_rot(x, y, n):
    return y, n + 1 - x


def _coord_refl(x, y, n):
    return x, n + 1 - y


def _transform_name(name, n, coord_fn, role_map):
    if "_" in name:
        a, b = name.split("_")
        return _transform_name(a, n, coord_fn, role_map), _transform_name(b, n, coord_fn, role_map)
    m = re.match(r"([a-z]+?)(\d)(\d)([a-z]*)$", name)
    stem, x, y, suffix = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    x2, y2 = coord_fn(x, y, n)
    return f"{role_map.get(stem, stem)}{x2}{y2}{suffix}"


def _transform_topology(topology, n, coord_fn, orient_map):
    centers, boundaries = topology_from_string(topology, n)
    c2 = {}
    b2 = {}
    for key, (ctype, orient) in centers.items():
        x2, y2 = coord_fn(int(key[0]), int(key[1]), n)
        c2[f"{x2}{y2}"] = (ctype, orient_map[orient])
    for key, btype in boundaries.items():
        x2, y2 = coord_fn(int(key[0]), int(key[1]), n)
        b2[f"{x2}{y2}"] = btype
    return topology_to_string(c2, b2, n)


@functools.cache
def permutation(topology, n, reflect):
    """One generator (rotation or reflection): returns the new topology string and the parameter permutation."""
    coord_fn, role_map, orient_map = (
        (_coord_refl, ROLE_REFL, ORIENT_REFL) if reflect else (_coord_rot, ROLE_ROT, ORIENT_ROT)
    )
    topo2 = _transform_topology(topology, n, coord_fn, orient_map)
    src, dst = pairs_for(topology, n), pairs_for(topo2, n)

    def key(pair):
        return (prop_of(pair), frozenset(frozenset(nm.split("_")) for nm in names_of(pair)))

    def key_t(pair):
        t = []
        for nm in names_of(pair):
            r = _transform_name(nm, n, coord_fn, role_map)
            t.append(frozenset(r) if isinstance(r, tuple) else frozenset([r]))
        return (prop_of(pair), frozenset(t))

    index = {key(p): j for j, p in enumerate(dst)}
    out = np.full(len(dst), -1, dtype=int)
    for i, p in enumerate(src):
        out[index[key_t(p)]] = i
    if (out < 0).any():
        raise RuntimeError("unmapped parameters")
    return topo2, out


def images(topology, size, params):
    for reflect in (False, True):
        if reflect and not is_reflectable(topology):
            break
        current, values = topology, params
        if reflect:
            current, order = permutation(current, size, True)
            values = values[order]
        for rotation in range(4):
            yield current, values
            if rotation < 3:
                current, order = permutation(current, size, False)
                values = values[order]


def orbit_key(topology, size):
    """Lexicographically smallest string over all 8 dihedral images (used to split by orbit, not by string)."""
    images = []
    for reflect in (False, True):
        t = _transform_topology(topology, size, _coord_refl, ORIENT_REFL) if reflect else topology
        for _ in range(4):
            images.append(t)
            t = _transform_topology(t, size, _coord_rot, ORIENT_ROT)
    return min(images)


@functools.cache
def bounds(pairs):
    return np.array([BOUNDS[prop_of(p)] for p in pairs]).T


def prepare_data(path):
    """Hold out entire topology orbits, augment training rows, then standardize logits."""
    with h5py.File(path, "r") as h:
        entries = h["entries"][:]
        pool = h["bounded_params"][:]
    if len(entries) == 0:
        raise ValueError("The corpus contains no designs.")
    rng = np.random.default_rng(0)
    topologies = [(e["topology_string"].decode(), int(e["size"])) for e in entries]
    keys = {key: orbit_key(*key) for key in set(topologies)}
    orbits = [keys[key] for key in topologies]
    unique, counts = np.unique(orbits, return_counts=True)
    orbit_counts = dict(zip(unique, counts))
    eligible = unique[counts < 50]
    rng.shuffle(eligible)
    held = set()
    total = 0
    for orbit in eligible:
        if total >= 0.05 * len(entries):
            break
        held.add(orbit)
        total += orbit_counts[orbit]

    # Preserve corpus order within each split and assign pattern IDs on first use.
    patterns, topology_ids = {}, {}
    features, labels = [], []
    rows, ids, losses = [], [], []
    for validation in (False, True):
        for entry, (topology, size), orbit in zip(entries, topologies, orbits):
            if (orbit in held) != validation:
                continue
            offset = int(entry["param_offset"])
            params = pool[offset : offset + int(entry["param_length"])]
            variants = [(topology, params)] if validation else images(topology, size, params)
            for name, values in variants:
                pairs = pairs_for(name, size)
                if name not in topology_ids:
                    topology_ids[name] = len(features)
                    for p in pairs:
                        pattern = re.sub(r"[0-9]+", "#", names_of(p)[0])
                        patterns.setdefault(pattern, len(patterns) + 1)
                    features.append(tokenize(pairs, name, size, patterns))
                    labels.append([label_of(p) for p in pairs])
                lo, hi = bounds(pairs)
                copies = [values] if validation else [values, random_equivalent(values, pairs, rng)]
                for copy in copies:
                    unit = np.clip((copy - lo) / (hi - lo), 1e-7, 1 - 1e-7)
                    rows.append(np.log(unit / (1 - unit)).astype(np.float32))
                    ids.append(topology_ids[name])
                    losses.append(entry["loss"])
        if not validation:
            n_train = len(rows)
    if not 0 < n_train < len(rows):
        raise ValueError("The corpus needs both training and eligible held-out topology orbits.")

    # Store descriptors once per topology. Fit each label on training tokens only.
    width = 32 * ((max(map(len, rows)) + 31) // 32)
    feats = torch.zeros(len(features), width, N_FEATS, dtype=torch.long)
    mask = torch.zeros(len(features), width, dtype=torch.bool)
    label_codes = np.full((len(features), width), -1)
    vocabulary = {}
    for i, (table, names) in enumerate(zip(features, labels)):
        feats[i, : len(table)] = table
        mask[i, : len(table)] = True
        label_codes[i, : len(table)] = [vocabulary.setdefault(k, len(vocabulary)) for k in names]

    z = np.zeros((len(rows), width), dtype=np.float32)
    for i, row in enumerate(rows):
        z[i, : len(row)] = row
    del rows
    ids = np.array(ids)
    grouped = [[] for _ in vocabulary]
    for start in range(0, n_train, 2048):
        chunk = slice(start, min(start + 2048, n_train))
        codes = label_codes[ids[chunk]]
        for code in np.unique(codes[codes >= 0]):
            grouped[code].append(z[chunk][codes == code])
    stats = {}
    means = np.zeros(len(vocabulary) + 1, dtype=np.float32)
    scales = np.ones_like(means)
    for name, code in vocabulary.items():
        values = np.concatenate(grouped[code])
        stats[name] = float(values.mean()), float(values.std() + 1e-3)
        means[code], scales[code] = stats[name]
    for start in range(0, len(z), 2048):
        chunk = slice(start, start + 2048)
        codes = label_codes[ids[chunk]]
        z[chunk] = (z[chunk] - means[codes]) / scales[codes]
    return {
        "z": torch.from_numpy(z),
        "ids": torch.from_numpy(ids),
        "feats": feats,
        "mask": mask,
        "loss": torch.tensor(losses, dtype=torch.float32),
        "n_train": n_train,
        "patterns": patterns,
        "stats": stats,
    }
