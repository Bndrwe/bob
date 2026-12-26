#!/usr/bin/env python3
"""Make blendshapes (glTF morph targets) from versions of one Bob model: a blink, a smile, an open mouth.

Give a script a value for each shape, `blink = 0`, and use it where the shape is made:

    eye = sphere(0.03) | scale(1, 0.4, 1.25 - 1.15*blink) | move(0.08, -0.19, 0.73)

Save the model once as it is and once for each shape, then join the files:

    bob eval --scene --out face.glb face.pipe
    bob eval --scene --set blink=1 --out blink.glb face.pipe
    python3 tools/glb_shapes.py face.glb out.glb blink=blink.glb

Every mesh that a version changes gets a shape with that name, for positions and normals. A game
engine, a face tracker or an animation then turns it up from 0 to 1. The rest of the file (materials,
skeleton, clips) is the first one's.

Bob writes a part's triangles in the order it made them, so versions fit when a value only moves
points: move, scale, rot, bend, the points of a tube or a loft. A value that changes how many
segments there are, or that a cut or remesh() depends on, makes another mesh. That is reported and
nothing is written. So are points of one part that touch in the first model and part in a version:
leave a hair between the lips of a shut mouth.

usage: glb_shapes.py BASE.glb OUT.glb NAME=VERSION.glb [NAME=VERSION.glb ...]
"""
import argparse
from collections import Counter
import math
import struct
import sys

from glb_uv import FLOAT, IDENTITY, node_matrix, packed_numbers, placed, read_glb, times, write_glb

SIZES = {5120: ('b', 1), 5121: ('B', 1), 5122: ('h', 2), 5123: ('H', 2), 5125: ('I', 4), FLOAT: ('f', 4)}
PARTS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def _layout(doc, index):
    acc = doc['accessors'][index]
    if 'sparse' in acc or 'bufferView' not in acc:
        raise ValueError(f'accessor {index}: expected plain data')
    size = SIZES[acc['componentType']][1] * PARTS[acc['type']]
    view = doc['bufferViews'][acc['bufferView']]
    start, step = view.get('byteOffset', 0) + acc.get('byteOffset', 0), view.get('byteStride', size)
    return start, step, size


def items(doc, binary, index):
    """An accessor's items: [bytes]."""
    acc = doc['accessors'][index]
    start, step, size = _layout(doc, index)
    return [bytes(binary[start + i * step:start + i * step + size]) for i in range(acc['count'])]


def numbers(doc, binary, index):
    acc = doc['accessors'][index]
    form = f"<{PARTS[acc['type']]}{SIZES[acc['componentType']][0]}"
    start, step, _ = _layout(doc, index)
    packed = packed_numbers(binary, form, start, step, acc['count'])
    if packed is not None:
        return packed
    return [struct.unpack(form, raw) for raw in items(doc, binary, index)]


def append(doc, binary, raw, target=34962):
    """A new buffer view over `raw`. Returns its number."""
    binary.extend(b'\0' * (-len(binary) % 4))
    doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(raw), 'target': target})
    binary.extend(raw)
    return len(doc['bufferViews']) - 1


def vectors(doc, binary, values, bounds=False):
    """A new accessor of 3D vectors. Returns its number."""
    raw = b''.join(struct.pack('<3f', *v) for v in values)
    acc = {'bufferView': append(doc, binary, raw), 'componentType': FLOAT, 'count': len(values), 'type': 'VEC3'}
    if bounds:
        kept = list(struct.iter_unpack('<3f', raw))
        acc.update(min=[min(v[k] for v in kept) for k in range(3)], max=[max(v[k] for v in kept) for k in range(3)])
    doc['accessors'].append(acc)
    return len(doc['accessors']) - 1


def corners(doc, binary, prim):
    """The place and the normal of each corner of each triangle, in order, and the vertex it is."""
    idx = [i for i, in numbers(doc, binary, prim['indices'])]
    pos, nrm = (numbers(doc, binary, prim['attributes'][a]) for a in ('POSITION', 'NORMAL'))
    return [pos[i] for i in idx], [nrm[i] for i in idx], idx


def one_part(mesh, name):
    prims = mesh['primitives']
    if len(prims) != 1 or 'indices' not in prims[0] or prims[0].get('mode', 4) != 4:
        raise ValueError(f'{name}: expected one list of triangles, as Bob writes it')
    return prims[0]


def halves(pos, t):
    """Whether triangles t and t + 1 can be a quad as Bob splits it: corners a b c, a c d."""
    k = 3 * t
    return 0 <= k and k + 6 <= len(pos) and pos[k] == pos[k + 3] and pos[k + 2] == pos[k + 4]


def partners(base, version):
    """For each corner of a mesh, its corner in another version of it, or None if they are not one
    mesh. Corners come in one order, but Bob splits a warped quad along its shorter diagonal, from
    its first corner or its second (src/mesh.rt, `quad_split`), and a shape can change which. So
    the corners are followed from neighbour to neighbour: a quad whose points do not land where
    the triangles beside it put them is turned by one corner."""
    if len(base) != len(version):
        return None
    # Straight through if every occurrence of a point still agrees. This is
    # the first choice of follow() and needs no triangle neighbourhoods.
    if len(base) % 3 == 0:
        direct = {}
        for p, q in zip(base, version):
            if direct.setdefault(p, q) != q:
                break
        else:
            return list(range(len(base)))
        del direct

    around, count = {}, len(base) // 3
    for c, p in enumerate(base):
        around.setdefault(p, []).append(c // 3)

    def ways(t):
        """The ways triangle t can lie in the version, as [(corner, its partner)]: as it is, or in a
        quad split from the next corner or the one before."""
        yield [(3 * t + i, 3 * t + i) for i in range(3)]
        for q in (t, t - 1):
            if halves(base, q) and halves(version, q):
                ring = [3 * q + i for i in (0, 1, 2, 5)]
                for turn in (1, 3):
                    yield [(3 * q + i, ring[(at + turn) % 4]) for i, at in enumerate((0, 1, 2, 0, 2, 3))]

    def follow(seed, first):
        went, mine, todo = {}, {}, [seed]
        while todo:
            t = todo.pop()
            if t in mine:
                continue
            for way in [first] if not mine else ways(t):
                if all(went.get(base[c], version[d]) == version[d] for c, d in way) and not any(c // 3 in mine for c, _ in way):
                    break
            else:
                return None
            for c, d in way:
                went[base[c]] = version[d]
                mine.setdefault(c // 3, []).append(d)
                todo.extend(n for n in around[base[c]] if n not in mine)
        return mine

    out = {}
    for t in range(count):
        if t not in out:
            got = next((f for f in (follow(t, way) for way in ways(t)) if f), None)
            if got is None:
                return None
            out.update(got)
    return [d for t in range(count) for d in out[t]]


def mesh_spots(doc):
    """For each mesh, the [(node_index, node_name, world_matrix)] of nodes that show it.
    A skinned mesh's node transform is ignored by glTF; its rest vertices are already placed."""
    nodes = doc.get('nodes', [])
    children = {c for n in nodes for c in n.get('children', [])}
    world, todo = {}, [(i, IDENTITY) for i in range(len(nodes)) if i not in children]
    while todo:
        i, up = todo.pop()
        if i in world:
            continue
        world[i] = times(up, node_matrix(nodes[i]))
        todo.extend((c, world[i]) for c in nodes[i].get('children', []))
    out = [[] for _ in doc.get('meshes', [])]
    for i, node in enumerate(nodes):
        if 'mesh' in node:
            m = IDENTITY if 'skin' in node else world.get(i, IDENTITY)
            out[node['mesh']].append((i, node.get('name'), m))
    return out


def invert_affine(m, name):
    """Inverse of a glTF column-major affine matrix."""
    if m == IDENTITY:
        return IDENTITY
    if not all(math.isfinite(x) for x in m) or m[3] != 0 or m[7] != 0 or m[11] != 0 or m[15] != 1:
        raise ValueError(f'{name}: non-affine node transform')
    a, b, c, t = m[0:3], m[4:7], m[8:11], m[12:15]
    cross = lambda p, q: (p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0])
    dot = lambda p, q: p[0] * q[0] + p[1] * q[1] + p[2] * q[2]
    ca, cb, cc = cross(b, c), cross(c, a), cross(a, b)
    det = dot(a, ca)
    scale = math.hypot(*a) * math.hypot(*b) * math.hypot(*c)
    if not (math.isfinite(det) and math.isfinite(scale)) or scale == 0 or abs(det) <= 1e-12 * scale:
        raise ValueError(f'{name}: singular node transform')
    inv = (
        ca[0] / det, cb[0] / det, cc[0] / det, 0.0,
        ca[1] / det, cb[1] / det, cc[1] / det, 0.0,
        ca[2] / det, cb[2] / det, cc[2] / det, 0.0,
        -dot(ca, t) / det, -dot(cb, t) / det, -dot(cc, t) / det, 1.0,
    )
    if not all(math.isfinite(x) for x in inv):
        raise ValueError(f'{name}: singular node transform')
    return inv


def relative(base_m, ver_m, name):
    """Transform from a version's mesh space into the base's mesh space: inv(base_m) * ver_m."""
    if not all(math.isfinite(x) for x in ver_m) or ver_m[3] != 0 or ver_m[7] != 0 or ver_m[11] != 0 or ver_m[15] != 1:
        raise ValueError(f'{name}: non-affine node transform')
    if base_m == ver_m:
        return IDENTITY
    return times(invert_affine(base_m, name), ver_m)


def transform_corners(m, pos, nrm):
    """Move a version's corners and unit normals into the base's mesh space."""
    if m == IDENTITY:
        return pos, nrm
    p, n = placed(m, pos, nrm)
    a, b, c = m[0:3], m[4:7], m[8:11]
    det = a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])
    sign = -1.0 if det < 0 else 1.0
    unit = []
    for orig, v in zip(nrm, n):
        d = math.hypot(*v)
        unit.append(tuple(sign * x / d for x in v) if d else orig)
    return p, unit


def add_shapes(doc, binary, versions, least=1e-6):
    """Give the meshes of `doc` a shape for each (name, doc, binary) that moves them. Returns
    {mesh name: [shape names]}."""
    if len({name for name, *_ in versions}) != len(versions):
        raise ValueError('two shapes have one name')
    meshes = doc.get('meshes', [])
    names = [m.get('name', f'mesh {i}') for i, m in enumerate(meshes)]
    for name, other, _ in versions:
        if [m.get('name', f'mesh {i}') for i, m in enumerate(other.get('meshes', []))] != names:
            raise ValueError(f'{name}: not the same parts as the first model')
    # glb_uv can give instances separate UVs but shared geometry. Splitting a vertex
    # for a shape must not change the indices or attributes of the next instance.
    uses = Counter(i for mesh in meshes for prim in mesh['primitives']
                   for i in (*prim['attributes'].values(), prim.get('indices')))

    def private(index):
        if uses[index] == 1:
            return index
        uses[index] -= 1
        doc['accessors'].append(doc['accessors'][index].copy())
        return len(doc['accessors']) - 1

    base_spots = mesh_spots(doc)
    ver_spots = [mesh_spots(other) for _, other, _ in versions]
    out = {}
    for k in range(len(names)):
        mesh = meshes[k]
        prim = one_part(mesh, names[k])
        pos, nrm, idx = corners(doc, binary, prim)
        raw_versions = [
            (name, *corners(other, data, one_part(other['meshes'][k], names[k]))[:2])
            for name, other, data in versions
        ]
        spots = base_spots[k]
        if not spots:
            for (name, *_), vs in zip(versions, ver_spots):
                if vs[k]:
                    raise ValueError(f'{name}: not the same placements for {names[k]}')
            groups = [(tuple(IDENTITY for _ in versions), [])]
        else:
            for (name, *_), vs in zip(versions, ver_spots):
                if [s[1] for s in vs[k]] != [s[1] for s in spots]:
                    raise ValueError(f'{name}: not the same placements for {names[k]}')
            grouped = {}
            for j, (node_i, _, bm) in enumerate(spots):
                rels = tuple(relative(bm, vs[k][j][2], names[k]) for vs in ver_spots)
                grouped.setdefault(rels, []).append(node_i)
            groups = list(grouped.items())

        group_moved = []
        for rels, node_indices in groups:
            moved = []
            for (name, p0, n0), rel in zip(raw_versions, rels):
                p, n = transform_corners(rel, p0, n0)
                pair = partners(pos, p)
                if pair is None:
                    raise ValueError(f'{name}: the mesh of {names[k]} is not the same ({len(p) // 3} triangles, was {len(pos) // 3}), so its points have no partners')
                p, n = [p[c] for c in pair], [n[c] for c in pair]
                if any(math.dist(a, b) > least for a, b in zip(pos, p)):
                    moved.append((name, p, n))
            group_moved.append((node_indices, moved))
        if not any(m for _, m in group_moved):
            continue
        if prim.get('targets'):
            raise ValueError(f'{names[k]}: has shapes already')

        # Instances of one mesh whose placements move differently need separate meshes.
        targets = [(mesh, prim, group_moved[0][1])]
        for node_indices, moved in group_moved[1:]:
            if not moved and not group_moved[0][1]:
                continue
            clone_prim = dict(prim, attributes=dict(prim['attributes']))
            clone = dict(mesh, primitives=[clone_prim])
            if 'extras' in mesh:
                clone['extras'] = dict(mesh['extras'])
            for i in (*clone_prim['attributes'].values(), clone_prim['indices']):
                uses[i] += 1
            meshes.append(clone)
            new_index = len(meshes) - 1
            for node_i in node_indices:
                doc['nodes'][node_i]['mesh'] = new_index
            targets.append((clone, clone_prim, moved))

        for target_mesh, target_prim, moved in targets:
            if not moved:
                continue
            # Corners of one vertex can part when a version shades them apart: those become more vertices.
            new, first, order = {}, [], []
            for c, i in enumerate(idx):
                key = (i, *((p[c], n[c]) for _, p, n in moved))
                if key not in new:
                    new[key] = len(first)
                    first.append(c)
                order.append(new[key])
            target_prim['attributes'] = {key: private(i) for key, i in target_prim['attributes'].items()}
            target_prim['indices'] = private(target_prim['indices'])
            for index in target_prim['attributes'].values():
                acc, old = doc['accessors'][index], items(doc, binary, index)
                acc.update(bufferView=append(doc, binary, b''.join(old[idx[c]] for c in first)), count=len(first))
                acc.pop('byteOffset', None)
            letter, kind = ('H', 5123) if len(first) <= 65535 else ('I', 5125)
            acc = doc['accessors'][target_prim['indices']]
            acc.update(bufferView=append(doc, binary, struct.pack(f'<{len(order)}{letter}', *order), 34963), componentType=kind)
            acc.pop('byteOffset', None)
            less = lambda a, b: tuple(x - y for x, y in zip(a, b))
            target_prim['targets'] = [{
                'POSITION': vectors(doc, binary, [less(p[c], pos[c]) for c in first], bounds=True),
                'NORMAL': vectors(doc, binary, [less(n[c], nrm[c]) for c in first])} for _, p, n in moved]
            target_mesh['weights'] = [0] * len(moved)
            target_mesh.setdefault('extras', {})['targetNames'] = [name for name, *_ in moved]
            # UV-mapped or split instances can share a name. Keep the shapes of every such mesh.
            reported = out.setdefault(names[k], [])
            reported.extend(name for name, *_ in moved if name not in reported)
    doc['buffers'][0]['byteLength'] = len(binary)
    idle = [name for name, *_ in versions if not any(name in s for s in out.values())]
    if idle:
        raise ValueError(f"{', '.join(idle)}: moves nothing")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('base')
    ap.add_argument('dst')
    ap.add_argument('shapes', nargs='+', metavar='NAME=VERSION.glb')
    a = ap.parse_args(argv)
    pairs = [s.split('=', 1) for s in a.shapes]
    if not all(len(p) == 2 and all(p) for p in pairs):
        ap.error('each shape is NAME=VERSION.glb')
    doc, binary = read_glb(a.base)
    try:
        got = add_shapes(doc, binary, [(name, *read_glb(path)) for name, path in pairs])
    except ValueError as e:
        print(f'glb_shapes: {e}', file=sys.stderr)
        return 1
    write_glb(a.dst, doc, binary)
    print(f'{a.dst}: ' + '; '.join(f"{part}: {', '.join(names)}" for part, names in got.items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
