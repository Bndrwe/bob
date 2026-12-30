"""Regression tests for grouping non-touching through holes in convex plates."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def evaluate(exe, source, dest, serial):
    env=os.environ.copy()
    for name in ['BOB_SERIAL_CUTS','BOB_SERIAL_PLACEMENTS']:
        env.pop(name,None)
        if serial:
            env[name]='1'
    dest.unlink(missing_ok=True)
    proc=subprocess.run([exe,'eval','--scene','--full','--strict','--out',dest,'-'],
                        input=(source+'\n').encode(),env=env,capture_output=True,timeout=120)
    if proc.returncode:
        raise RuntimeError((proc.stderr[:160],proc.stdout[:180]))
    info=json.loads(proc.stdout)
    assert info['ok'] and not info['warnings'],info
    return info['parts']['part'],hashlib.sha256(dest.read_bytes()).hexdigest()


def compare(a,b,count):
    for p in [a,b]:
        assert p['watertight'] and p['boundary_edges']==p['non_manifold_edges']==0
        assert p['genus']==count and p['components']==1
    for field in ['bbox_min','bbox_max','volume','surface_area']:
        u,v=a[field],b[field]
        pairs=zip(u,v) if isinstance(u,list) else [(u,v)]
        assert all(math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-9) for x,y in pairs), (field,u,v)


def glb_triangles(path):
    blob=path.read_bytes()
    assert blob[:4]==b'glTF'
    n,=struct.unpack_from('<I',blob,12)
    doc=json.loads(blob[20:20+n])
    def access(which):
        a=doc['accessors'][which]
        view=doc['bufferViews'][a['bufferView']]
        start=28+n+view.get('byteOffset',0)+a.get('byteOffset',0)
        fmt={5123:'H',5125:'I',5126:'fff'}[a['componentType']]
        stride=view.get('byteStride',struct.calcsize('<'+fmt))
        return [struct.unpack_from('<'+fmt,blob,start+k*stride) for k in range(a['count'])]
    for mesh in doc['meshes']:
        for primitive in mesh['primitives']:
            points=[(x,-z,y) for x,y,z in access(primitive['attributes']['POSITION'])]
            idx=access(primitive['indices'])
            for i in range(0,len(idx),3):
                yield tuple(points[q] for q, in idx[i:i+3])


def assert_open(path,centers,scale=1.0):
    # A vertical ray through each bore should miss every surface. Check
    # neighboring solid material too, so a displaced or oversized hole fails.
    triangles=[tuple(tuple(x/scale for x in p) for p in tri) for tri in glb_triangles(path)]
    def blocked(x,y):
        for a,b,c in triangles:
            if not min(a[0],b[0],c[0])<=x<=max(a[0],b[0],c[0]):continue
            if not min(a[1],b[1],c[1])<=y<=max(a[1],b[1],c[1]):continue
            def cross(u,v):
                return (v[0]-u[0])*(y-u[1])-(v[1]-u[1])*(x-u[0])
            signs=cross(a,b),cross(b,c),cross(c,a)
            if min(signs)>=-1e-9 or max(signs)<=1e-9:return True
        return False
    for x,y in centers:
        assert not blocked(x,y),(x,y)
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            assert not blocked(x+0.327*dx,y+0.327*dy),(x,y,dx,dy)
            assert blocked(x+0.333*dx,y+0.333*dy),(x,y,dx,dy)


def check(exe,wd):
    dest=wd/'shape.glb'
    positions=[(i-2.5,j-1.5) for i in range(6) for j in range(4)]
    grid='['+','.join(f'({x},{y},0)' for x,y in positions)+']'
    def source(plate,tool,points=grid):
        return f'part = {plate} | cut({tool},at={points})'
    rows=[]
    for plate in ['cyl(5,0.5,segs=48)','box(8,6,0.5)']:
        script=source(plate,'cyl(0.33,1,segs=12)')
        a,_=evaluate(exe,script,dest,True)
        b,_=evaluate(exe,script,dest,False)
        compare(a,b,len(positions))
        assert_open(dest,positions)
        rows.append((plate,a['tris'],b['tris']))
    assert any(new<old for _,old,new in rows),rows
    small='['+','.join(f'({x/1000},{y/1000},0)' for x,y in positions)+']'
    script=source('box(0.008,0.006,0.0005)','cyl(0.00033,0.001,segs=12)',small)
    p,_=evaluate(exe,script,dest,False)
    assert p['watertight'] and p['genus']==len(positions)
    assert_open(dest,positions,0.001)

    # The bounds of groups of staggered rows overlap. Individual tori do not.
    script=('part = torus(0.091,0.011,segs=12,rings=6,'
            'at=[(0.247*(i+0.5*(j%2)),0.214*j,0) for i in range(4) for j in range(5)])')
    a,_=evaluate(exe,script,dest,True)
    b,_=evaluate(exe,script,dest,False)
    for part in (a,b):
        assert part['watertight'] and part['components']==20 and part['genus']==20
    for field in ['volume','surface_area']:
        assert math.isclose(a[field],b[field],rel_tol=1e-9)
    assert a['bbox_max']==b['bbox_max'] and a['bbox_min']==b['bbox_min']
    # Require the original mesh and GLB bytes on unsupported paths.
    tests=[
        source('cyl(5,0.5)','cyl(0.33,1)','[(i-3,0,0) for i in range(7)]'),
        source('cyl(5,0.5)','cyl(0.33,0.4,at=(0,0,0.25))'),
        source('cyl(5,0.5)','cone(0.32,0.15,1)'),
        source('cyl(5,0.5)','cyl(0.32,1)','[(i*0.5-2,0,0) for i in range(9)]'),
        source('cyl(5,0.5)','cyl(0.3,1)','[(i-2,0,0) for i in range(8)]'),
        source('cyl(5,0.5)','cyl(0.33,1)','[(i-3,0,0) for i in range(8)]+[(0,0,0)]'),
        source('cyl(5,0.5)','cyl(0.3,1,rot=(7,0,0))'),
        f'part = box(1,1,1,at={grid})',
        f'part = box(1.1,1.1,1,at={grid})',
    ]
    for i,case in enumerate(tests):
        a=evaluate(exe,case,dest,True)
        b=evaluate(exe,case,dest,False)
        assert a==b,(i,case)
    print('PASS',rows,len(tests),'fallback comparisons')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    args=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='bob-bores-') as td:
        check(args.exe.resolve(),Path(td))
