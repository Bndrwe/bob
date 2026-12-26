"""Exercise both sampling paths, including fallback, non-multiple counts and HDRI."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from verify import pixels


def test(exe, folder):
    tile=bytearray(b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 8 +X 8\n')
    for y in range(8):
        tile.extend([2,2,0,8])
        for channel in zip(*[(30+25*x,100+8*y,110,128) for x in range(8)]):
            tile.extend([8,*channel])
    (folder/'stripes.hdr').write_bytes(tile)
    scene=folder/'test.pipe'
    out=folder/'light.png'
    body='''obj = sphere(1) | mat(color=(0.6,0.48,0.33),roughness=0.27)
wall = box(0.17,3,1,at=(1.2,0,0)) | mat(color=(0.17,0.27,0.91))
tab = box(1,0.1,0.3,at=(0,1,1)) | mat(emissive=(0.27,0.8,0.64),emission=2)
camera((1.8,-3,2.2),(0,0,0),fov=49)
render(size=(113,71),bounces=5,spp=37,seed=71,ground=false,denoise=false,clamp=0,bloom=0)
'''
    def write(n,cap=0):
        lights=[f'light("area",at=({i-4},-3,{i%4+1}),look=(0,0,0),size=(1.5,0.7),power={18+i*2})'
                for i in range(n)]
        scene.write_text(body.replace('clamp=0',f'clamp={cap}')+'\n'.join(lights)+'\nworld(hdri="stripes.hdr",rotation=4)\n',encoding='utf8')
    def render(backend,mode,active):
        options=['--light-mode',mode] if mode else []
        p=subprocess.run([exe,'render','--full','--strict','--scene',backend,*options,'--out',out,scene],
                         cwd=folder,capture_output=True,timeout=60)
        if active is None:
            assert p.returncode!=0 and b'--light-mode' in p.stderr
            return
        assert not p.returncode,p.stderr
        j=json.loads(p.stdout)
        assert not j['warnings'] and 'light_mode='+active in j['render'].split(),j
        assert 'spp=37' in j['render'].split()
        return pixels(out)
    write(2)
    render('--cpu','balanced',None)
    render('--gpu','typo',None)
    for backend in ['--gpu','--rt']:
        write(3)
        orig=render(backend,None,'full')
        assert all(render(backend,m,'full')==orig for m in ['balanced','preview'])
        for count,cap in [(4,0),(9,0),(9,0.25)]:
            write(count,cap)
            full=render(backend,'full','full')
            mean=sum(full)/len(full)
            assert 5<mean<245
            for mode in ['balanced','preview']:
                a=render(backend,mode,mode)
                assert a==render(backend,mode,mode) and a!=full
                assert len(a)==len(full) and abs(sum(a)/len(a)-mean)<4.0
        print('PASS',backend,'HDR, emissive, single group, tail, fallback and deterministic repeats')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    args=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='bob-many-') as td:
        test(args.exe.resolve(),Path(td))
