"""Render regression tests on the installed card. Run with Python 3.12+ and FFmpeg."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile
import zipfile
import hashlib
import os

HERE = Path(__file__).resolve().parent
APP = Path(os.environ['LOCALAPPDATA'])/'Programs/RattleBlender'
CASES = {
    # Single-interface and ripple regressions adapted from YichengQiao/bob fe5dda87.
    'inside': (48,32,4,'''glass = box(6,6,2) | mat(color=(1,1,1), transmission=1, roughness=0, ior=1.5)
panel = box(5,5,0.1) | mat(emissive=(1,1,1), emission=0.5)
world(color=(0,0,0))
camera((0,0,4),(0,0,0),fov=12)
render(ground=false,denoise=false,bounces=1,bloom=0,seed=41)'''),
    'ripple': (48,32,16,'''glass = box(6,6,2) | mat(color=(1,1,1), transmission=1, roughness=0, ior=1.5, shader="ripple", bump=8, scale=3, color2=(1,1,1))
strip = box(0.6,4,0.1,at=(0,0,-2)) | mat(emissive=(1,1,1), emission=0.5)
world(color=(0,0,0))
camera((0,0,4),(0,0,0),fov=22)
render(ground=false,denoise=false,bounces=2,bloom=0,seed=41)'''),
    'alpha': (301,207,21,'''shape = sphere(1) | mat(color=(1,0,0))
camera((2,-3,4),(0,0,0),fov=41)
render(transparent=true,ground=false,seed=41)'''),
    'panel': (133,79,32,'''shape = sphere(1) | mat(color=(0.7,0.3,0.4),roughness=0.12,metallic=0.8)
light("area", at=(-2,-3,4), look=(0,0,0), size=(1.8,0.2), power=110)
camera((2,-3,4),(0,0,0),fov=41)
render(ground=false,bloom=0.3,seed=2)'''),
    'empty': (93,55,257,'''world(color=(0.2,0.3,0.6))
render(ground=false)'''),
    'texture': (151,117,16,'''s = sphere(1) | mat(texture="stripes.hdr",roughness=0.5)
world(hdri="stripes.hdr",rotation=4)
render(ground=false,seed=31)'''),
    # 64 transparent crossings before the shadow caster (Bob PR #104).
    'layers': (64,64,4,'''base = box(10,10,0.1) | mat("plastic")
layers = [box(4,4,0.01,at=(0,0,2+i*0.03)) for i in range(32)] | mat(alpha=0)
roof = box(2,4,0.1,at=(1,0,5))
world(color=(0,0,0))
sun((0,0,-1), strength=3)
camera((0,-3,1), (0,0,0.05), fov=20)
render(ground=false, denoise=false, bounces=1, bloom=0)'''),
}


def pixels(path,alpha=False):
    return subprocess.check_output(['ffmpeg.exe','-nostdin','-v','error','-i',path,
             '-frames:v','1','-f','rawvideo','-pix_fmt','rgba' if alpha else 'rgb24','-'])


def metrics(a,b):
    if len(a)!=len(b) or not a:
        raise ValueError('Invalid pixel count')
    delta=[abs(x-y) for x,y in zip(a,b)]
    mae=sum(delta)/len(a)
    mse=sum(v*v for v in delta)/len(a)
    return mae,10*math.log10(255**2/mse) if mse else float('inf')


def run(exe,report,archive,rt=False):
    gpu_flag='--rt' if rt else '--gpu'
    device='hiprt' if rt else 'hip'
    with tempfile.TemporaryDirectory(prefix='bob-rdna2-verify-') as folder:
        td=Path(folder)
        def invoke(*argv,ok=True):
            p=subprocess.run([exe,*argv],capture_output=True,cwd=td,timeout=100)
            if not ok:
                assert p.returncode!=0 and p.stderr, (argv,p.stdout[:240])
                return p.stderr.decode(errors='replace')
            if p.returncode:
                raise RuntimeError((argv,p.stderr[:200],p.stdout[:200]))
            return p.stdout

        devices=invoke('devices').decode()
        print(devices,flush=True)
        assert 'gfx1030' in devices and 'hiprt' in devices
        tile=bytearray(b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 8 +X 8\n')
        for y in range(8):
            tile.extend([2,2,0,8])
            for channel in zip(*[(30+25*x,100+8*y,110,128) for x in range(8)]):
                tile.extend([8,*channel])
        (td/'stripes.hdr').write_bytes(tile)
        tasks=dict(CASES)
        if archive:
            if hashlib.sha256(archive.read_bytes()).hexdigest()!='1a66d3bb38d412a7e50c74f842f7ac1c8315cf85026169a21d342712ea8eb646':
                raise ValueError('Expected upstream Bob v1.0.1 codeload zip')
            with zipfile.ZipFile(archive) as z:
                for name in sorted(z.namelist()):
                    if name.startswith('bob-1.0.1/examples/') and name.endswith('.pipe'):
                        code=z.read(name).decode('utf8')
                        if '.hdr' in code:
                            print('SKIP external HDR:',name,flush=True)
                        else:
                            tasks['example/'+Path(name).stem]=(257,157,12,code)
                tasks['wide']=(4121,31,4,z.read('bob-1.0.1/examples/camera_lens.pipe').decode('utf8'))
        failures=[]
        report.parent.mkdir(parents=True,exist_ok=True)
        with report.open('x',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['scene','width','height','spp','MAE','PSNR_dB','ok'])
            for name,(w,h,spp,source) in tasks.items():
                try:
                    script=td/'input.pipe'
                    script.write_text(source+'\n',encoding='utf8')
                    def render(mode):
                        dest=td/(mode+'.png')
                        dest.unlink(missing_ok=True)
                        raw=invoke('render','--full',gpu_flag if mode=='gpu' else '--cpu','--frames','1','--size',f'{w}x{h}',
                                   '--spp',str(spp),'--out',dest,script)
                        j=json.loads(raw)
                        backend=device if mode=='gpu' else 'cpu'
                        assert j['ok'] and 'backend='+backend in j['render'].split() and f'spp={spp} ' in j['render']
                        data=pixels(dest,name=='alpha')
                        assert len(data)==w*h*(4 if name=='alpha' else 3)
                        return data
                    a,b=render('cpu'),render('gpu')
                    if name=='alpha':
                        assert len(set(b[3::4]))>4 and min(b[3::4])==0 and max(b[3::4])==255
                        assert metrics(a[3::4],b[3::4])[0]<0.1
                    if name=='layers':
                        row=b[32*w*3:33*w*3]
                        assert min(row[36:60])>120 and max(row[132:156])<10
                    if name in ('alpha','panel','example/material_spheres'):
                        assert b==render('gpu'),'GPU pixels changed between identical runs'
                    mae,psnr=metrics(a,b)
                    passed=mae<2 and psnr>33
                    writer.writerow([name,w,h,spp,mae,psnr,passed])
                    print(name,f'MAE={mae:.4f}, PSNR={psnr:.2f}',passed,flush=True)
                    if not passed:
                        failures.append(name)
                except Exception as e:
                    failures.append(name)
                    writer.writerow([name,w,h,spp,'','',False])
                    print('FAIL',name,repr(e),flush=True)
                f.flush()
        script=td/'frames.pipe'
        script.write_text('k = frame\nitem = box(0.7, at=(0.4*(k//2),0,0)) | mat(color=(0.2*k,0.4,0.7))\n'
                          'camera((0.1*k,-3,1),(0,0,0),fov=40)\nrender(size=(96,64),spp=4,frames=4,fps=12)\n')
        result=json.loads(invoke('eval','--full','--device',device,'--render',td/'sequence.png',script))
        files=[td/f'sequence_{i:04d}.png' for i in range(4)]
        assert result['written']==list(map(str,files)) and len({p.read_bytes() for p in files})==4
        original=script.read_text()
        for k,path in enumerate(files):
            script.write_text(original.replace('k = frame',f'k = {k}'))
            invoke('render',gpu_flag,'--frames','1','--out',td/'single.png',script)
            assert path.read_bytes()==(td/'single.png').read_bytes()
        for a,b,mode in [('--rt','--gpu','hip'),('--gpu','--rt','hiprt'),('--rt','--cpu','cpu')]:
            status = json.loads(invoke('render',a,b,'--full','--out',td/'device.png','--frames','1',script))
            assert 'backend='+mode in status['render'].split()
        assert 'backend=cpu' in json.loads(invoke('render','--full','--out',td/'default.png','--frames','1',script))['render']
        assert '--device' in invoke('render','--device','unexpected',script,ok=False)
        assert 'rendering only' in invoke('eval',gpu_flag,script,ok=False)
        script.write_text('render(bloom=1, size=(8,16385))\n')
        assert 'bloom' in invoke('render',gpu_flag,'--out',td/'bad.png',script,ok=False) and not (td/'bad.png').exists()
        print('PASS four animated frames vs independent renders, CPU default, invalid options, oversized bloom')
        if failures:
            raise RuntimeError(failures)
        print('PASS',len(tasks),'image pairs')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('--exe',type=Path,default=APP/'bob.exe')
    p.add_argument('--archive',type=Path)
    p.add_argument('--rt',action='store_true',help='Exercise RDNA2 hardware traversal')
    args=p.parse_args()
    run(args.exe.resolve(),args.report.resolve(),args.archive,args.rt)
