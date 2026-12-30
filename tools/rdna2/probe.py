"""Check the modules inside bob.exe, then run known intersections on gfx1030."""
import sys, os, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from comgr import compile_device

SOURCE = b'''#define GPU __attribute__((device)) inline __attribute__((always_inline))
using U = unsigned;
using U64 = unsigned long long;
using V = U __attribute__((ext_vector_type(4)));
GPU V test(U64 ptr,float x,float y,float maxT) {
  auto v = __builtin_amdgcn_image_bvh_intersect_ray_l(ptr, maxT,
    {x,y,1.f,0.f},{0.f,0.f,-1.f,0.f},{1.e30f,1.e30f,-1.f,0.f},
    {0u,0x83000000u,0xffffffffu,0x810003ffu});
  return __builtin_bit_cast(V,v);
}
extern "C" __attribute__((global)) void check(const U* nodes,V* out){
  U64 base = (U64)nodes>>3;
  unsigned i=__builtin_amdgcn_workitem_id_x();
  if(i==0) out[i]=test(base+5, .2f,.3f,10.f);
  if(i==1) out[i]=test(base+16,.2f,.3f,10.f);
  if(i==2) out[i]=test(base+16,.85f,.52f,10.f);
  if(i==3) out[i]=test(base+5, .2f,.3f,1.5f);
  if(i==4) out[i]=test(base+5, 2.f,.3f,10.f);
}
'''

import ctypes as c
import struct,math
def probe(obj):
    lib=c.WinDLL(str(Path(os.environ['SystemRoot'])/'System32/amdhip64_6.dll'))
    lib.hipGetErrorString.restype=c.c_char_p
    def call(f,*args):
        status=getattr(lib,'hip'+f)(*args)
        if status:raise RuntimeError(f,status,lib.hipGetErrorString(status))
    call("Init",0)
    count=c.c_int()
    call("GetDeviceCount",c.byref(count))
    for idx in range(count.value):
        props=(c.c_uint64*1024)()
        call("GetDevicePropertiesR0600",props,idx)
        if bytes(props)[1160:1416].split(b'\0')[0].split(b':')[0]==b'gfx1030':
            print('device:',bytes(props)[:256].split(b'\0')[0].decode())
            call("SetDevice",idx)
            break
    else:
        raise RuntimeError('No gfx1030 device')
    module,func,src,dst=[c.c_void_p() for _ in range(4)]
    call("ModuleLoadData",c.byref(module),obj)
    try:
        call("ModuleGetFunction",c.byref(func),module,b'check')
        call("Malloc",c.byref(src),256)
        call("Malloc",c.byref(dst),80)
        assert src.value%128==0
        miss=0xffffffff
        data=bytearray(256)
        struct.pack_into('4I',data,0,24,16,miss,miss)
        for i,z in enumerate([-1.,0.]):
            struct.pack_into('6f',data,16+24*i,0,0,z-.001,1,1,z+.001)
            struct.pack_into('12f4I',data,128+64*i,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,9)
        call("Memcpy",src,bytes(data),len(data),1)
        args=(c.c_void_p*2)(c.addressof(src),c.addressof(dst))
        call("ModuleLaunchKernel",func,1,1,1,8,1,1,0,None,args,None)
        call("DeviceSynchronize")
        out=(c.c_ubyte*80)()
        call("Memcpy",out,dst,80,2)
        hits=list(struct.iter_unpack('<4I',bytes(out)))
        values=list(struct.iter_unpack('<4f',bytes(out)))
        print('node order, distance limit and miss:',hits[0],hits[3],hits[4])
        print('triangle hit and miss:',values[1],values[2])
        assert hits[0]==(16,24,miss,miss) and hits[3]==(16,miss,miss,miss) and hits[4]==(miss,)*4
        t,w,u,v=values[1]
        assert abs(t/w-1)<1e-5 and abs(u/w-.2)<1e-5 and abs(v/w-.3)<1e-5
        assert values[2][1]==0 or not (0<values[2][0]/values[2][1]<10)
    finally:
        for ptr in (src,dst):
            if ptr:call("Free",ptr)
        call("ModuleUnload",module)


def inspect_exe(exe):
    payload = exe.read_bytes()
    print('bob.exe sha256',hashlib.sha256(payload).hexdigest())
    start = 0
    counts = []
    while (start := payload.find(b'\x7fELF\x02\x01\x01',start)) >= 0:
        offset, = struct.unpack_from('<Q', payload, start+40)
        size,num = struct.unpack_from('<HH', payload, start+58)
        end = start+offset+size*num
        elf = payload[start:end]
        start += 7
        if size!=64 or end>len(payload) or b'gfx1030' not in elf:
            continue
        asm = compile_device(elf,disassemble=True)
        rays = [line.strip().decode('ascii') for line in asm.splitlines() if b'image_bvh64_intersect_ray' in line]
        print('ELF gfx1030 sha256',hashlib.sha256(elf).hexdigest(), 'RT instructions', len(rays))
        counts.append(len(rays))
        for line in rays:print(line)
    assert len(counts)==6 and counts.count(0)==3 and sorted(counts)[3]>=4,counts


if __name__=='__main__':
    inspect_exe(Path(sys.argv[1]) if len(sys.argv)>1 else Path(os.environ['LOCALAPPDATA'])/'Programs/RattleBlender/bob.exe')
    probe(compile_device(SOURCE))
    print('PASS gfx1030 machine code and hardware intersection checks')
