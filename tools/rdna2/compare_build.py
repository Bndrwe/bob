"""Report differences in host code and require matching gfx1030 machine code."""
from pathlib import Path
import hashlib
import json
import struct
import sys


def sections(exe):
    pe=Path(exe).read_bytes()
    def digest(data):
        return hashlib.sha256(data).hexdigest()
    def u16(data,offset):
        return struct.unpack_from('<H',data,offset)[0]
    base=struct.unpack_from('<I',pe,60)[0]
    assert pe[base:base+4]==b'PE\0\0'
    result={}
    lengths=[]
    for i in range(u16(pe,base+6)):
        at=base+24+u16(pe,base+20)+i*40
        name=pe[at:at+8].rstrip(b'\0')
        if name==b'.text':
            length,off=struct.unpack_from('<II',pe,at+16)
            result['win64']=digest(pe[off:off+length])
    start=0
    while (start:=pe.find(b'\x7fELF\x02\x01\x01',start))>=0:
        base=struct.unpack_from('<Q',pe,start+40)[0]
        size,count,strings=struct.unpack_from('<HHH',pe,start+58)
        begin=start
        start+=7
        if size!=64 or begin+base+size*count>len(pe):continue
        lengths.append(base+size*count)
        def section(index):
            pos=begin+base+index*size
            offset,length=struct.unpack_from('<QQ',pe,pos+24)
            return struct.unpack_from('<I',pe,pos)[0],pe[begin+offset:begin+offset+length]
        _,names=section(strings)
        for i in range(count):
            k,blob=section(i)
            if names[k:].split(b'\0',1)[0]==b'.text':
                result['gfx1030-'+str(len(result))]=digest(blob)
    assert len(result)==3 and 'win64' in result
    return {'sha256':digest(pe),'elf_bytes':lengths,'text':result}


if __name__=='__main__':
    a,b=map(sections,sys.argv[1:3])
    matches={k:v==b['text'][k] for k,v in a['text'].items()}
    print(json.dumps(dict(installed=a,rebuilt=b,matching_text=matches),indent=2))
    assert all(v for k,v in matches.items() if k.startswith('gfx1030-')), 'GPU code differs'
