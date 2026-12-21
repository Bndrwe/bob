"""Compile a freestanding HIP translation unit with the Windows driver's COMGR 2.x."""
from contextlib import ExitStack
import ctypes as c
import os
from pathlib import Path
import sys

# ROCm 6.4 amd_comgr.h. COMGR 3.x uses a different enum layout.
HIP, SOURCE, LOG, EXECUTABLE = 3, 1, 5, 8
COMPILE_OBJECT, LINK_EXECUTABLE = 13, 7
Handle = c.c_uint64


def compile_device(source: bytes, *, disassemble=False) -> bytes:
    lib = c.WinDLL(str(Path(os.environ['SystemRoot']) / 'System32/amd_comgr_2.dll'))
    major,minor = c.c_size_t(),c.c_size_t()
    lib.amd_comgr_get_version(c.byref(major),c.byref(minor))
    print(f'AMD COMGR {major.value}.{minor.value} / gfx1030',flush=True)
    if major.value != 2 or minor.value < 9:
        raise RuntimeError('This build uses the COMGR 2.9 interface')

    def call(function,*args):
        result = getattr(lib,'amd_comgr_'+function)(*args)
        if result:
            raise RuntimeError(f'COMGR {function}: error {result}')

    def create(name, release, *args):
        h = Handle()
        call('create_'+name,*args,c.byref(h))
        stack.callback(call,release+'_'+name,h)
        return h

    def read(data,kind):
        h = Handle()
        call('action_data_get_data',data,kind,c.c_size_t(0),c.byref(h))
        stack.callback(call,'release_data',h)
        size = c.c_size_t()
        call('get_data',h,c.byref(size),None)
        buf = c.create_string_buffer(size.value)
        call('get_data',h,c.byref(size),buf)
        return buf.raw

    with ExitStack() as stack:
        info = create('action_info','destroy')
        call('action_info_set_language',info,HIP)
        call('action_info_set_isa_name',info,b'amdgcn-amd-amdhsa--gfx1030')
        call('action_info_set_logging',info,c.c_bool(True))
        src = create('data','release',EXECUTABLE if disassemble else SOURCE)
        call('set_data',src,c.c_size_t(len(source)),source)
        call('set_data_name',src,b'bob.co' if disassemble else b'bob.hip')
        data = create('data_set','destroy')
        call('data_set_add',data,src)
        flags = ['-O3','-std=c++17','-nogpuinc','-D__HIPCC_RTC__','--offload-arch=gfx1030',
                 '-Xclang','-aux-triple','-Xclang','x86_64-pc-windows-msvc',
                 '-mllvm','-amdgpu-internalize-symbols']
        actions = [(0xA,[])] if disassemble else [(COMPILE_OBJECT,flags),(LINK_EXECUTABLE,[])]
        for action,options in actions:
            out = create('data_set','destroy')
            opts = (c.c_char_p*len(options))(*(s.encode() for s in options))
            call('action_info_set_option_list',info,opts,c.c_size_t(len(options)))
            status = lib.amd_comgr_do_action(action,info,data,out)
            if status:
                count = c.c_size_t()
                call('action_data_count',out,LOG,c.byref(count))
                if count.value:
                    print(read(out,LOG).rstrip(b'\0').decode(errors='replace'),file=sys.stderr)
                raise RuntimeError(f'COMGR action {action}: error {status}')
            data = out
        if disassemble:
            return read(data,SOURCE)
        code = read(data,EXECUTABLE)
        if not code.startswith(b'\x7fELF') or b'gfx1030' not in code:
            raise RuntimeError('Invalid AMDGPU code object')
        return code


if __name__ == '__main__':
    Path(sys.argv[2]).write_bytes(compile_device(Path(sys.argv[1]).read_bytes()))
