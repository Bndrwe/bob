"""Pinned Windows additions from olekspa/rattle-blender-win64, Apache 2.0."""
import hashlib
from pathlib import Path
import subprocess
import tempfile
import zipfile

# Codeload tag archives used by this build. Verify before loading any upstream helper.
sources = {
    'port': ('olekspa/rattle-blender-win64', 'v1.0.0', '48a46c23fa2f3de7e77ea8179b4dfcea69833914',
             'e56a66281cfe199c675a6f6d44c99f6a02d4be037aa83047afdb8130942582e4'),
}


def source_files(folder, key):
    repo, tag, revision, digest = sources[key]
    path = folder / (key+'.zip')
    if not path.is_file():
        url = f'https://codeload.github.com/{repo}/zip/refs/tags/{tag}'
        subprocess.run(['curl.exe','-fsSL','--max-time','120',url,'-o',path],check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f'Archive checksum mismatch for {key}')
    with zipfile.ZipFile(path) as z:
        if z.comment.decode()!=revision:
            raise ValueError(f'Unexpected commit for {key}')
        return {file.split('/',1)[1]:z.read(file).decode('utf8') for file in z.namelist()
                if file.endswith(('.rt','/compat.py','/lanes.rs','/LICENSE'))}


def once(s, needle, text):
    if s.count(needle)!=1:
        raise ValueError('Unexpected source layout: '+needle)
    return s.replace(needle,text)


def carry_windows_extensions(src, port):
    """Keep olekspa's Apache-2.0 additions, including the existing Mount.pipe workflow."""
    for path,start,after in [
        ('src/cli.rt','            "--bundle" => {','            "--preview" =>'),
        ('src/lang.rt','        "washer" => {','        "pipe" | "tube_cyl" => {'),
    ]:
        old = port[path]
        block = old[old.index(start):old.index(after,old.index(start))]
        src[path] = '// Local Windows build based on Bob 1.0.1. Windows extensions copyright 2026 olekspa (Apache-2.0).\n' + once(src[path],after,block+after)
    src['src/cli.rt'] = once(src['src/cli.rt'],'bob: 3D modeling',
        'bob: Windows extensions: eval --bundle STEM writes GLB, STL and OBJ. 3D modeling')
    # Linux CLI splits only on '/'. Accept a Windows path when naming batch exports.
    src['src/cli.rt'] = once(src['src/cli.rt'], "b'/' => (lo, hi)", r"b'/' | b'\\' => (lo, hi)")
    src['src/cli.rt'] = once(src['src/cli.rt'], "path.len()).contains('/')",
        r"path.len()).contains(['/', '\\'])")
    src['src/lang.rt'] = once(src['src/lang.rt'],' box(sx,sy=sx,sz=sy) cyl(r,h,axis=z)',
        ' slot(length,width,h,segs=24) washer(od,id,h,segs=64,axis=z)\n box(sx,sy=sx,sz=sy) cyl(r,h,axis=z)')
