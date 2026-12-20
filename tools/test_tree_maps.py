"""Run with python tools/test_tree_maps.py /path/to/bob."""
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib

EXPECTED = {
    "bark_basecolor.png": "b386019c2e57c49a4b817c9ac7be36fdd8aec550326944ce3016c1b6b5d3fd24",
    "bark_normal.png": "a7bc52f021847c8664c2279730097169579929c35c1aa72694119873ecaef758",
    "bark_roughness.png": "cdf436c13cbdf9632e8bd0158fa238817c200ccbdd2aedc6fbac1657b2958f93",
    "leaf_basecolor.png": "b2a65b0e295b8e7b6b6e6cda91e14f38643a087997bc6ed81215f8ac3d92f1ce",
    "leaf_normal.png": "11788da239556f00807c0be4abebbb27b2d00c945d6f9549f1240f8d04267dba",
    "leaf_roughness.png": "23302c7c89faf3cf590c4c62f725874557e0f4d4678659b2143c5b6d863ffa5b",
    "source_bark_basecolor.png": "0300583d889a1a60dc523623c16700eb7df287f7400bdcc7f1ecb59468ca7b5e",
    "source_bark_height.png": "908c97fc04c4d1d043674b2654a435b6097dc01a16d0dd2422198bc452f75004",
    "source_bark_normal.png": "a7bc52f021847c8664c2279730097169579929c35c1aa72694119873ecaef758",
    "source_bark_roughness.png": "3eb3281ea488b7d696c4332163d7353b7591650c7bb33cd3a1681940ba45d8b7",
    "source_leaf_basecolor.png": "07e34e31d3b9332f6d2be745371441b651aeb350a0f383dba8627c6dd0c6b9fe",
    "source_leaf_normal.png": "11788da239556f00807c0be4abebbb27b2d00c945d6f9549f1240f8d04267dba",
    "source_leaf_roughness.png": "3664dac76266dcf6512f7b7f9752eeaf3b4030a959126b2f29b39098a2559f1b"
}


def inspect(folder):
    for name,digest in EXPECTED.items():
        data=(folder/name).read_bytes()
        assert hashlib.sha256(data).hexdigest()==digest,name
        assert data[:8]==b"\x89PNG\r\n\x1a\n"
        width,height,depth,kind=struct.unpack_from(">IIBB",data,16)
        assert width==height==(4096 if "bark" in name else 2048)
        assert depth==(16 if "height" in name else 8)
        raw=zlib.decompress(data[41:-16])
        channels={0:1,2:3,6:4}[kind]
        assert len(raw)==(width*channels*(depth//8)+1)*height
    print(len(EXPECTED),"PNG files passed")

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.argv[1],"tree-maps",d],check=True)
        inspect(Path(d))
