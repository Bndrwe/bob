#!/usr/bin/env python3
"""Pack the messages in the sources (`m!("...")`), src/spec.txt and src/files.txt into
src/packed.rt, which Bob unpacks when it needs them. The pieces (`t!`, `p!` and `w!`) go there too, as they are,
since each on its own would take 16 bytes or more.

Run it after each change to a text or a message. Zopfli makes the data about 450 bytes shorter: with its program on
the PATH it is used, else zlib. With --check it only says whether src/packed.rt has the present texts.
"""
import pathlib, re, shutil, subprocess, sys, tempfile, zlib

SRC = pathlib.Path(__file__).resolve().parents[2] / "src"


def written(macros):
    """The text of every `NAME!("...")` in the sources for these names, in their order, each once."""
    found = []
    for path in sorted(SRC.rglob("*.rt")):
        code = "\n".join(l for l in path.read_text().split("\n") if not l.lstrip().startswith("//"))
        for text in re.findall(r'\b[%s]!\("((?:[^"\\]|\\.)*)"\)' % macros, code):
            found.append(re.sub(r"\\(?:u\{(\w+)\}|(.))", lambda m: chr(int(m[1], 16)) if m[1] else {"n": "\n", "t": "\t"}.get(m[2], m[2]), text))
    return list(dict.fromkeys(found))


def outer(found):
    """Those that are in no other."""
    return [a for a in found if not any(a in b for b in found if b != a)]


def messages():
    return "".join(outer(written("m")))


def squeezed(text):
    """`text` as `text::squeeze` makes it, a character for each byte."""
    table = re.search(r'const PAIRS: &\[u8; 256\] = b"(.*)";', (SRC / "text.rt").read_text())[1]
    table = re.sub(r"\\x(..)", lambda m: chr(int(m[1], 16)), table)
    for k in range(128):
        text = text.replace(table[2 * k : 2 * k + 2], chr(128 + k))
    return text


def pool(found):
    """A text that holds all of `found`, with the end of one as the start of the next where that goes."""
    found = outer(found)
    while len(found) > 1:
        n, i, k = 0, 0, 1
        for a in range(len(found)):
            for b in range(len(found)):
                if a != b:
                    m = min(len(found[a]), len(found[b])) - 1
                    while m > n and not found[a].endswith(found[b][:m]):
                        m -= 1
                    if m > n:
                        n, i, k = m, a, b
        if n == 0:
            return "".join(found)
        both = found[i] + found[k][n:]
        found = [both if j == i else t for j, t in enumerate(found) if j != k]
    return "".join(found)


def literal(text):
    return "".join({"\\": "\\\\", '"': '\\"', "\n": "\\n"}.get(c, c if 32 <= ord(c) < 127 else "\\x%02x" % ord(c)) for c in text)


def texts():
    """The first pattern of files.txt, the messages, the language, then the other patterns, each as (name, text).
    A line of files.txt is `NAME: pattern`; Bob's sources know a text only by its name."""
    spec = (SRC / "spec.txt").read_text().removesuffix("\n")
    first, *files = (tuple(l.split(": ", 1)) for l in (SRC / "files.txt").read_text().removesuffix("\n").split("\n"))
    return [first, ("SAID", messages()), ("SPEC", spec), *files]


def used():
    """The names of texts that the sources take from this module; the others are reached from the one before."""
    code = "\n".join(p.read_text() for p in sorted(SRC.rglob("*.rt")) if p.name != "packed.rt")
    lists = re.findall(r"\bpacked::(?:\{([^}]*)\}|(\w+))", code)
    return set(re.findall(r"\w+", " ".join(a + " " + b for a, b in lists)))


def deflate(data):
    if shutil.which("zopfli"):
        with tempfile.NamedTemporaryFile() as f:
            f.write(data)
            f.flush()
            return subprocess.run(["zopfli", "--i200", "--deflate", "-c", f.name], stdout=subprocess.PIPE, check=True).stdout
    c = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
    return c.compress(data) + c.flush()


def module(named, data):
    names, all_texts = zip(*named)
    if len(set(names)) < len(names):
        sys.exit("pack.py: two texts have the same name")
    starts = [len("".join(all_texts[:i])) for i in range(len(all_texts) + 1)]
    # In 16 bits, for `text_start` in lang.rt: what comes after the language without the first 32768.
    starts = [n - 32768 * (i > names.index("SPEC")) for i, n in enumerate(starts)]
    if not all(0 <= n < 65536 for n in starts):
        sys.exit(f"pack.py: the texts are too long for STARTS, 16 bits for each: {starts}")
    if len(messages()) >= 65536:
        sys.exit("pack.py: the messages are too long for `place` in text.rt")
    taken = used()
    lit = "".join("\\x%02x" % b for b in data)
    return f'''// Made by tools/text/pack.py from spec.txt, files.txt and the messages. Change those, not this.

/// Where each text starts, the first file pattern, the messages, the language and the other patterns, and where the last one ends.
/// `text_start` in lang.rt reads it.
pub const STARTS: [u16; {len(starts)}] = {starts};

// The number of each text in STARTS, by the name in files.txt; SAID are the messages, SPEC is the language.
{"".join(f"pub const {name}: usize = {i};{chr(10)}" for i, name in enumerate(names) if name in taken)}
/// All, as deflate (RFC 1951) data after two bytes.
pub const DATA: &[u8] = b"\\0\\0{lit}";

/// The messages as they are, for `m!`, which looks up where each one is when Bob is built. This is not in the program.
pub const MESSAGES: &str = "{literal(messages())}";

/// The texts of `p!` and `w!`, which share what is the same at their ends.
pub const POOL: &str = "{literal(pool(written("pw")))}";

/// The texts of `t!`, with their pairs replaced.
pub const TIGHT: &[u8] = b"{literal(pool([squeezed(t) for t in written("t")]))}";
'''


def up_to_date(have, want):
    """Whether the module holds just these texts, however well they are packed."""
    try:
        data = bytes.fromhex(re.search(r'b"\\0\\0([^"]*)"', have)[1].replace("\\x", ""))
        d = zlib.decompressobj(-15)
        same = d.decompress(data) == "".join(t for _, t in want).encode() and d.eof and not d.unused_data
    except (TypeError, ValueError, zlib.error):
        return False
    return same and have == module(want, data)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        ok = up_to_date((SRC / "packed.rt").read_text(), texts())
        print("ok" if ok else "src/packed.rt is out of date: run tools/text/pack.py")
        sys.exit(not ok)
    (SRC / "packed.rt").write_text(module(texts(), deflate("".join(t for _, t in texts()).encode())))
