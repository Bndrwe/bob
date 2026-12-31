"""What tools/strip leaves of the Linux program starts, and its headers describe the file.

Usage: BOB=path/to/bob [BOB_WITH_SYMBOLS=path] [STRIP=path] python3 tools/strip/test_strip.py -v
After `bazel build //:bob //:bob_with_symbols //tools/strip`.
"""
import bisect
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

BIN = Path(__file__).resolve().parents[2] / "bazel-bin"
BOB = Path(os.environ.get("BOB", BIN / "bob")).resolve()
WHOLE = Path(os.environ.get("BOB_WITH_SYMBOLS", BIN / "bob_with_symbols"))
TOOL = Path(os.environ.get("STRIP", BIN / "tools/strip/strip")).resolve()
LOAD, DYNAMIC, PAGE = 1, 2, 4096
RELA, RELASZ, RELAENT = 7, 8, 9


def segments(data, kind):
    """(flags, offset, address, bytes in the file, bytes in memory) of each segment of a kind."""
    start, = struct.unpack_from("<Q", data, 32)
    size, count = struct.unpack_from("<HH", data, 54)
    found = []
    for i in range(count):
        t, flags, offset, address, _, filesz, memsz, _ = struct.unpack_from("<IIQQQQQQ", data, start + i * size)
        if t == kind:
            found.append((flags, offset, address, filesz, memsz))
    return found


def memory(data):
    """What the loader reads from the file, by address."""
    return {address: data[offset:offset + filesz] for _, offset, address, filesz, _ in segments(data, LOAD)}


def relocations(data):
    """The table of relocations, as the dynamic segment names it."""
    (_, offset, _, size, _), = segments(data, DYNAMIC)
    named = dict(struct.iter_unpack("<QQ", data[offset:offset + size]))
    for start, part in memory(data).items():
        if start <= named[RELA] < start + len(part):
            at = named[RELA] - start
            return part[at:at + named[RELASZ]], named
    raise AssertionError("no segment holds the table of relocations")


def code(data):
    """The address and the bytes of the code, which may be some segments."""
    parts = [(a, data[o:o + n]) for f, o, a, n, _ in segments(data, LOAD) if f & 1]
    out = bytearray()
    for address, part in parts:
        out += b"\xcc" * (address - parts[0][0] - len(out)) + part
    return parts[0][0], bytes(out)


def packed(data, whole):
    """Whether tools/strip moved functions."""
    size = lambda data: sum(n for f, _, a, n, _ in segments(data, LOAD) if f & 1 and a)
    return size(data) + PAGE <= size(whole)


def functions(data):
    """The bytes of each function in the program's table of symbols, by address."""
    start, = struct.unpack_from("<Q", data, 40)
    count, = struct.unpack_from("<H", data, 60)
    found = {}
    for i in range(count):
        _, kind, _, _, offset, size = struct.unpack_from("<IIQQQQ", data, start + 64 * i)
        if kind == 2:
            for _, info, _, _, value, n in struct.iter_unpack("<IBBHQQ", data[offset:offset + size]):
                if info & 15 == 2:
                    found[value] = max(n, found.get(value, 0))
    return found


def listing(path):
    """The instructions of a program as objdump reads them: by address, the length and the text."""
    found = {}
    for line in subprocess.run(["objdump", "-d", "-z", "-w", path], capture_output=True, text=True, check=True).stdout.split("\n"):
        got = re.match(r"\s*([0-9a-f]+):\t([0-9a-f ]+?)\s*(?:\t(.*))?$", line)
        if got:
            found[int(got[1], 16)] = len(got[2].split()), re.sub(r"\s*<[^>]*>$", "", (got[3] or "").strip())
    return found


def listing_at(part, address, places):
    """The instructions in `part`, which is at this address, as `listing` gives them, with functions at some places."""
    with tempfile.TemporaryDirectory() as folder:
        raw, whole, names = Path(folder, "raw"), Path(folder, "whole"), Path(folder, "names")
        raw.write_bytes(part)
        names.write_text("".join("--add-symbol f%x=.text:%#x,function,global\n" % (x, x - address) for x in sorted(places)))
        subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "--rename-section", ".data=.text,code,alloc,load,contents",
                        "@%s" % names, raw, whole], check=True)
        out = subprocess.run(["objcopy", "--change-section-address", ".text=%#x" % address, whole], capture_output=True, text=True)
        assert not out.returncode, out.stderr
        return listing(whole)


NUMBER = {}
for number, x in enumerate("ax cx dx bx sp bp si di".split()):
    NUMBER.update({"r" + x: number, "e" + x: number, x: number, x[0] + "l" if x[1] == "x" else x + "l": number})
    if x[1] == "x":
        NUMBER[x[0] + "h"] = number
for number in range(8, 16):
    NUMBER.update({"r%d%s" % (number, x): number for x in ("", "d", "w", "b")})
ANY = 0xffff
BASED = re.compile(r"(-?0x[0-9a-f]+)?\((%r[a-z0-9]+)([,)])")


def named(text):
    """A bit for each ordinary register in it."""
    out = 0
    for x in re.findall(r"%([a-z0-9]+)", text):
        if x in NUMBER:
            out |= 1 << NUMBER[x]
    return out


# The instructions of which it is known here what they do with the ordinary registers, by how that is: from what
# processor makers say of them, not from src/near.rt.
KINDS = [(kind, re.compile(names)) for kind, names in (
    ("none", r"ret|ud2|int3|vzeroupper|nop[wl]?|pause"),
    ("push", r"push"),
    ("pop", r"pop"),
    # They read all but the last operand and write that one.
    ("fill", r"mov(abs|z[bw][lq]|s[bw][lq]|slq|[bwlq])?|lea|rorx|andn|shlx|shrx|sarx|vmov[qd]|vcvttsd2si|vmovmskp[sd]|vpmovmskb|bls[ri]"),
    # They write none.
    ("read", r"(cmp|test|bt)[bwlq]?|vucomis[sd]"),
    # They read all and write the last one.
    ("change", r"(add|or|adc|sbb|and|sub|xor|not|neg|inc|dec|shl|shr|sar|rol|ror|rcl|rcr|bts)[bwlq]?|cmov\w+|popcnt|tzcnt|lzcnt|bswap|set\w+|cltq"),
    ("both", r"xchg|xadd"),
    ("exchange", r"cmpxchg"),
    ("times", r"imul[bwlq]?"),
    ("divide", r"(mul|div|idiv)[bwlq]?"),
    ("half", r"cltd|cqto"),
    ("mulx", r"mulx"),
    # They name only vector registers, but for the address.
    ("vector", r"vmov(up|ap|s)[sd]|vcvt(tsd2si|si2sd[lq]?|ss2sd|sd2ss)|v(sqrt|add|sub|mul|div|min|max)[sp][sd]|v(and|andn|or|xor)ps|vfmadd231sd|vround[sp]d"
               r"|vp(unpck[lh]q?dq|unpckldq|unpckhdq|shufd|shufb|srlw|srld|slld|srlq|sllq|cmpeq[bdq]|cmpgt[dq]|add[bdq]|sadbw|maxud|mulld|broadcast[bdq]|ermq|alignr|blendvb)"
               r"|vcmp\w+p[sd]|vinserti128|vextracti128"),
)]


def registers(text):
    """Which registers an instruction may read, may write and always writes in full, but for where it leads.
    None if it is not known."""
    words = [x for x in text.split("#")[0].split() if x not in ("bnd", "notrack", "lock", "data16", "cs")]
    if not words or words[0] == "rex":
        words = words[1:]
    if not words:
        return None
    op, rest = words[0], "".join(words[1:])
    if op == "jmp" or op == "call" or op[0] == "j" and op not in ("jrcxz", "jecxz"):
        return (named(rest) if "*" in rest else 0), 0, 0
    kind = next((kind for kind, names in KINDS if names.fullmatch(op)), None)
    if kind in ("none", None):
        return None if kind is None else (0, 0, 0)
    if kind == "half":
        return 1, 4, 4
    if op == "cltq":
        return 1, 1, 0
    # An operand that is a register, and one that is in memory.
    parts = re.findall(r"(?:[^,(]|\([^)]*\))+", rest)
    last = parts[-1]
    all_read, target = named(rest), 0 if "(" in last else named(last)
    if kind == "push":
        return all_read | 16, 16, 0
    if kind == "pop":
        return all_read & ~target | 16, target | 16, target
    if kind == "read" or kind == "vector" and op != "vcvttsd2si":
        return all_read, 0, 0
    if kind == "exchange":
        return all_read | 1, target | 1, 0
    if kind == "both":
        return all_read, sum({named(x) for x in parts if "(" not in x}), 0
    if kind == "divide" or kind == "times" and len(parts) == 1:
        return all_read | 5, 5, 0
    if kind == "mulx":
        both = named(parts[1]) | named(parts[2])
        return named(parts[0]) | 4, both, both
    # A write of 8 or 16 bits leaves the rest as it was.
    whole = target if re.fullmatch(r"%(r[a-z][a-z]|e[a-z][a-z]|r\d+d?)", last) else 0
    others = named(",".join(parts[:-1])) | (named(last) if "(" in last else 0)
    if kind == "fill" or kind == "times" and len(parts) == 3:
        return others | target & ~whole, target, whole
    if op == "xor" and len(parts) == 2 and parts[0] == parts[1]:
        return 0, target, whole
    return all_read, target, 0


class Strip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = BOB.read_bytes()

    def test_headers_describe_the_file(self):
        self.assertEqual(self.data[:6], b"\x7fELF\x02\x01")
        self.assertEqual(struct.unpack_from("<Q", self.data, 40), (0,))
        self.assertEqual(struct.unpack_from("<HH", self.data, 60), (0, 0))
        loads = segments(self.data, LOAD)
        for flags, offset, address, filesz, memsz in loads:
            self.assertEqual(offset % PAGE, address % PAGE)
            self.assertLessEqual(filesz, memsz)
            self.assertNotEqual(flags & 3, 3, "writable and executable")
        for a, b in zip(loads, loads[1:]):
            self.assertLessEqual(a[2] + a[4], b[2], "in memory")
        for a, b in zip(sorted(x[1:4:2] for x in loads), sorted(x[1:4:2] for x in loads)[1:]):
            self.assertLessEqual(a[0] + a[1], b[0], "in the file")
        self.assertEqual(max(offset + filesz for _, offset, _, filesz, _ in loads), len(self.data))
        entry, = struct.unpack_from("<Q", self.data, 24)
        self.assertTrue(any(flags & 1 and a <= entry < a + n for flags, _, a, n, _ in loads))

    def test_table_of_relocations_is_whole(self):
        table, named = relocations(self.data)
        self.assertEqual(len(table), named[RELASZ])
        self.assertEqual(named[RELAENT], 24)
        for _, info, _ in struct.iter_unpack("<QQQ", table):
            self.assertEqual(info, 8, "R_X86_64_RELATIVE")

    def test_nothing_that_the_program_reads_is_lost(self):
        if not WHOLE.is_file():
            self.skipTest("needs bob_with_symbols")
        whole = WHOLE.read_bytes()
        moved, start = packed(self.data, whole), code(whole)[0]
        # Where functions moved, `test_the_code_does_the_same` follows what leads to them.
        table = lambda data: [(a, b, None if moved and to >= start or to < PAGE and moved else to) for a, b, to in struct.iter_unpack("<QQQ", relocations(data)[0])]
        self.assertEqual([x[:2] for x in table(self.data)], [x[:2] for x in table(whole)])
        for (_, _, new), (_, _, old) in zip(table(self.data), table(whole)):
            self.assertEqual(new, old)
        before = memory(whole)
        for flags, offset, address, filesz, _ in segments(self.data, LOAD):
            if address == 0:
                continue
            start = max(a for a in before if a <= address)
            old = before[start][address - start:]
            new = self.data[offset:offset + filesz]
            if flags & 1 and moved:
                continue
            changed = sum(x != y for x, y in zip(old, new))
            # The two instructions that name the table have four bytes each for its address.
            self.assertLessEqual(changed, 8 if flags & 1 else 0, hex(address))

    def test_the_code_does_the_same(self):
        """From every place where the program is entered, the code and what it reads in it are those
        of the whole one, but for where things are, the fragments that both lead to, and the shorter
        instructions of `same`."""
        if not WHOLE.is_file() or not shutil.which("objdump") or not shutil.which("objcopy"):
            self.skipTest("needs bob_with_symbols, objdump and objcopy")
        whole = WHOLE.read_bytes()
        if not packed(self.data, whole):
            self.skipTest("nothing moved")
        start, old = code(whole)
        there, new = code(self.data)
        steps, sizes = listing(WHOLE), functions(whole)
        self.targets = {int(x[1].split()[1], 16) for x in steps.values() if re.match(r"j\w+ +[0-9a-f]+$", x[1])}
        limits = sorted(sizes)
        i32 = lambda part, at: struct.unpack_from("<i", part, at)[0]
        # What the data lead to, there and here.
        roots = [tuple(struct.unpack_from("<Q", x, 24)[0] for x in (whole, self.data))]
        for (place, _, target), (place_here, _, goes) in zip(*(struct.iter_unpack("<QQQ", relocations(x)[0]) for x in (whole, self.data))):
            self.assertEqual(place, place_here)
            if start <= target < start + len(old):
                roots.append((target, goes))
            else:
                self.assertEqual(target, goes)
        # Functions with something behind them did not move, nor did that.
        for at, after in zip(limits, limits[1:] + [start + len(old)]):
            behind = old[at + sizes[at] - start + 15 & ~15:after - start].rstrip(b"\xcc") if sizes[at] else b""
            if behind:
                here = (at + sizes[at] + 15 & ~15) - there
                self.assertEqual(behind, new[here:here + len(behind)], hex(at))
                roots.append((at, at))
        # Any word there that may be a distance to a function finds it where it was.
        for at, after in zip(limits, limits[1:] + [start + len(old)]):
            low, high = at + sizes[at] - start, after - start
            if old[low:high].strip(b"\xcc"):
                for i in range(low, high - 7):
                    to = start + i + struct.unpack_from("<q", old, i)[0]
                    if to in sizes:
                        roots.append((to, to))
        table, named = relocations(whole)
        self.tables = named[RELA], named[RELA] + len(table)
        self.start, self.old, self.there, self.new = start, old, there, new
        self.steps, self.sizes, self.limits = steps, sizes, limits
        # The packed code has no names: what the walk comes to and objdump did not read tells it where
        # to start.
        self.here, self.found, known = {}, {}, {b for _, b in roots}
        for _ in range(60):
            self.here = {**self.here, **listing_at(new, there, known)}
            missing = self.walk(roots)
            if not missing:
                break
            known = missing
        self.assertFalse(missing)
        self.assertGreater(self.count, 100000)
        self.borrowed()
        self.ways()
        print("halves: %d vzeroupper less, %d steps" % (len(self.gone), self.halves()), file=sys.stderr)
        self.assertTrue(TOOL.is_file(), "needs the tool too: bazel build //tools/strip")
        self.known(self.extra)
        named = relocations(self.data)[1]
        self.assertEqual(sorted(self.named), [named[RELA], named[RELA] + named[RELASZ]])

    def borrowed(self):
        """Along every way through the whole program: no register is read that has another value here,
        because an instruction more took an address into it, before it is written again. And where an address
        counts from such a register, it points there on each way."""
        first, steps, sizes = self.first, self.steps, self.sizes
        todo, other, known, fills = [], {}, {}, {}
        # A bit for each register that had another value when the function was called, and 16 bits further
        # one for each that has since then.
        own, both = 16, lambda x: x | x << 16
        # Of functions: what has another value of theirs where they return, what they always write, who waits
        # for that.
        back, full, waits = {}, {}, {}
        def go(a, d, k, f):
            if a not in other:
                other[a], known[a], fills[a] = d, k, f
                todo.append(a)
                return
            now = other[a] | d, {x: y for x, y in known[a].items() if k.get(x) == y}, fills[a] & f
            if now != (other[a], known[a], fills[a]):
                other[a], known[a], fills[a] = now
                todo.append(a)
        def returns(at, d, f):
            now = back.get(at, 0) | d >> own, full.get(at, ANY) & f
            if at not in back or now != (back[at], full[at]):
                back[at], full[at] = now
                todo.extend(waits.get(at, ()))
        for a in self.taken:
            go(a, 0, {}, 0)
        wrong = set()
        while todo:
            a = todo.pop()
            d, k, f = other[a], known[a], fills[a]
            if a in self.stops:
                continue
            n, text = steps[a]
            for x, base, by in self.extra.get(a, ()):
                if (d | d >> own) >> NUMBER[base[1:]] & 1:
                    wrong.add((hex(a), text, "counts from what was written over"))
                d |= 1 << NUMBER[x[1:]] + own
                k = {**self.forget(k, 1 << NUMBER[x[1:]]), x: (base, by)}
            reads, writes, whole = registers(text) or (ANY, ANY, 0)
            if both(reads) & d:
                wrong.add((hex(a), text, hex(both(reads) & d)))
            d, f, k = d & ~both(whole), f | whole, self.forget(k, writes)
            took, op, me = self.takes(text), text.split()[0], first(a)
            op = text.split()[1] if op in ("bnd", "notrack") else op
            if took and took[0] != took[1]:
                k[took[0]] = took[1:]
            direct = "*" not in text
            if op in ("ud2", "int3"):
                continue
            if op == "ret":
                returns(me, d, f)
                continue
            if a in self.over:
                go(a + n, d, k, f)
                continue
            if (op[0] == "j" or op == "call") and not direct:
                if op == "jmp" and me in self.rows:
                    for x in self.rows[me]:
                        go(x, d, k, f)
                else:
                    # Anything may be read there.
                    if d:
                        wrong.add((hex(a), text, hex(d)))
                    if op == "call":
                        go(a + n, d, {}, f)
                    else:
                        returns(me, 0, 0)
                continue
            if op[0] == "j" or op == "call":
                target = int(text.split()[1], 16)
                inside = me <= target < me + sizes[me] and op != "call"
                if inside:
                    go(target, d, k, f)
                elif target in sizes:
                    go(target, (d | d >> own) & ANY, {}, 0)
                    waits.setdefault(target, set()).add(a)
                    if target in back:
                        now = d & ~both(full[target]) | back[target] << own
                        if op == "call":
                            go(a + n, now, {}, f | full[target])
                        else:
                            returns(me, now, f | full[target])
                if op in ("call", "jmp"):
                    continue
            if a + n < me + sizes[me]:
                go(a + n, d, k, f)
        for a in self.taken:
            if back.get(first(a)):
                wrong.add((hex(a), "returns", hex(back[first(a)])))
        # At the end what is known only gets less.
        for a, list in self.used.items():
            k = dict(known.get(a, {}))
            for x, base, by in self.extra.get(a, ()):
                k = {**self.forget(k, 1 << NUMBER[x[1:]]), x: (base, by)}
            for x, base, by in list:
                if a in known and k.get(x) != (base, by):
                    wrong.add((hex(a), steps[a][1], "%s is not %s and %d there" % (x, base, by)))
        self.assertFalse(sorted(wrong)[:20], len(wrong))
        self.assertGreater(len(known), 100000)
        # Each address that counts from another register was looked at.
        self.assertFalse([hex(a) for a in self.used if a not in known])
        print("borrowed: %d more, %d addresses, %d instructions" % (sum(map(len, self.extra.values())), len(self.used), len(known)), file=sys.stderr)

    def loads_back(self, a, b, back, seen):
        """Whether the instruction at `a` loads a register from where the one before it stored it, or takes it
        from the one that it was just copied to, nothing jumps there, and it is not here."""
        text = re.fullmatch(r"mov +(.+),(%r\w+)", self.steps[a][1])
        if not text or self.wide(text[2]) != text[2] or text[2][-1] in "wb" or a in self.targets:
            return False
        before = next((self.steps[x][1] for x in range(a - 1, a - 12, -1) if x in self.steps and x + self.steps[x][0] == a and x in seen), "")
        if re.sub(" +", " ", before) != "mov %s,%s" % (text[2], text[1]):
            return False
        return b in self.here and not self.same(a, b, 8 * len(back)) and self.here[b][1].split()[0] not in ("call", "jmp", "ret")

    def certain(self, a, depth=0):
        """How the code at `a` ends if it does nothing but trap, and look whether the stack has room for that."""
        for _ in range(8):
            n, text = self.steps[a]
            words = text.split()
            if words[0] in ("ud2", "int3"):
                return words[0]
            if words[0] == "call" and "*" not in text and depth < 4:
                return self.certain(int(words[1], 16), depth + 1)
            room = text in ("lea    -0x8(%rsp),%rsp", "sub    $0x8,%rsp", "cmp    %r15,%rsp")
            if not room and not (words[0] == "jl" and self.certain(int(words[1], 16), 4) == "int3"):
                return None
            a += n
        return None

    def hops(self, op, b):
        """If at `b` is the opposite of the jump `op`, over a trap: which one, and the bytes of both."""
        m, now = self.here[b]
        k, trap = self.here.get(b + m, (0, ""))
        other = [x for x in ("jo jno", "jb jae", "je jne", "jbe ja", "js jns", "jp jnp", "jl jge", "jle jg") if op in x.split()]
        if other and trap in ("ud2", "int3") and now.split()[0] in other[0].split() and now.split()[0] != op and now.split()[1:] == ["%x" % (b + m + k)]:
            return trap, m + k
        return None

    def flags_are_free(self, a):
        """Whether what the flags hold before `a` is written before it is read."""
        for _ in range(60):
            n, text = self.steps[a]
            op = text.split()[0]
            if op in ("call", "ret", "ud2") or re.match(r"(add|sub|and|or|xor|cmp|test|neg|imul|mul|div|idiv)[bwlq]?$|v?u?comis[sd]$|v?ptest$", op):
                return True
            if op == "jmp" and "*" not in text and int(text.split()[1], 16) in self.sizes:
                # Another function.
                return True
            if op in ("shlx", "shrx", "sarx", "rorx", "mulx"):
                # These leave the flags alone.
                a += n
                continue
            if op[0] == "j" or re.match(r"cmov|set|adc|sbb|adcx|adox|rc[lr]|ro[lr]|sh[lr]d?|sar|pushf|lahf|cmc|loop", op):
                if re.match(r"(sh[lr]|sar)[bwlq]? *\$0x", text):
                    return True
                return False
            a += n
        return False

    def same(self, a, b, depth, known=()):
        """`alike`, where an address may count from a register that is `known` to be this far from another."""
        got = self.alike(a, b, depth)
        if got or not known:
            return got
        for x in known:
            got = self.alike(a, b, 0, (x, *known[x]))
            if got:
                self.used.setdefault(a, set()).add((x, *known[x]))
                return got
        return None

    def alike(self, a, b, depth, known=None):
        """The bytes of the instruction there and of what does the same here, where the stack pointer
        is `depth` lower, or None. With `known`, the address here counts from that register."""
        n, old = self.steps[a]
        m, new = self.here[b]
        if known:
            named = lambda text: self.counted(text, known)
            new = new if new.startswith("push ") else named(re.sub(r"^rex (?=mov +%[sd]il,)", "", new))
            if new is None:
                return None
        else:
            named = lambda text: text
        if depth:
            by = lambda x: "%s(%%rsp" % (hex(int(x[1] or "0", 16) + depth) if int(x[1] or "0", 16) + depth else "")
            if re.search(r"%[re]?sp", re.sub(r"\(%rsp[,)]", "", old).replace("cmp    %r15,%rsp", "")):
                return None
            lower = re.sub(r"(-?0x[0-9a-f]+)?\(%rsp", by, old)
        else:
            lower = old
        if new == lower:
            return n, m
        got = self.number(a, b, lower, new, n, m)
        if got:
            return got
        number = re.match(r"mov([lq]?) +\$(0x[0-9a-f]+),(.*)$", lower)
        if number:
            size, value, place = number[1], int(number[2], 16), number[3]
            value -= (value >> 63) << 64
            whole64 = size == "q" or place[:2] == "%r" and not place.endswith("d")
            free = self.flags_are_free(a + n)
            big = place if "(" in place else self.wide(place)
            if value == 0 and free and re.sub(r"%\w+", lambda r: self.wide(r[0]), new) == "xor    %s,%s" % (big, big):
                return n, m
            if value == 0 and free and size and re.sub(" +", " ", new) == "and%s $0x0,%s" % (size, place):
                return n, m
            if value in (-1, 0xffffffff) and free and size and re.sub(" +", " ", new) == "or%s $0x%s,%s" % (size, "f" * (16 if size == "q" else 8), place):
                return n, m
            if new.split()[0] == "push" and int(new.split("$")[1], 16) == value & 2 ** 64 - 1 and (whole64 or 0 <= value < 128 and not size):
                k, then = self.here.get(b + m, (0, ""))
                self.calls[self.first(a)] = a
                if re.sub(" +", " ", named(then) or "") in ("pop " + big, "popq " + big, "pop %s" % big):
                    return n, m + k
        return None

    def number(self, a, b, old, new, n, m):
        """`alike` for sums and comparisons with some numbers, some numbers of 64 bits, and an address that is
        a register's."""
        old, new = (re.sub(" +", " ", x) for x in (old, new))
        wide = lambda text: re.sub(r"%\w+", lambda r: self.wide(r[0]), text)
        got = re.fullmatch(r"cmp \$0x0,(%\w+)", old)
        if got and new == "test %s,%s" % (got[1], got[1]):
            return n, m
        got = re.fullmatch(r"lea (?:0x0)?\((%\w+)\),(%\w+)", old)
        if got and new == "mov %s,%s" % got.groups():
            return n, m
        if not self.flags_are_free(a + n):
            return None
        got = re.fullmatch(r"(add|sub)([lq]?) \$0x(1|80),(.*)", old)
        if got and got[3] == "1" and new == {"add": "inc", "sub": "dec"}[got[1]] + got[2] + " " + got[4]:
            return n, m
        if got and got[3] == "80" and re.fullmatch(r"%s%s \$0xf{6,14}80,%s" % ({"add": "sub", "sub": "add"}[got[1]], got[2], re.escape(got[4])), new):
            wide64 = got[2] == "q" or self.wide(got[4]) == got[4] and got[4][0] == "%"
            return (n, m) if len(new.split("$0x")[1].split(",")[0]) == (16 if wide64 else 8) else None
        got = re.fullmatch(r"mov \$0xffffffff,(%\w+)", old)
        if got and new == "or $0xffffffff," + got[1] and got[1] != self.wide(got[1]):
            return n, m
        got = re.fullmatch(r"movabs \$0x([0-9a-f]+),(%\w+)", old)
        if got:
            # What the instructions here leave in the register.
            value, at, end = None, b, b + 12
            while at < end and at in self.here and value != int(got[1], 16):
                k, text = self.here[at]
                text = re.sub(" +", " ", text)
                x = re.fullmatch(r"(push|mov|shl|shr) (?:\$(?:0x)?([0-9a-f]+)(?:,(%\w+))?|(%\w+))", text)
                if x and x[1] == "push" and x[2] and value is None:
                    k2, then = self.here.get(at + k, (0, ""))
                    if re.sub(" +", " ", then) != "pop " + got[2]:
                        return None
                    value, k = int(x[2], 16), k + k2
                    self.calls[self.first(a)] = a
                elif x and x[1] == "mov" and x[2] and value is None and self.wide(x[3]) == got[2] and x[3] != got[2]:
                    value = int(x[2], 16)
                elif x and x[1] in ("shl", "shr") and value is not None and (x[3] or x[4]) == got[2]:
                    by = int(x[2] or "1", 16)
                    value = value << by & 2 ** 64 - 1 if x[1] == "shl" else value >> by
                else:
                    return None
                at += k
            return (n, at - b) if value == int(got[1], 16) else None
        return None

    @staticmethod
    def counted(text, known):
        """The instruction with its address counted from the other register, as objdump would write it."""
        name, base, by = known
        got = BASED.search(text)
        if not got or got[2] != name:
            return None
        at = int(got[1] or "0", 16) + by
        # The register may be named only there.
        return text[:got.start()] + (hex(at) if at or base in ("%rbp", "%r13") else "") + "(" + base + got[3] + text[got.end():]

    def takes(self, text, depth=0):
        """If it takes an address into a register: that one, the one it counts from, and how far from it."""
        got = re.fullmatch(r"lea +(-?0x[0-9a-f]+)?\((%r[a-z0-9]+)\),(%r[a-z0-9]+)", text)
        if not got or got[3][-1] in "dwb" and got[3][2:3].isdigit() or got[3] == "%rsp":
            return None
        return got[3], got[2], int(got[1] or "0", 16) - (depth if got[2] == "%rsp" else 0)

    @staticmethod
    def forget(known, writes, stack=False):
        """What is still known after these registers were written."""
        gone = lambda x: writes >> NUMBER[x[1:]] & 1
        return {x: y for x, y in known.items() if not gone(x) and not gone(y[0])}

    @staticmethod
    def wide(name):
        """The register of 64 bits that this one is the lower half of."""
        return name[:-1] if re.match(r"%r\d+d$", name) else re.sub(r"^%e", "%r", name)

    def first(self, a):
        """Where the function starts that has the address `a`."""
        return self.limits[bisect.bisect_right(self.limits, a) - 1]

    def leads(self, first):
        """The places in the function at `first` whose addresses it takes: its tables and constants."""
        if first not in self.found:
            at, end, self.found[first] = first, first + self.sizes[first], set()
            while at < end and at in self.steps:
                n, text = self.steps[at]
                far = re.match(r"lea .*# (?:0x)?([0-9a-f]+)", text)
                if far and at < int(far[1], 16) < end:
                    self.found[first].add(int(far[1], 16))
                at += n
        return self.found[first]

    def clears(self, b, back, missing):
        """Whether the next instruction here is a `vzeroupper`, in a fragment or not. None if it is not known yet."""
        while b in self.here:
            word = self.here[b][1].split()
            if word[0] in ("call", "jmp") and "*" not in word[1]:
                b = int(word[1], 16)
            elif word[0] == "ret" and back:
                b, back = back[-1], back[:-1]
            else:
                return word[0] == "vzeroupper"
        missing.add(b)

    def fits(self, a, b, missing):
        """Whether the function at `a` may be the one that is here at `b`, from its first instructions."""
        back, known = (), {}
        for _ in range(200):
            n, text = self.steps[a]
            op = text.split()[0]
            if op == "jmp" and "*" not in text:
                a = int(text.split()[1], 16)
                continue
            if op == "vzeroupper":
                is_here = self.clears(b, back, missing)
                if is_here is None:
                    return False
                if not is_here:
                    a += n
                    continue
            while b in self.here:
                m, now = self.here[b]
                word = now.split()[0]
                if word == "ret" and back:
                    b, back = back[-1], back[:-1]
                elif word in ("call", "jmp") and "*" not in now and (op != "call" or word == "jmp"):
                    b, back = int(now.split()[1], 16), back + (b + m,) * (word == "call")
                elif word == "lea" and self.takes(now) and BASED.search(text) and op[0] != "j" and op != "call" and not now.endswith(",%r15") and not self.same(a, b, 8 * len(back), known):
                    x, *place = self.takes(now, 8 * len(back))
                    known = {**self.forget(known, 1 << NUMBER[x[1:]]), x: tuple(place)}
                    b += m
                else:
                    break
            if b not in self.here:
                missing.add(b)
                return False
            if op == "call" or now in ("ud2", "int3"):
                return True
            if "#" in text or op[0] == "j":
                if word != op and not self.hops(op, b):
                    return False
                step = n, m if word == op else self.hops(op, b)[1]
            else:
                step = self.same(a, b, 8 * len(back), known)
            if not step:
                return False
            if op in ("ret", "ud2", "jmp"):
                return True
            known = self.forget(known, (registers(text) or (0, ANY))[1])
            if self.takes(text) and self.takes(text)[0] != self.takes(text)[1]:
                known[self.takes(text)[0]] = self.takes(text)[1:]
            a, b = a + step[0], b + step[1]
        return True

    def walk(self, roots):
        """Follows both programs. Returns the places here whose instructions are not known."""
        start, old, there, new, steps, sizes = self.start, self.old, self.there, self.new, self.steps, self.sizes
        i32 = lambda part, at: struct.unpack_from("<i", part, at)[0]
        seen, missing, todo = {}, set(), [(a, b, (), {}) for a, b in roots]
        self.calls, self.named, self.count = {}, [], 0
        self.used, self.extra, self.stops, self.over, self.rows, self.taken = {}, {}, set(), set(), {}, {x for x, _ in roots}
        self.gone = set()
        entries, late, inner = {}, [], set()
        while todo or late:
            if not todo:
                # Where a call may lead to the function or to a fragment that starts with that call:
                # when it is known by now, or else the innermost one that is not known as a fragment.
                late.sort(key=lambda x: x[3] in entries)
                a, b, back, target, chain = late.pop()
                if target not in entries:
                    fit = [x for x in chain if x not in inner and self.fits(target, x, missing)]
                    if not fit:
                        self.assertTrue(missing, hex(target))
                        continue
                    entries[target] = fit[-1]
                todo.append((a, b, back, {}))
            a, b, back, known = todo.pop()
            first = self.first(a)
            end = first + sizes[first]
            while a < end:
                self.assertTrue(a in steps, hex(a))
                extra = []
                n, text = steps[a]
                if self.loads_back(a, b, back, seen):
                    self.over.add(a)
                    a += n
                    continue
                if text == "vzeroupper":
                    is_here = self.clears(b, back, missing)
                    if is_here is None:
                        break
                    if not is_here:
                        # See `halves`.
                        self.gone.add(a)
                        self.over.add(a)
                        a += n
                        continue
                op = [x for x in text.split() if x not in ("bnd", "notrack", "lock", "rep", "repz", "repnz", "data16", "cs")][0]
                direct = "*" not in text
                if op == "call" and direct and steps[int(text.split()[1], 16)][1] == "ret":
                    # What only returns is not called.
                    self.over.add(a)
                    a += n
                    continue
                waits = False
                # Into fragments and out of them. A jump that is gone has what it led to here.
                gone = op == "jmp" and direct and not first <= int(text.split()[1], 16) < end
                while b in self.here:
                    m, now = self.here[b]
                    word = now.split()[0]
                    if word == "ret" and back:
                        b, back = back[-1], back[:-1]
                    elif word in ("call", "jmp") and "*" not in now and not gone and op != "jmp":
                        to = int(now.split()[1], 16)
                        if op == "call" and direct and (word == "call" or back):
                            target, chain, x = int(text.split()[1], 16), [b, to] if back and word == "call" else [to], to
                            while x in self.here and self.here[x][1].split()[0] == "call" and "*" not in self.here[x][1] and len(chain) < 9:
                                x = int(self.here[x][1].split()[1], 16)
                                chain.append(x)
                            if x not in self.here:
                                missing.add(x)
                                waits = True
                                break
                            if len(chain) > 1 and target not in entries:
                                late.append((a, b, back, target, chain))
                                waits = True
                                break
                            if len(chain) == 1 or entries[target] in (to, b):
                                break
                        if word == "call":
                            self.calls[first] = a
                            back += (b + m,)
                        inner.add(to)
                        b = to
                    elif word == "lea" and self.takes(now) and BASED.search(text) and op[0] != "j" and op != "call" and not now.endswith(",%r15") and not self.same(a, b, 8 * len(back), known):
                        # One more: it takes an address into a register that nothing needs.
                        x, base, by = self.takes(now, 8 * len(back))
                        extra.append((x, base, by))
                        known = {**self.forget(known, 1 << NUMBER[x[1:]]), x: (base, by)}
                        b += m
                    else:
                        break
                    self.assertLess(len(back), 8)
                if waits:
                    break
                if b not in self.here:
                    missing.add(b)
                    break
                self.assertEqual(self.extra.get(a, extra), extra, hex(a))
                if a in seen:
                    self.assertEqual(seen[a], (b, back), hex(a))
                    break
                seen[a] = b, back
                self.extra[a] = extra
                self.count += 1
                m, now = self.here[b]
                if now in ("ud2", "int3") and op != now and not gone:
                    self.assertEqual(self.certain(a), now, hex(a))
                    self.stops.add(a)
                    break
                here, there_too = old[a - start:a - start + n], new[b - there:b - there + m]
                far = re.search(r"# (?:0x)?([0-9a-f]+)", text)
                if far:
                    # The same instruction, but for its distance.
                    self.assertEqual(n, m, hex(a))
                    k = next(k for k in (4, 5, 8) if a + n + i32(here, n - k) == int(far[1], 16))
                    self.assertEqual(here[:n - k] + here[n - k + 4:], there_too[:n - k] + there_too[n - k + 4:], hex(a))
                    target, goes = int(far[1], 16), b + m + i32(there_too, n - k)
                    if not first < target < end:
                        if start <= target < start + len(old) and target in sizes:
                            self.taken.add(target)
                            todo.append((target, goes, (), {}))
                        elif target in self.tables and goes != target:
                            # The table of relocations, which is behind the headers now: its start and its end.
                            self.named.append(goes)
                        else:
                            self.assertEqual(target, goes, hex(a))
                    elif re.match(r"movslq (0x0)?\(%" + text.split("#")[0].split("%")[-1].strip() + ",", steps[a + n][1]):
                        # A table of jumps, up to the next one or the first row that leads out of the instructions.
                        until, row = min((x for x in self.leads(first) if x > target), default=end), 0
                        while target + 4 * row + 4 <= until:
                            by = i32(old, target - start + 4 * row)
                            if not first <= target + by < target or target + by not in steps:
                                break
                            todo.append((target + by, goes + i32(new, goes - there + 4 * row), back, known))
                            self.rows.setdefault(first, set()).add(target + by)
                            row += 1
                        self.assertTrue(row)
                    else:
                        # Constants, from 16 bytes on after this address up to the function's end.
                        n16 = end - target - 16
                        self.assertGreater(n16, 0)
                        self.assertEqual(old[target + 16 - start:end - start], new[goes + 16 - there:goes + 16 - there + n16], hex(a))
                elif op[0] == "j" and direct and self.hops(op, b):
                    # Not to a trap elsewhere, but over one that is right here.
                    trap, m = self.hops(op, b)
                    self.over.add(a)
                    target = int(text.split()[1], 16)
                    self.assertEqual("int3" if target == end and target not in sizes else self.certain(target), trap, hex(a))
                elif (op[0] == "j" or op in ("call", "loop")) and direct:
                    target = int(text.split()[-1 if "<" not in text else -2], 16)
                    if op == "jmp" and now.split()[0] != "jmp":
                        # The jump is gone: what it led to is right here.
                        todo.append((target, b, back, known if first <= target < end else {}))
                        break
                    goes = int(now.split()[-1], 16) if re.search(r" (0x)?[0-9a-f]+$", now) else None
                    last = op == "call" and back and (now.split()[0] != "call" or entries.get(target) == b)
                    if last and now.split()[0] != "jmp":
                        # The function that the fragment ends with is right behind it.
                        goes = b
                    self.assertTrue(last or now.split()[0] == op, "%x: %s, %x: %s" % (a, text, b, now))
                    if target == end and target not in sizes:
                        # Behind the function: a trap.
                        self.assertEqual((old[target - start], new[goes - there]), (0xcc, 0xcc))
                    elif first <= target < end and op != "call":
                        todo.append((target, goes, back, known))
                    elif op == "call" or not back:
                        # It starts at this function. A jump there leaves this one for good.
                        self.assertEqual(entries.setdefault(target, goes), goes, hex(a))
                        todo.append((target, goes, (), {}))
                    else:
                        # Out of a fragment that was called: only to what never comes back.
                        self.assertEqual(self.certain(target), "int3", hex(a))
                        todo.append((target, goes, (), {}))
                    if op == "jmp":
                        break
                    if last:
                        a, b, back, known = a + n, back[-1], back[:-1], {}
                        continue
                elif text == "lea    0x1010(%rbx),%r15" and now == "lea    0x1050(%rbx),%r15":
                    # Fragments need some bytes more below the stack's limit.
                    self.assertEqual(n, m)
                else:
                    step = self.same(a, b, 8 * len(back), known)
                    self.assertTrue(step, "%x: %s, %x: %s" % (a, text, b, now))
                    n, m = step
                    if op in ("ret", "ud2") or op == "jmp":
                        self.assertFalse(back and op == "ret", hex(a))
                        break
                known = self.forget(known, ANY if op == "call" else (registers(text) or (0, ANY))[1])
                if self.takes(text) and self.takes(text)[0] != self.takes(text)[1]:
                    known[self.takes(text)[0]] = self.takes(text)[1:]
                a, b = a + n, b + m
        # A call or a `push` changes what is below the stack pointer. No function with one that was not
        # there before has anything there.
        for a in seen:
            if re.search(r"-0x[0-9a-f]+\(%rsp", steps[a][1]) and not steps[a][1].startswith("lea "):
                self.assertNotIn(self.first(a), self.calls, hex(a))
        return missing

    @staticmethod
    def whole(text):
        """The numbers of the vector registers of which an instruction may read the upper half, and of those it fills."""
        op, _, rest = text.split("#")[0].partition(" ")
        if op[0] != "v" or op == "vzeroupper":
            return set(), set()
        parts = [x for x in re.findall(r"(?:[^,(]|\([^)]*\))+", rest.replace(" ", ""))]
        numbers = lambda x, kind: {int(n) for n in re.findall(r"%" + kind + r"mm(\d+)$", x)}
        known = any(names.fullmatch(op) for kind, names in KINDS if kind == "vector") or re.fullmatch(r"vmov[qd]|vcvttsd2si|vmovmskp[sd]|vpmovmskb|vucomis[sd]", op)
        if not known:
            return set(range(16)), set()
        goes = parts[-1]
        # Comparisons write no register.
        fills = set() if op.startswith("vucomis") else numbers(goes, "[xy]")
        reads = set().union(*(numbers(x, "y") for x in parts[:-1])) if len(parts) > 1 else set()
        if op.startswith("vfma") or op.startswith("vucomis"):
            reads |= numbers(goes, "y")
        if op in ("vxorps", "vxorpd", "vpxor") and parts[0] == parts[1]:
            # Zero, whatever was in it.
            reads = set()
        return reads, fills

    def halves(self):
        """Behind each `vzeroupper` that is gone nothing reads the upper half of a vector register before something writes
        it, on any way on, into what is called and back out of it. Followed forward: which halves may not be zero as they were.
        A bit for each that is so since this function was called, and 16 bits further for each that was before: these
        do not go back out of it, but on behind each call."""
        steps, sizes = self.steps, self.sizes
        # What an address may lead to.
        far = [x for x in self.taken if x in sizes]
        state, came, todo, count = {}, {}, [], 0
        def go(a, d, of=None):
            more = d & ~state.get(a, 0)
            if more:
                state[a] = state.get(a, 0) | d
                todo.append(a)
                for r in range(16):
                    if (more | more >> 16) >> r & 1:
                        came.setdefault((a, r), of)
        for a in self.gone:
            go(a + steps[a][0], 0xffff)
        while todo:
            a = todo.pop()
            d, first, (n, line) = state[a], self.first(a), steps[a]
            count += 1
            end = first + sizes[first]
            words = line.split()
            op = words[0]
            reads, fills = self.whole(line)
            for r in reads:
                if (d | d >> 16) >> r & 1:
                    way, x = [], a
                    while x is not None and len(way) < 40:
                        way.append("%x" % x)
                        x = came.get((x, r))
                    self.fail("%s: the upper half of register %d: %s" % (line, r, " < ".join(way)))
            for r in fills:
                d &= ~(0x10001 << r)
            if op == "vzeroupper" and a not in self.gone:
                d = 0
            if op == "ret":
                # To behind all that calls this function, or one that goes on in it.
                past, up = set(), [first]
                while up and d & 0xffff:
                    f = up.pop()
                    if f not in past:
                        past.add(f)
                        for after in self.after.get(f, ()):
                            go(after, d & 0xffff, a)
                        up += self.over_to.get(f, ())
                continue
            if op in ("ud2", "int3"):
                continue
            targets = []
            if "*" in line and op in ("call", "jmp"):
                targets = sorted(self.rows.get(first, ())) if op == "jmp" and self.rows.get(first) else far
            elif op == "call" or op[0] == "j" or op == "loop":
                targets = [int(words[1], 16)]
            for x in targets:
                # Where a function goes on in another, that returns for it.
                if op != "call" and x in steps:
                    go(x, d, a)
                elif x in steps:
                    go(x, (d | d >> 16) << 16 & 0xffff0000, a)
            if op != "jmp" and a + n < end:
                go(a + n, d, a)
        return count

    def ways(self):
        """Behind which places a function returns, and which functions go on in it by a jump."""
        self.after, self.over_to = {}, {}
        far = [x for x in self.taken if x in self.sizes]
        for a, (n, line) in self.steps.items():
            words = line.split()
            if not words or words[0] not in ("call",) and words[0][0] != "j":
                continue
            first = self.first(a)
            if "*" in line:
                targets = [] if words[0] == "jmp" and self.rows.get(first) else far
            else:
                targets = [x for x in [int(words[1], 16)] if x in self.sizes] if len(words) > 1 and re.fullmatch("[0-9a-f]+", words[1]) else []
            for x in targets:
                if words[0] == "call":
                    self.after.setdefault(x, set()).add(a + n)
                elif x != first:
                    self.over_to.setdefault(x, set()).add(first)

    def known(self, places):
        """For every form of an instruction that the program comes to: the tool knows all that it does with
        the ordinary registers, or says that it does not know it. What is not known here, it must not either."""
        forms = {self.old[a - self.start:a - self.start + self.steps[a][0]]: self.steps[a][1] for a in places}
        with tempfile.TemporaryDirectory() as folder:
            lines, told = Path(folder, "lines"), Path(folder, "told")
            # And some that it cannot know: nonsense, and what the processor has but the program does not.
            strange = "0f 38 f0 00", "62 f1 7c 48 10 00", "0f c7 08", "c4 e2 f1 f5 c0", "c5 f9 d0 c1", "0f a2", "f3 a4", "0f 05", "c6 f8 00", "fe d0"
            lines.write_text("".join(x + "\n" for x in [*(x.hex(" ") for x in forms), *strange]))
            subprocess.run([TOOL, "--uses", lines, told], check=True)
            told = told.read_text().split("\n")[:-1]
        self.assertEqual(len(told), len(forms) + len(strange))
        self.assertEqual(set(told[len(forms):]), {"?"})
        wrong, back = [], {}
        for (bytes_, text), got in zip(forms.items(), told):
            mine, name = registers(text), text.split()[0]
            if got == "?":
                back[name] = back.get(name, 0) + 1
                continue
            reads, writes, whole = (int(x, 16) for x in got.split())
            # It may take it to read or write more, never less.
            if mine is None or mine[0] & ~reads or mine[1] & ~writes or whole & ~mine[2] or whole & ~writes:
                wrong.append((bytes_.hex(" "), text, got, mine and " ".join("%x" % x for x in mine)))
        self.assertFalse(wrong[:20], len(wrong))
        print("known: %d forms, not known: %s" % (len(forms) - sum(back.values()), back), file=sys.stderr)

    def test_the_data_are_as_they_were(self):
        """The writable data are in the file, as the linker put them there."""
        if not WHOLE.is_file():
            self.skipTest("needs bob_with_symbols")
        whole = WHOLE.read_bytes()
        (_, at, address, n, _), (_, old, there, size, _) = (segments(x, LOAD)[-1] for x in (self.data, whole))
        self.assertEqual(address, there)
        self.assertEqual(self.data[at:at + n], whole[old:old + n])
        self.assertFalse(any(whole[old + n:old + size].rstrip(b"\xcc")))

    def test_it_starts(self):
        for args, text in ((["--version"], None), (["eval", "--json"], "box(10,20,30)\n")):
            done = subprocess.run([BOB, *args], input=text, capture_output=True, text=True, timeout=20)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue(done.stdout)


if __name__ == "__main__":
    unittest.main()
