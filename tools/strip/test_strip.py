"""What tools/strip leaves of the Linux program starts, and its headers describe the file.

Usage: BOB=path/to/bob [BOB_WITH_SYMBOLS=path] python3 tools/strip/test_strip.py -v
"""
import bisect
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest

BIN = Path(__file__).resolve().parents[2] / "bazel-bin"
BOB = Path(os.environ.get("BOB", BIN / "bob")).resolve()
WHOLE = Path(os.environ.get("BOB_WITH_SYMBOLS", BIN / "bob_with_symbols"))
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


def folded(data):
    """Whether the program starts at what `fold` in tools/strip writes."""
    start, = struct.unpack_from("<Q", data, 24)
    return data[start:start + 2] == b"\x31\xc9"


def made(data):
    """What the start of a folded program writes, by address, and where it goes on, for a program that is loaded at 0."""
    start, = struct.unpack_from("<Q", data, 24)
    to = lambda i: start + i + 4 + struct.unpack_from("<i", data, start + i)[0]
    at, page, writable, go_on = to(5), to(12), to(24), to(95)
    assert (to(36), to(43), to(77)) == (writable, 0, page)
    found = {}
    for address, size in ((page, PAGE), (writable, segments(data, LOAD)[-1][4])):
        out = bytearray()
        while True:
            skip, n = data[at:at + 2]
            out += bytes(skip) + data[at + 2:at + 2 + n]
            at += 2 + n
            if not n:
                break
        found[address] = out + bytes(min(size, 4 * PAGE) - len(out))
    place = 0
    for v, in struct.iter_unpack("<I", data[at:at + 4 * struct.unpack_from("<I", data, start + 48)[0]]):
        place += 8 * (v >> 21)
        struct.pack_into("<Q", found[writable], place, v & 0x1fffff)
        place += 8
    return found, go_on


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
            if b[3]:
                self.assertLessEqual(a[1] + a[3], b[1], "in the file")
            self.assertLessEqual(a[2] + a[4], b[2], "in memory")
        self.assertEqual(max(offset + filesz for _, offset, _, filesz, _ in loads), len(self.data))
        entry, = struct.unpack_from("<Q", self.data, 24)
        self.assertTrue(any(flags & 1 and a <= entry < a + n for flags, _, a, n, _ in loads))

    def test_the_start_writes_what_is_not_in_the_file(self):
        if not folded(self.data) or not WHOLE.is_file():
            self.skipTest("needs a folded program and bob_with_symbols")
        whole = WHOLE.read_bytes()
        found, go_on = made(self.data)
        if not packed(self.data, whole):
            self.assertEqual(go_on, struct.unpack_from("<Q", whole, 24)[0])
        self.assertEqual(relocations(self.data)[1][RELASZ], 0)
        before = memory(whole)
        for address, out in found.items():
            start = max(a for a in before if a <= address)
            old = bytearray(before[start][address - start:][:PAGE])
            old += bytes(PAGE - len(old))
            for place, info, target in struct.iter_unpack("<QQQ", relocations(whole)[0]):
                self.assertEqual(info, 8, "R_X86_64_RELATIVE")
                if address <= place < address + PAGE:
                    if packed(self.data, whole) and target >= code(whole)[0]:
                        # `test_the_code_does_the_same` follows this one.
                        target, = struct.unpack_from("<Q", out, place - address)
                    struct.pack_into("<Q", old, place - address, target)
            # The linker fills up the last page of a segment with 0xcc.
            self.assertEqual(out[:PAGE].rstrip(b"\0"), old.rstrip(b"\xcc").rstrip(b"\0"))
            self.assertFalse(any(out[PAGE:]))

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
        if not folded(self.data):
            self.assertEqual(relocations(self.data)[0], relocations(whole)[0])
        before = memory(whole)
        for flags, offset, address, filesz, _ in segments(self.data, LOAD):
            if address == 0:
                continue
            start = max(a for a in before if a <= address)
            old = before[start][address - start:]
            new = self.data[offset:offset + filesz]
            if flags & 1 and packed(self.data, whole):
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
        if not packed(self.data, whole) or not folded(self.data):
            self.skipTest("nothing moved")
        start, old = code(whole)
        there, new = code(self.data)
        steps, sizes = listing(WHOLE), functions(whole)
        limits = sorted(sizes)
        i32 = lambda part, at: struct.unpack_from("<i", part, at)[0]
        made_here, go_on = made(self.data)
        # What the data lead to, there and here.
        roots = [(struct.unpack_from("<Q", whole, 24)[0], go_on)]
        filled = {}
        for page, out in made_here.items():
            filled.update((page + i, out[i:i + 8]) for i in range(0, len(out), 8))
        for place, _, target in struct.iter_unpack("<QQQ", relocations(whole)[0]):
            goes, = struct.unpack("<Q", filled[place])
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
        self.assertEqual(self.named, 2 * [relocations(self.data)[1][RELA]])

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
            if op[0] == "j" or re.match(r"cmov|set|adc|sbb|adcx|adox|rc[lr]|ro[lr]|sh[lr]d?|sar|pushf|lahf|cmc|loop", op):
                if re.match(r"(sh[lr]|sar)[bwlq]? *\$0x", text):
                    return True
                return False
            a += n
        return False

    def same(self, a, b, depth):
        """The bytes of the instruction there and of what does the same here, where the stack pointer
        is `depth` lower, or None."""
        n, old = self.steps[a]
        m, new = self.here[b]
        if depth:
            by = lambda x: "%s(%%rsp" % (hex(int(x[1] or "0", 16) + depth) if int(x[1] or "0", 16) + depth else "")
            if re.search(r"%[re]?sp", re.sub(r"\(%rsp[,)]", "", old).replace("cmp    %r15,%rsp", "")):
                return None
            lower = re.sub(r"(-?0x[0-9a-f]+)?\(%rsp", by, old)
        else:
            lower = old
        if new == lower:
            return n, m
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
                if re.sub(" +", " ", then) in ("pop " + big, "popq " + big, "pop %s" % big):
                    return n, m + k
        return None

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

    def fits(self, a, b, missing):
        """Whether the function at `a` may be the one that is here at `b`, from its first instructions."""
        back = ()
        for _ in range(200):
            n, text = self.steps[a]
            op = text.split()[0]
            if op == "jmp" and "*" not in text:
                a = int(text.split()[1], 16)
                continue
            while b in self.here:
                m, now = self.here[b]
                word = now.split()[0]
                if word == "ret" and back:
                    b, back = back[-1], back[:-1]
                elif word in ("call", "jmp") and "*" not in now and (op != "call" or word == "jmp"):
                    b, back = int(now.split()[1], 16), back + (b + m,) * (word == "call")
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
                step = self.same(a, b, 8 * len(back))
            if not step:
                return False
            if op in ("ret", "ud2", "jmp"):
                return True
            a, b = a + step[0], b + step[1]
        return True

    def walk(self, roots):
        """Follows both programs. Returns the places here whose instructions are not known."""
        start, old, there, new, steps, sizes = self.start, self.old, self.there, self.new, self.steps, self.sizes
        i32 = lambda part, at: struct.unpack_from("<i", part, at)[0]
        seen, missing, todo = {}, set(), [(a, b, ()) for a, b in roots]
        self.calls, self.named, self.count = {}, [], 0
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
                todo.append((a, b, back))
            a, b, back = todo.pop()
            first = self.first(a)
            end = first + sizes[first]
            while a < end:
                self.assertTrue(a in steps, hex(a))
                n, text = steps[a]
                op = [x for x in text.split() if x not in ("bnd", "notrack", "lock", "rep", "repz", "repnz", "data16", "cs")][0]
                direct = "*" not in text
                if op == "call" and direct and steps[int(text.split()[1], 16)][1] == "ret":
                    # What only returns is not called.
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
                    else:
                        break
                    self.assertLess(len(back), 8)
                if waits:
                    break
                if b not in self.here:
                    missing.add(b)
                    break
                if a in seen:
                    self.assertEqual(seen[a], (b, back), hex(a))
                    break
                seen[a] = b, back
                self.count += 1
                m, now = self.here[b]
                if now in ("ud2", "int3") and op != now and not gone:
                    self.assertEqual(self.certain(a), now, hex(a))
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
                            todo.append((target, goes, ()))
                        elif target in self.tables and goes != target:
                            # The table of relocations, which is empty now: from its start to its start.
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
                            todo.append((target + by, goes + i32(new, goes - there + 4 * row), back))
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
                    target = int(text.split()[1], 16)
                    self.assertEqual("int3" if target == end and target not in sizes else self.certain(target), trap, hex(a))
                elif (op[0] == "j" or op in ("call", "loop")) and direct:
                    target = int(text.split()[-1 if "<" not in text else -2], 16)
                    if op == "jmp" and now.split()[0] != "jmp":
                        # The jump is gone: what it led to is right here.
                        todo.append((target, b, back))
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
                        todo.append((target, goes, back))
                    elif op == "call" or not back:
                        # It starts at this function. A jump there leaves this one for good.
                        self.assertEqual(entries.setdefault(target, goes), goes, hex(a))
                        todo.append((target, goes, ()))
                    else:
                        # Out of a fragment that was called: only to what never comes back.
                        self.assertEqual(self.certain(target), "int3", hex(a))
                        todo.append((target, goes, ()))
                    if op == "jmp":
                        break
                    if last:
                        a, b, back = a + n, back[-1], back[:-1]
                        continue
                elif text == "lea    0x1010(%rbx),%r15" and now == "lea    0x1050(%rbx),%r15":
                    # Fragments need some bytes more below the stack's limit.
                    self.assertEqual(n, m)
                else:
                    step = self.same(a, b, 8 * len(back))
                    self.assertTrue(step, "%x: %s, %x: %s" % (a, text, b, now))
                    n, m = step
                    if op in ("ret", "ud2") or op == "jmp":
                        self.assertFalse(back and op == "ret", hex(a))
                        break
                a, b = a + n, b + m
        # A call or a `push` changes what is below the stack pointer. No function with one that was not
        # there before has anything there.
        for a in seen:
            if re.search(r"-0x[0-9a-f]+\(%rsp", steps[a][1]) and not steps[a][1].startswith("lea "):
                self.assertNotIn(self.first(a), self.calls, hex(a))
        return missing

    def test_data_are_written_at_the_start(self):
        """The writable data are not in the file: a list behind the start tells what they hold."""
        load = segments(self.data, LOAD)[-1]
        if load[3] or folded(self.data):
            self.skipTest("the data are in the file, or `fold` wrote the start")
        start, = struct.unpack_from("<Q", self.data, 24)
        far, near, count = [struct.unpack_from("<I", self.data, start + at)[0] for at in (10, 3, 15)]
        self.assertEqual(start + 14 + far, load[2])
        at, made = start + 7 + near, bytearray()
        for skip, x in struct.iter_unpack("BB", self.data[at:at + 2 * count]):
            made += bytes(skip) + bytes([x])
        self.assertEqual(at + 2 * count, segments(self.data, LOAD)[0][3])
        if not WHOLE.is_file():
            self.skipTest("needs bob_with_symbols")
        whole = WHOLE.read_bytes()
        data = memory(whole)[load[2]]
        self.assertEqual(bytes(made), data[:len(made)])
        # The linker fills up the last page with 0xcc.
        self.assertFalse(any(data[len(made):].rstrip(b"\xcc")))
        # It goes on where the whole program starts.
        back, = struct.unpack_from("<I", self.data, start + 30)
        self.assertEqual(start + 34 + back, struct.unpack_from("<Q", whole, 24)[0])

    def test_it_starts(self):
        for args, text in ((["--version"], None), (["eval", "--json"], "box(10,20,30)\n")):
            done = subprocess.run([BOB, *args], input=text, capture_output=True, text=True, timeout=20)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue(done.stdout)


if __name__ == "__main__":
    unittest.main()
