# strip

`strip IN OUT [OFTEN]` makes the released Linux program from what the Rattle compiler and linker made. It is written
in Rattle and runs as the last step of the build. The program that comes out is not compressed and does not unpack or
change itself: it holds the compiler's code, starts where the compiler's program starts, and only does what that does.

What it does:
- Leaves out the symbol table, section headers and the filling between and behind the parts of the file.
- Puts the table of relocations behind the headers, and the data before the code in the file.
- Moves functions together, keeps equal ones once, and leaves out those that nothing leads to.
- Where code seldom runs: writes instructions in a shorter form that does the same (`mov $0,%esi` as `xor %esi,%esi`),
  and keeps a run of instructions that is there several times only once. The other places call it or jump to it.
- Where code seldom runs: an address that is more than 127 bytes from where a register points takes four bytes in each
  instruction. Where several are near each other and a register has nothing in it that is still needed, one more
  instruction (`lea`) takes an address near them into it, and they count from that with one byte. What is read and
  written, and where, stays the same. See `src/near.rt`.
- Where code seldom runs: leaves out a `vzeroupper` if nothing reads the upper half of a vector register behind it
  before something writes it. See `src/high.rt`.
- Raises the limit of the stack check by 64 bytes, because such a call takes 8 bytes of the stack.

What it writes itself are headers, addresses, these shorter forms, that `lea`, and the calls, jumps, returns and traps that join
the pieces. There is no hand-written machine code in the program.

`often.txt` says what runs often, which keeps its instructions, and what else runs in a small job. That is not moved into
pieces, because reading more of the program would take longer than running it, but gets the shorter forms. `often.py` makes the list
by running the examples and the scripts in `jobs/`. A feature that computes for long needs a script there, or it may
get much slower: `test_jobs.py` checks that. Make the list again after larger changes and before a release.

`test_strip.py` follows the program before and after, instruction by instruction, from every place where it is entered.
