"""Kernel addresses: host launch stubs.

A CUDA kernel's address is an ordinary host function pointer: code stores it
in typedef'd pointer types, ``auto`` variables, tables and maps, returns it
from selector functions, casts it to ``void*`` and launches through it with
``ptr<<<g, b, smem, stream>>>(args)`` or ``cudaLaunchKernel(ptr, g, b, args,
smem, stream)``.  The translated SYCL kernel cannot play that role: it takes
extra implicit parameters (the nd_item, local memory, ...) and can only be
launched by a command-group submission.

So every kernel whose address is used gets a *host launch stub* with the
kernel's original signature (and template header), emitted next to each
declaration of the kernel, written as CUDA so that the rest of the pipeline
translates its launch like any other::

    template <int M> __global__ void k(const float *a, int n) {...}
    template <int M> void k_ptr_(const float *a, int n) {   // cu2sycl: launch stub
        (void)cu2sycl::kernel_ptr<&k_ptr_<M>>::registered;
        const cu2sycl::pending_launch_t cfg_pl_ = cu2sycl::take_pending_launch();
        const dim3 grid_pl_ = cfg_pl_.grid;
        const dim3 block_pl_ = cfg_pl_.block;
        k<M><<<grid_pl_, block_pl_, cfg_pl_.smem, cfg_pl_.stream>>>(a, n);
    }

and every use of the kernel's name as a value (not a launch callee, not a
declaration) names the stub instead: ``return k<1>;`` -> ``return
k_ptr_<1>;``.  The stub's address is a function pointer of the original type,
distinct per kernel instantiation, so typedefs, comparisons and NULL checks
keep their CUDA meaning.

A launch through a pointer (translate.py) becomes ``cu2sycl::launch_ptr(ptr,
grid, block, smem, stream, args...)``, which records the configuration in a
thread-local slot and calls the stub.  Each stub also registers, at static
initialisation, an unpacker from a ``void**`` argument array to its typed
parameters under its address, which is how ``cudaLaunchKernel`` finds it
(see runtime.hpp).
"""
from __future__ import annotations

from .diagnostics import Diagnostics
from .parse import TYPE_KEYWORDS, Function, Unit
from .source import SourceFile

SUFFIX = "_ptr_"
CFG = "cfg_pl_"            # marks the stub's own launch (see analysis._dimensions)
HEADER_SUFFIXES = (".cuh", ".h", ".hpp", ".hh", ".inl")
_NOT_DECL_PREV = {"return", "case", "goto", "new", "delete", "throw", "else", "do", "sizeof",
                  "decltype", "co_return", "co_yield", "typeid", "alignof"}
_DECL_NEXT = {"=", ";", ",", "[", "(", "{", ")", ":"}


def stub_name(kernel: str) -> str:
    return kernel + SUFFIX


def _eligible(fn: Function) -> bool:
    f = fn.file
    if not fn.is_kernel or fn.in_class or f.t(fn.name_p - 1) == "::" or f.t(fn.name_p) == "operator":
        return False
    if f.t(fn.name_p + 1) == "<":              # explicit specialization / instantiation
        return False
    if fn.decl_start != fn.spec_start and not fn.tparams:
        return False                            # 'template <>' specialization
    return True


def _param_name_pos(f: SourceFile, a: int, b: int) -> int | None:
    end = b
    for p in range(a, b):
        if f.t(p) == "=" and not f.in_brackets(p, a, b):
            end = p
            break
    for p in range(end - 1, a - 1, -1):
        if f.t(p) == "]" and p in f.match:
            continue
        if f.is_ident(p) and f.t(p) not in TYPE_KEYWORDS:
            # unnamed 'const T' / 'ns::T' / 'Foo<X>': the last identifier is (part of) the type
            if f.t(p + 1) not in ("[",) and p != end - 1:
                return None
            if f.t(p - 1) == "::" or all(f.t(x) in _QUALS_ONLY for x in range(a, p)):
                return None
            return p
    return None


_QUALS_ONLY = {"const", "volatile", "struct", "class", "union", "enum", "typename", "__restrict__",
               "__restrict", "restrict", "__grid_constant__"}


def _params(fn: Function) -> tuple[list[str], list[str], list[str]]:
    """(declaration texts with names, the same without defaults, forwarding texts)."""
    f = fn.file
    decls, nodef, fwd = [], [], []
    for i, (a, b) in enumerate(fn.param_ranges()):
        eq = next((p for p in range(a, b) if f.t(p) == "=" and not f.in_brackets(p, a, b)), b)
        pack = any(f.t(p) == "..." for p in range(a, eq))
        name_p = _param_name_pos(f, a, eq)
        if name_p is None:
            name = f"p{i}_"
            head = f.text_of(a, eq).strip() + " " + name
        else:
            name = f.t(name_p)
            head = f.text_of(a, eq).strip()
        decls.append(head + (" " + f.text_of(eq, b).strip() if eq < b else ""))
        nodef.append(head)
        fwd.append(name + ("..." if pack else ""))
    return decls, nodef, fwd


def _targs(fn: Function) -> str:
    """'<A, M>' forwarding the kernel's own template parameters ('' if none)."""
    if not fn.tparams:
        return ""
    f = fn.file
    out = []
    # innermost header: the last 'template <...>' before spec_start
    p = fn.decl_start
    hdr = None
    while p < fn.spec_start and f.t(p) == "template" and f.t(p + 1) == "<":
        end = f.skip_angles(p + 1)
        hdr = (p + 2, end - 1)
        p = end
    pieces = f.split_commas(*hdr) if hdr else []
    for tp, (x, y) in zip(fn.tparams, pieces):
        eq = next((q for q in range(x, y) if f.t(q) == "="), y)
        pack = any(f.t(q) == "..." for q in range(x, eq))
        out.append(tp.name + ("..." if pack else ""))
    return "<" + ", ".join(out) + ">"


def _decl_end(fn: Function) -> int | None:
    """Sig index of the ';' ending a prototype."""
    f = fn.file
    p = fn.rparen + 1
    while p < len(f.sig):
        s = f.t(p)
        if s in ("(", "[") and p in f.match:
            p = f.match[p] + 1
            continue
        if s == ";":
            return p
        if s in ("{", "}"):
            return None
        p += 1
    return None


def _stub(fn: Function, overloaded: bool, header: bool, define: bool) -> str:
    f = fn.file
    name = fn.name
    sname = stub_name(name)
    tmpl = f.text_of(fn.decl_start, fn.spec_start).strip()
    specs = [f.t(x) for x in range(fn.spec_start, fn.name_p)]
    storage = "static " if "static" in specs else ""
    decls, nodef, fwd = _params(fn)
    targs = _targs(fn)
    lead = (tmpl + "\n") if tmpl else ""
    inline = "inline " if (define and header and not fn.tparams and not storage) else ""
    sig = f"{lead}{storage}{inline}void {sname}({', '.join(decls)})"
    if not define:
        return f"\n{sig};  // cu2sycl: launch stub of kernel '{name}'"
    self_ = f"&{sname}{targs}"
    if overloaded:
        self_ = f"static_cast<void (*)({', '.join(nodef)})>({self_})"
    body = [
        f"    (void)cu2sycl::kernel_ptr<{self_}>::registered;",
        f"    const cu2sycl::pending_launch_t {CFG} = cu2sycl::take_pending_launch();",
        f"    const dim3 grid_pl_ = {CFG}.grid;",
        f"    const dim3 block_pl_ = {CFG}.block;",
        f"    {name}{targs}<<<grid_pl_, block_pl_, {CFG}.smem, {CFG}.stream>>>({', '.join(fwd)});",
    ]
    return (f"\n// cu2sycl: host launch stub of kernel '{name}' (its address, launchable through a pointer)\n"
            f"{sig} {{\n" + "\n".join(body) + "\n}")


def _host_locals(f: SourceFile, fn: Function) -> set[str]:
    """Parameter and local variable names of a host function (approximate)."""
    names = set(fn.param_names())
    lb, rb = fn.body
    for p in range(lb + 1, rb):
        if not f.is_ident(p) or f.t(p + 1) not in _DECL_NEXT:
            continue
        prev = f.t(p - 1)
        if (f.is_ident(p - 1) and prev not in _NOT_DECL_PREV) or prev in (">", ">>"):
            names.add(f.t(p))
        elif prev in ("*", "&", "&&") and (f.is_ident(p - 2) or f.t(p - 2) in (">", "*")) \
                and f.t(p - 2) not in _NOT_DECL_PREV:
            names.add(f.t(p))
    return names


def _is_var_decl(f: SourceFile, p: int) -> bool:
    """The identifier at p is declared there as a variable, member or parameter
    (approximate, as _host_locals)."""
    if f.t(p + 1) not in _DECL_NEXT or f.t(p + 1) == "(":
        return False
    prev = f.t(p - 1)
    if (f.is_ident(p - 1) and prev not in _NOT_DECL_PREV) or prev in (">", ">>"):
        return True
    return prev in ("*", "&", "&&") and (f.is_ident(p - 2) or f.t(p - 2) in (">", "*")) \
        and f.t(p - 2) not in _NOT_DECL_PREV


def _uses(u: Unit, kernels: set[str], name_pos: set[int], members: frozenset = frozenset()) -> list[int]:
    """Sig indices in u where a kernel name is used as a value."""
    f = u.file
    dev = sorted(fn.body for fn in u.functions if fn.body and fn.is_device_code)
    host = [fn for fn in u.functions if fn.body and not fn.is_device_code]
    locals_: dict[int, set[str]] = {}
    # a kernel name the file also declares as a variable, member or parameter
    # ('float scale;' next to a kernel 'scale'): its bare uses there may name
    # that variable (a member inside its class), so they are left alone
    shadowed = {f.t(p) for p in range(len(f.sig))
                if f.t(p) in kernels and f.is_ident(p) and p not in name_pos and _is_var_decl(f, p)}
    out = []
    for p in range(len(f.sig)):
        s = f.t(p)
        if s not in kernels or s in shadowed or not f.is_ident(p) or p in name_pos or f.t(p - 1) in (".", "->"):
            continue
        q = p
        while f.t(q - 1) == "::" and f.is_ident(q - 2):
            q -= 2
        if f.t(q - 1) in ("using", "~", "friend", "struct", "class", "enum", "typename", "goto"):
            continue
        nxt = p + 1
        if f.t(nxt) == "<":
            nxt = f.skip_angles(nxt)
        if f.t(nxt) in ("(", "<<", "::"):                # declaration, call, launch, scope
            continue
        if f.t(nxt) in ("->", ".", "[") or f.t(nxt) == "=" and f.t(nxt + 1) != "=":
            continue                                       # an object ('filter->get_radius()'), not a kernel
        if any(a <= p <= b for a, b in dev):
            continue
        enclosing = next((fn for fn in host if fn.body[0] <= p <= fn.body[1]), None)
        if enclosing is not None and s in members and (enclosing.in_class or "::" in enclosing.qualname):
            continue                       # a data member of that name ('return filter;' in RGBFilm::...)
        if enclosing is not None:
            key = enclosing.body[0]
            if key not in locals_:
                locals_[key] = _host_locals(f, enclosing)
            if s in locals_[key]:
                continue
        out.append(p)
    return out


def lower_kernel_ptrs(units: list[Unit], diags: Diagnostics) -> dict[str, str]:
    """New texts (by path) of the files that change."""
    decls: dict[str, list[Function]] = {}
    name_pos: dict[int, set[int]] = {}
    for u in units:
        for fn in u.functions:
            name_pos.setdefault(id(u.file), set()).add(fn.name_p)
            if _eligible(fn):
                decls.setdefault(fn.name, []).append(fn)
    if not decls:
        return {}
    kernels = set(decls)
    # kernel names the project also declares as variables or data members (in any file: a class's
    # members are declared in its header and used in its .cu)
    members = frozenset(u.file.t(p) for u in units for p in range(len(u.file.sig))
                        if u.file.t(p) in kernels and u.file.is_ident(p)
                        and p not in name_pos.get(id(u.file), set()) and _is_var_decl(u.file, p))
    uses = {id(u.file): _uses(u, kernels, name_pos.get(id(u.file), set()), members) for u in units}
    used = {u.file.t(p) for u in units for p in uses[id(u.file)]}
    if not used:
        return {}
    out: dict[str, str] = {}
    for u in units:
        f = u.file
        edits: list[tuple[int, int, str]] = []
        for p in uses[id(f)]:
            tk = f.tok(p)
            edits.append((tk.start, tk.end, stub_name(f.t(p))))
        for fn in u.functions:
            if fn.name not in used or fn not in decls.get(fn.name, ()):
                continue
            defs = [d for d in decls[fn.name] if d.body]
            overloaded = len(defs) > 1
            header = f.path.suffix.lower() in HEADER_SUFFIXES
            if fn.body:
                at = f.tok(fn.body[1]).end
                edits.append((at, at, _stub(fn, overloaded, header, True)))
            else:
                e = _decl_end(fn)
                if e is None:
                    continue
                at = f.tok(e).end
                edits.append((at, at, _stub(fn, overloaded, header, False)))
        if not edits:
            continue
        text = f.text
        for a, b, r in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
            text = text[:a] + r + text[b:]
        out[str(f.path)] = text
    for name in sorted(used):
        fn = decls[name][0]
        diags.note(fn.file, fn.name_p, "KERNEL-PTR",
                   f"the address of kernel '{name}' is used: it names the host launch stub '{stub_name(name)}'")
    return out
