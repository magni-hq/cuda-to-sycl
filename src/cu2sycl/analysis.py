"""Project-wide semantic analysis.

Computes, for every device function, the *implicit parameters* it needs in
SYCL (the nd_item, hoisted ``__shared__`` arrays, the dynamic shared-memory
buffer, device symbols), propagated transitively through the device call
graph, and the ND-range dimensionality of every kernel.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import re

from . import fnptr
from .diagnostics import Diagnostics
from .kernel_ptrs import CFG as STUB_CFG, SUFFIX as STUB_SUFFIX
from .parse import Function, GlobalVar, Launch, SharedDecl, Unit
from .source import SourceFile
from .tables import ATOMICS, COMPONENT, CUB_BLOCK_CLASSES, FENCES, INDEX_BUILTINS, LEGACY_SHUFFLES, SHUFFLES

WARP_FUNCS = set(SHUFFLES) | set(LEGACY_SHUFFLES) | {
    "__ballot_sync", "__any_sync", "__all_sync", "__ballot", "__any", "__all", "__syncwarp",
    "__activemask", "__reduce_add_sync", "__reduce_min_sync", "__reduce_max_sync",
    "__reduce_and_sync", "__reduce_or_sync", "__reduce_xor_sync", "__match_any_sync",
    "__match_all_sync"}
GROUP_FUNCS = {"__syncthreads", "__syncthreads_count", "__syncthreads_and", "__syncthreads_or",
               "__barrier_sync"}
CG_FUNCS = {"this_thread_block", "tiled_partition", "thread_block", "thread_block_tile",
            "coalesced_threads", "this_grid", "grid_group"}


@dataclass
class Options:
    index_type: str = "faithful"     # 'faithful' (unsigned int, CUDA wraparound) | 'native' (size_t)
    warp: str = "faithful"           # 'faithful' (CUDA-exact shuffles) | 'fast' (raw SYCL)
    shared: str = "group-local"      # 'group-local' (static work-group memory) | 'accessor' (local_accessor, portable)
    peephole: bool = True            # global-id / global-range idiom recognition
    nd1: bool = True                 # infer 1-D/2-D nd_ranges when possible
    sg_size: int = 32
    comments: bool = True            # emit cu2sycl review comments inline
    eventless: bool = True           # launches/async copies via cu2sycl::launch etc. (no sycl::event)
    unroll: bool = True              # '#pragma unroll' on constant loops over per-thread arrays (nvcc-like)
    ldg: bool = True                 # kernel 'const T* __restrict__' reads via the read-only cache (nvcc-like)
    inline: bool = True              # always_inline for non-recursive __device__ functions (nvcc-like)
    fmad: bool = True                # FMA contraction like nvcc --fmad=true
    cuda_arch: int = 800             # __CUDA_ARCH__ of device code (see translate.arch_prologue)
    fast_math: bool = False          # nvcc -use_fast_math: expf/powf/... -> fast intrinsics
    # opt-in narrower warps (warpwidth.py): sub-group size for warp-size-generic kernels,
    # the project symbols that name the warp size, and the kernels planned for it
    narrow_width: int | None = None
    warp_size_symbols: tuple[str, ...] = ()
    narrow_kernels: frozenset[str] = frozenset()


@dataclass
class Implicit:
    kind: str                      # 'item' | 'smem' | 'dyn' | 'sym'
    key: str                       # unique key
    shared: SharedDecl | None = None
    sym: GlobalVar | None = None
    # variable-template symbol 'v<A, B>': the argument texts as written in
    # `owner`, the device function that names it; `pname` is the parameter
    # name carrying it (unique per instantiation)
    targs: list[str] | None = None
    owner: str | None = None
    pname: str | None = None

    def param_name(self, fn_qual: str) -> str:
        if self.kind == "item":
            return "item"
        if self.kind == "dyn":
            return "dyn_smem"
        if self.kind == "sym":
            return self.pname or self.sym.name
        sd = self.shared
        if sd.owner.qualname == fn_qual:
            return sd.name
        # qualified owner name keeps same-named members of different classes apart
        return f"{_ident(sd.owner.qualname.replace('::', '_'))}_{sd.name}"


@lru_cache(maxsize=None)
def resolved(p: Path) -> Path:
    """Path.resolve() is a filesystem call; include matching asks for the same
    paths once per (file, include) pair, which is quadratic on big projects."""
    return p.resolve()


_NOT_TYPES = {"return", "case", "else", "goto", "throw", "new", "delete", "sizeof", "co_return", "do"}


def global_scope(f: SourceFile, p: int) -> bool:
    """Is the identifier at p qualified with a bare '::' ('::helper(...)')?"""
    return f.t(p - 1) == "::" and not f.is_ident(p - 2) and f.t(p - 2) not in (">", ">>")


WMMA_FUNCS = {"load_matrix_sync", "store_matrix_sync", "mma_sync", "fill_fragment", "bmma_sync"}


def qualifier(f: SourceFile, p: int) -> str | None:
    """Name of the scope qualifying the identifier at p ('ns' in 'ns::f',
    'Cls' in 'Cls<A, B<C>>::f'), or None when p is not qualified."""
    if f.t(p - 1) != "::":
        return None
    q = p - 2
    if f.t(q) in (">", ">>"):
        depth = 0
        while q >= 0:
            s = f.t(q)
            if s in (">", ">>"):
                depth += len(s)
            elif s == "<":
                depth -= 1
                if depth == 0:
                    break
            elif s in (";", "{", "}"):
                return None
            q -= 1
        q -= 1
    return f.t(q) if q >= 0 and f.is_ident(q) else None


def ns_chain(f: SourceFile, p: int) -> tuple[int, str] | None:
    """A plain namespace qualification of the identifier at p ('cfg::c_n',
    'a::b::x'): (index of its first token, 'a::b::'), or None (unqualified,
    '::x', 'T::x', 'C<A>::x')."""
    q, parts = p, []
    while f.t(q - 1) == "::" and f.is_ident(q - 2):
        parts.insert(0, f.t(q - 2))
        q -= 2
    if not parts or f.t(q - 1) in ("::", ".", "->"):
        return None
    return q, "".join(x + "::" for x in parts)


def ns_symbol(globals_: dict, f: SourceFile, p: int):
    """The device symbol named at p through its namespace ('cfg::c_n' with
    'namespace cfg { __constant__ int c_n; }'), or None."""
    g = globals_.get(f.t(p))
    if g is None or not g.qual or f.t(p + 1) == "(" or g.is_const_value:
        return None
    ch = ns_chain(f, p)
    return g if ch is not None and g.qual.endswith(ch[1]) else None


def g_tparams(g) -> bool:
    return bool(g is not None and g.tparams)


def _ident(s: str) -> str:
    return re.sub(r"\W", "_", s)


def _split_targs(text: str) -> list[str]:
    """Split a template argument list at top-level commas."""
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return [x for x in out if x.strip()]


@dataclass
class FnFacts:
    fn: Function
    dims_used: int = 0
    uses_item: bool = False
    uses_nd: bool = False      # uses the item for more than its sub-group (indices, barriers, ...)
    uses_sg: bool = False
    calls: set[str] = field(default_factory=set)
    shared: list[SharedDecl] = field(default_factory=list)
    syms: set[str] = field(default_factory=set)
    dyn: bool = False


class Project:
    def __init__(self, units: list[Unit], opts: Options, diags: Diagnostics):
        self.units = units
        self.opts = opts
        self.diags = diags
        self.user_macros: set[str] = set()
        self.device_allocs: set[str] = set()
        self.device_setters: set[str] = {"cudaSetDevice"}   # functions that may switch devices
        self.ref_params: dict[str, set[int]] = {}
        self.ref_plain: set[tuple[str, int]] = set()   # staged params whose struct has no arrays
        self.device_copyable: set[str] = set()
        self.int_consts: dict[str, int] = {}
        self.const_macros: set[str] = set()      # object-like macros for constant expressions
        self.index_macros: dict[str, int] = {}   # macros reaching threadIdx etc. -> dimensions used
        self.macro_syms: dict[str, set[str]] = {}  # macros naming device symbols -> those symbols
        self.uses_streams = True
        self.funcs: dict[str, list[Function]] = {}
        self.globals: dict[str, GlobalVar] = {}
        self.launches: list[Launch] = []
        self.shared: list[SharedDecl] = []
        for u in units:
            for fn in u.functions:
                self.funcs.setdefault(fn.name, []).append(fn)
            for g in u.globals:
                if g.name not in self.globals or not g.is_extern:
                    self.globals[g.name] = g
            self.launches += u.launches
            self.shared += u.shared
        self.device_names = {n for n, fs in self.funcs.items() if any(f.is_device_code for f in fs)}
        # device constructors: 'S::S' member functions named after their class
        # 'typedef Cls<...> Alias;' / 'using Alias = Cls<...>;'
        self.type_alias: dict[str, str] = {}
        for u in units:
            t = u.file.text
            for m in re.finditer(r"\btypedef\s+(?:typename\s+)?([A-Za-z_]\w*)\s*<[^;{}]*>\s+([A-Za-z_]\w*)\s*;", t):
                self.type_alias[m.group(2)] = m.group(1)
            for m in re.finditer(r"\busing\s+([A-Za-z_]\w*)\s*=\s*(?:typename\s+)?([A-Za-z_]\w*)\s*[<;]", t):
                self.type_alias[m.group(1)] = m.group(2)
        self.ctor_names = {n for n in self.device_names
                           if any(f.in_class and f.qualname.endswith(f"{n}::{n}") for f in self.funcs[n])}
        # aliases of CUB block collectives ('using BlockScanT = cub::BlockScan<T, 256>;')
        cub_rx = "|".join(sorted(CUB_BLOCK_CLASSES))
        self.cub_aliases: set[str] = set()
        self.cub_files: set[SourceFile] = set()   # files with 'using namespace cub;'
        # namespace aliases of cub ('namespace my_cub = cub;' in portability layers)
        self.cub_ns: set[str] = {"cub"}
        for u in units:
            for m in re.finditer(r"\bnamespace\s+([A-Za-z_]\w*)\s*=\s*(?:::)?cub\s*;", u.file.text):
                self.cub_ns.add(m.group(1))
        ns_rx = "|".join(sorted(self.cub_ns))
        for u in units:
            t = u.file.text
            ns = re.search(rf"\busing\s+namespace\s+(?:::)?(?:{ns_rx})\s*;", t) is not None
            if ns:
                self.cub_files.add(u.file)
            q = rf"(?:(?:::)?(?:{ns_rx})::)" + ("?" if ns else "")
            for m in re.finditer(rf"\busing\s+([A-Za-z_]\w*)\s*=\s*(?:typename\s+)?{q}(?:{cub_rx})\s*<", t):
                self.cub_aliases.add(m.group(1))
            for m in re.finditer(rf"\btypedef\s+(?:typename\s+)?{q}(?:{cub_rx})\s*<[^;{{}}]*>\s+([A-Za-z_]\w*)\s*;", t):
                self.cub_aliases.add(m.group(1))
        # aliases of a member alias: 'using SortT = typename Pick<..>::Type;' where Type is one
        member_rx = re.compile(r"\busing\s+([A-Za-z_]\w*)\s*=\s*(?:typename\s+)?[^;{}]*?::\s*([A-Za-z_]\w*)\s*;")
        grew = True
        while grew:
            grew = False
            for u in units:
                for m in member_rx.finditer(u.file.text):
                    if m.group(2) in self.cub_aliases and m.group(1) not in self.cub_aliases:
                        self.cub_aliases.add(m.group(1))
                        grew = True
        self.kernel_names = {n for n, fs in self.funcs.items() if any(f.is_kernel for f in fs)}
        self.facts: dict[str, FnFacts] = {}
        self.implicits: dict[str, list[Implicit]] = {}
        self.op_item: set[str] = set()   # functions that query the item themselves (no item parameter)
        self.self_nd: set[str] = set()   # those of op_item that need the whole nd_item (not just the sub-group)
        self.dims: dict[str, int] = {}          # function name -> nd_item dimensionality
        self.sg_required: dict[str, bool] = {}  # function name -> needs sub-group size 32
        self.hoisted: set[str] = set()          # SharedDecl keys hoisted to local_accessor
        self.linear: set[str] = set()           # functions using cu2sycl::warp_item<D>
        self.dim3_names: dict[SourceFile, set[str]] = {}

    def is_cub_block(self, f: SourceFile, p: int) -> bool:
        """Does the identifier at p name a CUB block collective ('cub::BlockScan',
        an alias of one, or 'BlockScan' under 'using namespace cub')?"""
        s, prev = f.t(p), f.t(p - 1)
        if s in self.cub_aliases and prev not in (".", "->", "::"):
            return True                    # also 'using BlockReduce = cub::BlockReduce<..>' (same name)
        if s in self.cub_aliases and prev == "::" and f.t(p - 2) not in self.cub_ns and \
                (f.is_ident(p - 2) or f.t(p - 2) == ">") and f.t(p + 1) != "::":
            # member alias of a traits class: 'typename Traits::BlockLoadT(ts).Load(..)'
            # (callers only act on a following '(' / declarator, not on '::TempStorage')
            return True
        if s in CUB_BLOCK_CLASSES:
            if prev == "::":
                return f.t(p - 2) in self.cub_ns
            return prev not in (".", "->") and f in self.cub_files and s not in self.funcs
        return s in self.cub_aliases and prev not in (".", "->", "::")

    # ------------------------------------------------------------------
    def run(self) -> None:
        for name in self.device_names:
            for fn in self.funcs[name]:
                if fn.body and fn.is_device_code:
                    self._facts(fn)
        fnptr.link(self)
        self._decide_hoisting()
        self._propagate()
        self._dimensions()
        fnptr.check(self)

    # ------------------------------------------------------------------
    def _facts(self, fn: Function) -> None:
        f = fn.file
        ff = self.facts.get(fn.name)
        if ff is None:
            ff = self.facts[fn.name] = FnFacts(fn)
        lb, rb = fn.body
        locals_ = set(fn.param_names())
        params = set(locals_)
        lambdas = self.local_callables(fn)
        # locals that shadow a same-named global elsewhere in the project
        # ('float a = ...;' vs some other file's '__device__ const float a')
        for p in range(lb + 1, rb):
            if f.is_ident(p) and f.t(p) in self.globals and f.t(p + 1) in ("=", ";", ",", "[", "{") and \
                    f.is_ident(p - 1) and f.t(p - 1) not in ("return", "case", "else", "do", "goto", "throw"):
                locals_.add(f.t(p))
        # index builtins in default arguments ('const uint32_t tx = threadIdx.x')
        # are read at the call site, in the caller's work-item: the function
        # joins the item-taking call graph so it learns the launch's dimensions
        for p in range(fn.lparen + 1, fn.rparen):
            if f.t(p) in INDEX_BUILTINS and f.t(p - 1) not in (".", "->", "::"):
                ff.uses_item = ff.uses_nd = True
                if f.t(p + 1) == "." and f.t(p + 2) in COMPONENT:
                    ff.dims_used = max(ff.dims_used, COMPONENT[f.t(p + 2)] + 1)
        init = fn.init_list()
        for p in [*range(*init), *range(lb + 1, rb)] if init else range(lb + 1, rb):
            s = f.t(p)
            if not f.is_ident(p):
                continue
            prev = f.t(p - 1)
            if s in CG_FUNCS and prev == "::":
                if s in ("this_thread_block", "tiled_partition", "this_grid", "coalesced_threads"):
                    ff.uses_item = ff.uses_nd = True
                if s in ("tiled_partition", "thread_block_tile", "coalesced_threads"):
                    ff.uses_sg = True
                continue
            if s in WMMA_FUNCS and f.t(p + 1) == "(" and (prev != "::" or qualifier(f, p) == "wmma") \
                    and s not in self.device_names:
                ff.uses_sg = True                     # wmma fragments live on the warp-sized sub-group
                continue
            if self.is_cub_block(f, p):
                ff.uses_item = ff.uses_nd = True      # CUB collectives take the item
                continue
            if prev == "::" and (f.t(p + 1) == "(" or f.t(p + 1) == "<" and f.t(f.skip_angles(p + 1)) == "(") \
                    and s in self.device_names and qualifier(f, p) and \
                    any(d.qualname.endswith(f"{qualifier(f, p)}::{s}") for d in self.funcs.get(s, [])):
                ff.calls.add(s)                       # 'ns::helper(...)'
                continue
            if prev == "::" and global_scope(f, p) and f.t(p + 1) == "(" and s in self.device_names:
                ff.calls.add(s)                       # '::helper(...)'
                continue
            # (with explicit template arguments: 'obj.template f<A>(...)', 'obj.f<true>(...)')
            nxt = f.skip_angles(p + 1) if f.t(p + 1) == "<" and prev in (".", "->", "::") else p + 1
            if prev in (".", "->", "::") and f.t(nxt) == "(" and self.member_call(s, prev):
                ff.calls.add(s)                       # 'obj.member(...)', 'Alias::member(...)'
                continue
            if prev == "::" and not g_tparams(self.globals.get(s)) and ns_symbol(self.globals, f, p) is not None:
                ff.syms.add(s)                        # 'cfg::c_n': a symbol of namespace cfg
                continue
            if prev in (".", "->", "::"):
                continue
            if s in self.macro_syms and s not in locals_:
                ff.syms |= self.macro_syms[s] - locals_     # a macro that names a device symbol
            if s in INDEX_BUILTINS and f.t(p + 1) == "." and f.t(p + 2) in COMPONENT:
                ff.uses_item = ff.uses_nd = True
                ff.dims_used = max(ff.dims_used, COMPONENT[f.t(p + 2)] + 1)
            elif s in INDEX_BUILTINS and f.t(p + 1) != "." and s not in locals_:
                ff.uses_item = ff.uses_nd = True      # 'dim3 t = threadIdx'
            elif s in self.index_macros:
                # 'IDX(i)' -> 'base + lane' -> 'threadIdx.x': thread indices a macro level down
                ff.uses_item = True
                ff.dims_used = 3       # macro bodies are translated for a 3-D nd_item
            elif s in GROUP_FUNCS:
                ff.uses_item = ff.uses_nd = True
            elif s in CG_FUNCS:
                ff.uses_item = ff.uses_nd = True
                if s in ("tiled_partition", "thread_block_tile", "coalesced_threads"):
                    ff.uses_sg = True
            elif s in WARP_FUNCS or s == "warpSize":
                if s != "warpSize":
                    ff.uses_item = True
                ff.uses_sg = True
            elif s in self.device_names and s != fn.name and (f.t(p + 1) == "(" or f.t(p + 1) == "<") and                     s not in lambdas:
                if f.t(p + 1) == "<" and f.t(f.skip_angles(p + 1)) in fnptr.VALUE_END:
                    continue                          # 'f<T>' as a value (function pointer), not a call
                ff.calls.add(s)
            elif s in self.ctor_names and s != fn.name and f.is_ident(p + 1) and f.t(p + 2) in ("(", "{", ";"):
                ff.calls.add(s)                       # 'Local l(p);' constructs a device class
            elif s in self.type_alias and self.type_alias[s] in self.ctor_names and (
                    f.t(p + 1) == "(" or f.is_ident(p + 1) and f.t(p + 2) in ("(", "{", ";")):
                ff.calls.add(self.type_alias[s])      # 'Alias(storage)' / 'Alias a(storage);' 
            elif s in params and f.t(p + 1) == "(" and "operator()" in self.device_names:
                ff.calls.add("operator()")            # functor parameter 'op(x)' 
            elif s in self.globals and s not in locals_ and f.t(p + 1) != "(" and not self.globals[s].is_const_value:
                if self._under_own_condition(self.globals[s], f, p):
                    continue                          # see _under_own_condition
                if self.globals[s].tparams and f.t(p + 1) == "<":
                    end = f.skip_angles(p + 1)       # 'v<T>': one implicit per instantiation
                    ff.syms.add(f"{s}<{f.compact(p + 2, end - 1)}>")
                else:
                    ff.syms.add(s)
            elif s == fn.name and f.t(p + 1) == "(":
                ff.calls.add(s)  # recursion – harmless
        for sd in self.shared:
            if sd.owner is fn:
                if sd.is_extern:
                    ff.dyn = True
                else:
                    ff.shared.append(sd)

    def _decide_hoisting(self) -> None:
        launch_files: dict[str, set[SourceFile]] = {}
        explicit: dict[str, bool] = {}
        for ln in self.launches:
            launch_files.setdefault(ln.callee, set()).add(ln.file)
            explicit[ln.callee] = explicit.get(ln.callee, True) and ln.targs is not None
        # reverse call graph: which kernels reach each device function
        reach = self._kernels_reaching()
        seen_names: dict[tuple[int, str], int] = {}
        for sd in self.shared:
            k = (id(sd.owner), sd.name)
            seen_names[k] = seen_names.get(k, 0) + 1
        for sd in self.shared:
            if sd.is_extern:
                continue
            owner = sd.owner
            ok = self.opts.shared == "accessor"
            dup = seen_names[(id(owner), sd.name)] > 1
            tnames = {tp.name for tp in owner.tparams}
            dep = bool(tnames) and _mentions(sd.type_text + " " + " ".join(sd.dims), tnames)
            if dep and (not owner.is_kernel or not explicit.get(owner.name, False)):
                ok = False
            for k in reach.get(owner.name, set()):
                files = launch_files.get(k, set())
                kdefs = [d for d in self.funcs.get(k, []) if d.body]
                kfile = kdefs[0].file if kdefs else None
                if any(fl is not kfile and kfile not in self.includes_of(fl) for fl in files):
                    ok = False  # launched from another translation unit
            if any(d.file is not owner.file for d in self.funcs.get(owner.name, []) if d.body is None) \
                    and not owner.is_kernel:
                pass
            local_dep = _local_type_names(owner, sd)
            if sd.class_def is not None:
                local_dep = local_dep | {sd.type_text}   # the type is defined by the declaration
            if owner.in_class and not local_dep:
                local_dep = {"<class member>"}     # member typedefs are not visible at the launch
            if local_dep:
                ok = False
            if dup:
                ok = False
            if ok:
                self.hoisted.add(sd.key)
            else:
                if self.opts.shared == "accessor":
                    why = ("another __shared__ variable in the same function has the same name" if dup else
                           ("it is declared in a member function" if "<class member>" in local_dep else
                            f"its type or size uses '{sorted(local_dep)[0]}', declared inside the function")
                           if local_dep else
                           "its size depends on template parameters that are not explicit at every launch"
                           if dep else "its kernel is launched from another translation unit")
                    self.diags.note(owner.file, sd.stmt[0], "SHM-GROUPLOCAL",
                                    f"__shared__ '{sd.name}' allocated with group_local_memory because {why}")
                # needs the group -> item
                self.facts[owner.name].uses_item = self.facts[owner.name].uses_nd = True

    def unit_paths(self) -> dict[Path, SourceFile]:
        """Resolved path -> project file."""
        if "_unit_paths" not in self.__dict__:
            self.__dict__["_unit_paths"] = {resolved(u.file.path): u.file for u in self.units}
        return self.__dict__["_unit_paths"]

    def includes_of(self, f: SourceFile) -> set[SourceFile]:
        """Project files transitively #included by f: quoted includes relative
        to the including file, else (found through an -I directory: 'vec.cuh'
        in include/ from src/main.cu, '<params.cuh>') the one project file
        whose path ends with the included path."""
        cache = self.__dict__.setdefault("_inc_cache", {})
        if f in cache:
            return cache[f]
        by_path = self.unit_paths()
        if "_by_name" not in self.__dict__:
            by_name: dict[str, list] = {}
            for p, sf in by_path.items():
                by_name.setdefault(p.name, []).append((p.as_posix(), sf))
            self.__dict__["_by_name"] = by_name
        by_name = self.__dict__["_by_name"]
        direct = self.__dict__.setdefault("_inc_direct", {})

        def edges(cur: SourceFile) -> list[SourceFile]:
            # the project files cur includes directly (scanned once per file)
            e = direct.get(cur)
            if e is None:
                e = []
                for m in re.finditer(r'^[ \t]*#[ \t]*include[ \t]*(?:"([^"]+)"|<([^>]+\.cuh)>)', cur.text, re.M):
                    inc = m.group(1) or m.group(2)
                    g = by_path.get(resolved(cur.path.parent / inc)) if m.group(1) else None
                    if g is None:
                        tail = "/" + inc.replace("\\", "/").lstrip("./")
                        hits = [sf for p, sf in by_name.get(tail.rsplit("/", 1)[-1], []) if p.endswith(tail)]
                        g = hits[0] if len(hits) == 1 else None
                    if g is not None:
                        e.append(g)
                direct[cur] = e
            return e

        out: set[SourceFile] = set()
        stack = [f]
        while stack:
            cur = stack.pop()
            for g in edges(cur):
                if g not in out:
                    out.add(g)
                    known = cache.get(g)
                    if known is not None:
                        out |= known     # g's closure is already known: no need to walk it
                    else:
                        stack.append(g)
        cache[f] = out
        return out

    def _kernels_reaching(self) -> dict[str, set[str]]:
        reach: dict[str, set[str]] = {}
        for k in self.kernel_names:
            stack = [k]
            seen = set()
            while stack:
                n = stack.pop()
                if n in seen:
                    continue
                seen.add(n)
                reach.setdefault(n, set()).add(k)
                ff = self.facts.get(n)
                if ff:
                    stack.extend(ff.calls)
        return reach

    def _propagate(self) -> None:
        own: dict[str, list[Implicit]] = {}
        # parameter names for variable-template instantiations: the plain
        # name when the template is used with one argument list, else mangled
        insts: dict[str, set[str]] = {}
        for ff in self.facts.values():
            for s in ff.syms:
                if "<" in s:
                    insts.setdefault(s[:s.index("<")], set()).add(s)
        vt_pnames: dict[str, str] = {}
        for base, ss in insts.items():
            for s in ss:
                vt_pnames[s] = base if len(ss) == 1 else _ident(s.replace("<", "_").replace(">", "_"))
        for name, ff in self.facts.items():
            lst: list[Implicit] = []
            if ff.uses_item:
                lst.append(Implicit("item", "item"))
            for sd in ff.shared:
                if sd.key in self.hoisted:
                    lst.append(Implicit("smem", sd.key, shared=sd))
            if ff.dyn:
                lst.append(Implicit("dyn", "dyn"))
            for s in sorted(ff.syms):
                if "<" in s:
                    base = s[:s.index("<")]
                    args = [a.strip() for a in _split_targs(s[len(base) + 1:-1])]
                    lst.append(Implicit("sym", "sym:" + s, sym=self.globals[base], targs=args,
                                        owner=name, pname=vt_pnames[s]))
                else:
                    lst.append(Implicit("sym", "sym:" + s, sym=self.globals[s]))
            own[name] = lst
            self.sg_required[name] = ff.uses_sg
        result = {n: list(v) for n, v in own.items()}
        op_free = {n for n in own if n.startswith("operator") and self._operator_without_item_param(n)}
        hd_free = self._hd_item_free()
        changed = True
        while changed:
            changed = False
            for name, ff in self.facts.items():
                keys = {i.key for i in result[name]}
                for c in sorted(ff.calls):
                    # op_free operators and __host__ __device__ functions fetch the
                    # item / sub-group themselves (op_item), so it does not spread
                    # to their callers; their callers' kernels still need 32-wide
                    # sub-groups.  (op_free operators pass on no other implicit either.)
                    for imp in ([] if c in op_free else result.get(c, [])):
                        if imp.kind == "item" and c in hd_free:
                            continue
                        if imp.key not in keys:
                            result[name].append(imp)
                            keys.add(imp.key)
                            changed = True
                    if self.sg_required.get(c) and not self.sg_required[name]:
                        self.sg_required[name] = True
                        changed = True
        order = {"item": 0, "smem": 1, "dyn": 2, "sym": 3}
        # Operators other than operator() (conversions, operator== ...) cannot take
        # an extra parameter, and all same-spelled operators of a project share one
        # name here, so one warp-reducing functor would spread the item to every
        # functor.  Such operators (see _operator_without_item_param) get no item
        # parameter; one whose body uses warp operations queries its sub-group
        # (or, using indices, its item) itself.  The same holds for __host__
        # __device__ functions (see _hd_item_free).
        for name, lst in result.items():
            if name in op_free or name in hd_free:
                if any(i.kind == "item" for i in lst):
                    self.op_item.add(name)
                lst[:] = [i for i in lst if i.kind != "item"]
        # those that need the whole nd_item (indices, barriers, a callee taking
        # it) rather than only their sub-group
        for name in self.op_item:
            ff = self.facts[name]
            if ff.uses_nd or any(any(i.kind == "item" for i in result.get(c, [])) for c in ff.calls):
                self.self_nd.add(name)
        for name, lst in result.items():
            lst.sort(key=lambda i: (order[i.kind], i.key))
            self.implicits[name] = lst
            for fn in self.funcs.get(name, []):            # (function-pointer type nodes have none)
                if lst and fn.is_host_device:
                    what = ", ".join(sorted({i.kind for i in lst}))
                    self.diags.warn(fn.file, fn.name_p, "HD-IMPLICIT",
                                    f"__host__ __device__ function '{name}' uses device-only state "
                                    f"({what}); the host overload will not compile")

    def _hd_item_free(self) -> set[str]:
        """Names whose functions get no implicit nd_item parameter because a
        definition is __host__ __device__ (also via a qualifier macro): host
        code and unanalysed callers call it with its CUDA arguments only, and in
        large template libraries the name-based call graph would spread the
        item from one such function to every same-named one and their callers.
        The device pass obtains the item with SYCL's free-function query
        instead (translate: cu2sycl::this_nd_item).  Names reached through a
        function-pointer type keep the parameter (calls through the pointer
        pass the type's implicits), as do functions whose default arguments
        read index builtins (evaluated with the caller's item)."""
        out: set[str] = set()
        nodes = {n for n in self.facts if n not in self.funcs}     # function-pointer type nodes
        for name, ff in self.facts.items():
            defs = self.funcs.get(name, [])
            if not any(d.is_host_device for d in defs) or any(d.is_kernel for d in defs):
                continue
            if ff.calls & nodes:
                continue
            if any(d.file.t(x) in INDEX_BUILTINS for d in defs for x in range(d.lparen + 1, d.rparen)):
                continue
            out.add(name)
        return out

    # ------------------------------------------------------------------
    def launch_dims(self, ln: Launch, i: int) -> int:
        """Dimensionality class (1..3) of launch config expression i."""
        f = ln.file
        if i >= len(ln.cfg):
            return 1
        a, b = ln.cfg[i]
        toks = [f.t(p) for p in range(a, b)]
        if not toks:
            return 1
        if toks[0] in ("dim3", "cu2sycl::dim3") and len(toks) > 1 and toks[1] in ("(", "{"):
            close = f.close_of(a + 1)
            if close == b - 1:
                parts = f.split_commas(a + 2, close)
                if len(parts) == 1:
                    # 'dim3(grid)' around a dim3: the inner expression decides
                    inner = Launch(ln.file, ln.func, ln.callee, ln.callee_range, ln.targs, [parts[0]], ln.args,
                                   ln.stmt, ln.is_stmt)
                    return self.launch_dims(inner, 0)
                return max(1, len(parts))
            return 3
        if "dim3" in toks:
            return 3
        d3 = {n for n in self._dim3_names(f) if self.dim3_at(ln, n)}
        if len(toks) == 1 and toks[0] in d3:
            return self._dim3_var_dims(ln, toks[0])
        if len(toks) >= 3 and toks[-2] in (".", "->") and toks[-1] in self._dim3_members() and \
                all(f.is_ident(p) or f.t(p) in (".", "->") for p in range(a, b)):
            return 3  # 'params.block_nums': a dim3 data member
        # 'cfg.grid' / 'p->block': a dim3 field (declared in any project file)
        if b - a >= 3 and f.t(b - 2) in (".", "->") and f.is_ident(b - 1) and \
                f.t(b - 1) in self._dim3_any_names():
            return 3
        for p in range(a, b):
            if f.is_ident(p) and f.t(p) in d3 and f.t(p - 1) not in (".", "->"):
                # e.g. 'grid.x' (scalar member) or a dim3-returning call
                if f.t(p + 1) == "." and f.t(p + 2) in COMPONENT:
                    continue
                return 3
        return 1

    def _dim3_members(self) -> set[str]:
        """Names declared 'dim3 name;' inside a class body, in any file."""
        s = getattr(self, "_dim3_members_cache", None)
        if s is None:
            s = set()
            for u in self.units:
                t = u.file.text
                if "dim3" not in t:
                    continue
                for m in re.finditer(r"\b(?:struct|class)\s+\w+[^;{]*\{", t):
                    depth, i = 1, m.end()
                    while i < len(t) and depth:
                        c = t[i]
                        depth += (c == "{") - (c == "}")
                        i += 1
                    body = t[m.end():i]
                    for decl in re.findall(r"\bdim3\s+([^;]*);", body):    # 'dim3 grid, block;'
                        decl = re.sub(r"\([^)]*\)|\{[^}]*\}|=[^,]*", "", decl)
                        s |= set(re.findall(r"(?:^|,)\s*([A-Za-z_]\w*)", decl))
            self._dim3_members_cache = s
        return s

    def dim3_at(self, ln: Launch, name: str) -> bool:
        """Is `name` a dim3 at launch `ln`?  The per-file name set says some
        declaration of it is a dim3; the nearest declaration in the launching
        function decides ('const int num_blocks' in one function and
        'const dim3 num_blocks(...)' in another of the same file)."""
        f, fn = ln.file, ln.func
        if name not in self._dim3_names(f):
            return False
        if fn is None:
            return True
        start = fn.lparen
        found = None
        for q in range(start, ln.stmt[0]):
            if f.t(q) != name or f.t(q + 1) not in ("(", "{", "=", ";", ",", ")"):
                continue
            r = q - 1
            while f.t(r) in ("*", "&", "const", "volatile"):
                r -= 1
            prev = f.t(r)
            if prev in _NOT_TYPES or not (f.is_ident(r) or prev in (">", ">>")):
                continue
            # 'auto g = dim3(..)' / 'auto g{dim3(..)}' declare a dim3 too
            found = prev == "dim3" or (prev == "auto" and f.t(q + 1) in ("=", "{") and (
                f.t(q + 2) == "dim3" or (f.t(q + 2) == "cu2sycl" and f.t(q + 4) == "dim3")
                or f.t(q + 3) in (".", "->")))
        return True if found is None else found

    def _dim3_names(self, f: SourceFile) -> set[str]:
        s = self.dim3_names.get(f)
        if s is None:
            s = set()
            members = self._dim3_members()
            for p in range(len(f.sig) - 1):
                if f.t(p) == "dim3" and f.t(p + 1) in ("const", "volatile") and f.is_ident(p + 2) and \
                        f.t(p + 2) not in ("const", "volatile", "&"):
                    s.add(f.t(p + 2))                     # 'dim3 const g(..)'
                elif f.t(p) == "dim3" and f.is_ident(p + 1):
                    q = p + 1
                    s.add(f.t(q))
                    # 'dim3 a(..), b(..);'
                    while True:
                        r = q + 1
                        if f.t(r) in ("(", "{"):
                            r = f.close_of(r) + 1
                        elif f.t(r) == "=":
                            while f.t(r) not in (",", ";", ")", "") :
                                if f.t(r) in ("(", "{", "["):
                                    r = f.close_of(r)
                                r += 1
                        if f.t(r) == "," and f.is_ident(r + 1) and f.t(r + 2) in ("(", "{", "=", ",", ";"):
                            q = r + 1
                            s.add(f.t(q))
                            continue
                        break
                # 'const dim3 &g', 'dim3 const& g', 'dim3 &&g' (references, e.g. parameters)
                elif f.t(p) == "dim3":
                    q = p + 1
                    while f.t(q) in ("const", "&", "&&"):
                        q += 1
                    if q > p + 1 and f.t(q - 1) in ("&", "&&") and f.is_ident(q):
                        s.add(f.t(q))
                # 'auto g = dim3(..)' / 'auto g{dim3(..)}'
                if f.t(p) == "auto" and f.is_ident(p + 1):
                    r = p + 2
                    if f.t(r) in ("=", "{"):
                        r += 1
                    if f.t(r) == "dim3" or (f.t(r) == "cu2sycl" and f.t(r + 1) == "::" and f.t(r + 2) == "dim3"):
                        s.add(f.t(p + 1))
                    else:
                        e = r
                        while f.is_ident(e) and f.t(e + 1) in (".", "->"):
                            e += 2
                        if e > r and f.is_ident(e) and f.t(e) in members and f.t(e + 1) in (";", "}", ","):
                            s.add(f.t(p + 1))
            self.dim3_names[f] = s
        return s

    def _dim3_any_names(self) -> set[str]:
        """Names declared as dim3 anywhere in the project (struct fields in
        headers included), for 'cfg.grid' / 'cfg->block' launch configs."""
        s = getattr(self, "_dim3_any_cache", None)
        if s is None:
            s = set()
            for u in self.units:
                s |= self._dim3_names(u.file)
            self._dim3_any_cache = s
        return s

    def _dim3_var_dims(self, ln: Launch, name: str) -> int:
        f = ln.file
        fn = ln.func
        a, b = (fn.body if fn and fn.body else (0, len(f.sig)))
        best = None
        for p in range(a, b):
            if f.t(p) == name and f.t(p - 1) in ("dim3", ","):
                if f.t(p - 1) == "," and not self._in_dim3_decl(f, p):
                    continue
                if f.t(p + 1) in ("(", "{"):
                    c = f.close_of(p + 1)
                    best = max(best or 0, len(f.split_commas(p + 2, c)))
                elif f.t(p + 1) == "=" and f.t(p + 2) == "dim3" and f.t(p + 3) in ("(", "{"):
                    c = f.close_of(p + 3)
                    best = max(best or 0, len(f.split_commas(p + 4, c)))
                elif f.t(p + 1) == "=":
                    return 3
                else:
                    best = max(best or 0, 1)
            if f.t(p) == name and f.t(p + 1) == "." and f.t(p + 2) in ("y", "z") and f.t(p + 3) in (
                    "=", "+=", "-=", "*=", "/=", "++", "--"):
                return 3
        if best is None:
            return 3  # parameter or unknown origin
        return best

    @staticmethod
    def _in_dim3_decl(f: SourceFile, p: int) -> bool:
        q = p - 1
        while q > 0 and f.t(q) not in (";", "{", "}"):
            if f.t(q) == "dim3":
                return True
            if f.t(q) in (")", "]", "}") and q in f.match:
                q = f.match[q]
            q -= 1
        return False

    def block_is_1d(self, ln: Launch) -> bool:
        """Is the launch's block provably 1-D: a scalar, `dim3(x)` / `dim3(x, 1, 1)`,
        or a local dim3 whose every declaration has literal 1s after x and
        that is never reassigned?"""
        if len(ln.cfg) < 2:
            return False
        f = ln.file
        a, b = ln.cfg[1]
        d3 = self._dim3_names(f)
        # a scalar block: no name that is declared a dim3 anywhere in the file
        # (launch_dims() calls an undeclared or parameter dim3 1-D, which only
        # means "needs no more than the grid")
        if self.launch_dims(ln, 1) == 1 and not any(
                f.is_ident(p) and f.t(p) in d3 and f.t(p - 1) not in (".", "->") and
                not (f.t(p + 1) == "." and f.t(p + 2) == "x") for p in range(a, b)):
            return True

        def ones_after_x(p: int) -> bool:  # p: '(' / '{' of a dim3 constructor
            c = f.close_of(p)
            args = f.split_commas(p + 1, c)
            return bool(args) and all(f.text_of(x, y).strip() == "1" for x, y in args[1:])

        if f.t(a) in ("dim3", "cu2sycl::dim3") and f.t(a + 1) in ("(", "{") and f.close_of(a + 1) == b - 1:
            return ones_after_x(a + 1)
        if b - a != 1 or not self.dim3_at(ln, f.t(a)):
            return False
        name, fn = f.t(a), ln.func
        lo, hi = (fn.body if fn and fn.body else (0, len(f.sig)))
        found = False
        for p in range(lo, hi):
            if f.t(p) != name or f.t(p - 1) in (".", "->"):
                continue
            if f.t(p - 1) in ("dim3", ",") and f.t(p + 1) in ("(", "{"):
                if f.t(p - 1) == "," and not self._in_dim3_decl(f, p):
                    continue
                if not ones_after_x(p + 1):
                    return False
                found = True
            elif f.t(p + 1) in ("=", "+=", "-=", "*=", "/=") or (
                    f.t(p + 1) == "." and f.t(p + 2) in ("y", "z")):
                return False
        return found

    def _dimensions(self) -> None:
        # kernel launch requirements
        launch_need: dict[str, int] = {}
        block1: dict[str, bool] = {}  # every launch of the kernel has a 1-D block
        for ln in self.launches:
            if ln.func is not None and ln.func.name.endswith(STUB_SUFFIX) and len(ln.cfg) > 2 and \
                    ln.file.t(ln.cfg[2][0]) == STUB_CFG:
                continue    # a kernel's host launch stub forwards whatever configuration it is given
            d = max(self.launch_dims(ln, 0), self.launch_dims(ln, 1))
            launch_need[ln.callee] = max(launch_need.get(ln.callee, 1), d)
            block1[ln.callee] = block1.get(ln.callee, True) and self.block_is_1d(ln)
        # usage requirement, transitive
        usage: dict[str, int] = {}
        for name, ff in self.facts.items():
            usage[name] = ff.dims_used
        # union-find over functions linked by item-passing calls
        parent = {n: n for n in self.facts}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def takes_item(n: str) -> bool:
            return any(i.kind == "item" for i in self.implicits.get(n, []))

        for name, ff in self.facts.items():
            if not takes_item(name) and name not in self.self_nd:
                continue
            for c in ff.calls:
                if c in parent and takes_item(c):
                    parent[find(name)] = find(c)
        # A function querying its nd_item itself (Project.self_nd) must name the
        # dimensionality of every kernel it runs in (SYCL requires
        # get_nd_item<D> to match the kernel): it joins the component of each
        # kernel reaching it, which gives those kernels one common dimensionality.
        if self.self_nd:
            reach = self._kernels_reaching()
            for name in self.self_nd:
                for k in reach.get(name, ()):
                    if k in parent and name in parent:
                        parent[find(name)] = find(k)
        comp: dict[str, int] = {}
        for name in self.facts:
            r = find(name)
            need = max(usage.get(name, 0), launch_need.get(name, 1 if name in self.kernel_names else 0))
            comp[r] = max(comp.get(r, 1), need)
        comp_sg: dict[str, bool] = {}
        # a component may keep a plain nd_item<N> with warp ops only if all its
        # kernels are launched (and only launched) with 1-D blocks: sub-groups
        # are then slices of the x dimension, exactly CUDA's warps
        comp_b1: dict[str, bool] = {}
        for name in self.facts:
            r = find(name)
            comp_sg[r] = comp_sg.get(r, False) or bool(self.sg_required.get(name))
            if name in self.kernel_names:
                comp_b1[r] = comp_b1.get(r, True) and block1.get(name, False)
        for name in self.facts:
            d = comp[find(name)]
            if not self.opts.nd1:
                d = 3
            self.dims[name] = max(1, min(3, d))
            # warp ops + multi-dimensional blocks: launch 1-D, rebuild N-D ids
            if self.dims[name] > 1 and comp_sg[find(name)] and not comp_b1.get(find(name), False) and \
                    any(i.kind == "item" for i in self.implicits.get(name, [])):
                self.linear.add(name)
        for name in sorted(self.self_nd):
            r = find(name)
            if self.dims.get(name, 1) > 1 and comp_sg[r] and not comp_b1.get(r, False):
                # its kernels run with each block flattened into the last
                # dimension (warp_item rebuilds the N-D thread ids from launch
                # ranges a free query cannot see): the item it queries has
                # CUDA's grid but a flattened block
                for fn in self.funcs.get(name, [])[:1]:
                    self.diags.warn(fn.file, fn.name_p, "HD-ITEM-LINEAR",
                                    f"'{name}' queries its nd_item itself, but a kernel reaching it uses warp "
                                    "operations with a multi-dimensional block and is launched with the block "
                                    "flattened: there threadIdx.x is the linear thread index and threadIdx.y/.z "
                                    "are 0 (blockIdx and gridDim are CUDA's)")
        # kernels without device facts (empty bodies etc.)
        for k in self.kernel_names:
            self.dims.setdefault(k, 3 if not self.opts.nd1 else max(1, launch_need.get(k, 1)))

    # ------------------------------------------------------------------
    def _operator_without_item_param(self, name: str) -> bool:
        """Operators that get no implicit item parameter: every non-call
        operator, and operator() when no definition uses thread / block indices
        or barriers (warp operations only need the sub-group, which a free
        query provides without knowing the kernel's dimensionality)."""
        if name != "operator()":
            return True
        idx = {"threadIdx", "blockIdx", "blockDim", "gridDim", "__syncthreads", "__syncthreads_count",
               "__syncthreads_and", "__syncthreads_or", "this_thread_block", "this_grid"}
        for fn in self.funcs.get(name, []):
            if fn.body and fn.is_device_code:
                f = fn.file
                if any(f.t(x) in idx for x in range(fn.body[0], fn.body[1])):
                    return False
        return True

    def implicit_of(self, name: str) -> list[Implicit]:
        lst = self.implicits.get(name, [])
        tu = self.__dict__.get("_tu_files")
        if tu is None or not any(i.kind == "sym" for i in lst):
            return lst
        return [i for i in lst if i.kind != "sym" or self._sym_in_tu(name, i.key, i.sym.name, set())]

    def set_translation_unit(self, f: SourceFile | None) -> None:
        """Scope implicit_of to the translation units f takes part in (f, what it
        includes, what includes it).  Facts are keyed by function name across the
        project, so a same-named kernel of another program in the directory
        ('cuda_compute_flux' in euler3d.cu and pre_euler3d.cu) would otherwise
        pass that program's __constant__ symbols."""
        if f is None:
            self.__dict__.pop("_tu_files", None)
            return
        roots = {f} | {u.file for u in self.units if f in self.includes_of(u.file)}
        tu: set[SourceFile] = set()
        for r in roots:
            tu |= {r} | self.includes_of(r)
        self._tu_files = tu
        self.__dict__["_tu_cache"] = {}

    def _sym_in_tu(self, name: str, key: str, gname: str, seen: set[str]) -> bool:
        """Whether function `name`, as this translation unit defines or calls it,
        needs symbol `gname`: the unit declares it, or a callee the unit does not
        define (one compiled elsewhere, -rdc) needs it."""
        tu = self._tu_files
        cache = self.__dict__["_tu_cache"]
        if (name, key) in cache:
            return cache[(name, key)]
        declared = any(g.name == gname and g.file in tu for u in self.units for g in u.globals)
        if declared:
            cache[(name, key)] = True
            return True
        seen = seen | {name}
        ff = self.facts.get(name)
        ok = False
        if ff is not None:
            for c in ff.calls:
                if c in seen or not any(i.key == key for i in self.implicits.get(c, [])):
                    continue
                defined_here = any(fn.body and fn.file in tu for fn in self.funcs.get(c, []))
                if not defined_here or self._sym_in_tu(c, key, gname, seen):
                    ok = True
                    break
        here = any(fn.body and fn.file in tu for fn in self.funcs.get(name, []))
        if not here:
            ok = True       # defined elsewhere: its own unit decides its parameters
        cache[(name, key)] = ok
        return ok

    def local_callables(self, fn: Function) -> set[str]:
        """Names of local lambdas/callables ('auto load = [=](...) {...};')
        declared in fn's body; a call 'load(...)' then means the local, not a
        same-named device function."""
        cache = self.__dict__.setdefault("_local_callables", {})
        key = id(fn)
        if key not in cache:
            f, out = fn.file, set()
            if fn.body:
                lb, rb = fn.body
                for p in range(lb + 1, rb):
                    if f.t(p) != "auto":
                        continue
                    q = p + 1
                    while f.t(q) in ("&", "&&", "*", "const"):
                        q += 1
                    if f.is_ident(q) and f.t(q + 1) == "=":
                        out.add(f.t(q))
            cache[key] = out
        return cache[key]

    _COMPILER_MACROS = frozenset({"__NVCC__", "__CUDA__", "__clang__", "__CUDACC__", "__CUDA_ARCH__",
                                  "__GNUC__", "_MSC_VER", "__HIPCC__"})

    def _under_own_condition(self, g: GlobalVar, f: SourceFile, p: int) -> bool:
        """A use of a device symbol that exists only under a feature macro
        ('#if defined(CUTLASS_ENABLE_SYNCLOG)' / 'CUTLASS_DEVICE uint32_t*
        synclog_buf;'), sitting under the same macro.  Such uses (debug logging
        compiled in on request) make no implicit symbol parameter: with the
        macro off they are not compiled, and the parameter would have to be
        threaded through every caller, including calls the analysis cannot
        rewrite (functions passed as values).  With the macro on, the device
        code names the symbol directly and the build reports it."""
        cache = self.__dict__.setdefault("_cond_cache", {})
        key = id(g)
        if key not in cache:
            dc = g.file.pp_condition(g.decl[0]) if g.decl else None
            macros = set(re.findall(r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)", dc or "")) - self._COMPILER_MACROS
            # only positive feature tests ('!defined(X)' would mean "unless X")
            if dc and any(re.search(r"!\s*\(?\s*defined\s*\(\s*" + m + r"\b", dc) for m in macros):
                macros = set()
            cache[key] = macros
        macros = cache[key]
        if not macros:
            return False
        uc = f.pp_condition(p) or ""
        if not all(re.search(r"(?<!!)(?<!!\()\s*defined\s*\(\s*" + m + r"\s*\)", uc) for m in macros):
            return False
        noted = self.__dict__.setdefault("_cond_noted", set())
        if g.name not in noted:
            noted.add(g.name)
            self.diags.note(g.file, g.decl[0], "COND-SYMBOL",
                            f"device symbol '{g.name}' exists only with {', '.join(sorted(macros))} defined; its uses "
                            "under that condition get no implicit parameter (the translation targets the build "
                            "without it)")
        return True

    def member_only(self, name: str) -> bool:
        """Every device definition of `name` is a class member function, so a
        call through an object ('t.get_i(l)') or through a type alias or
        template parameter ('tile_C::get_i(l)') can only reach one of them."""
        defs = self.funcs.get(name, [])
        return bool(defs) and name in self.device_names and \
            all(d.in_class and d.is_device_code for d in defs)

    def member_call(self, name: str, via: str) -> bool:
        """A call 'obj.name(...)' / 'p->name(...)' reaches only member
        functions, even when a free function shares the name
        ('smem.stmatrix_m8n8x4(...)' next to 'mma::stmatrix_m8n8x4(...)');
        'X::name(...)' may also name a namespace function."""
        if via in (".", "->"):
            members = [d for d in self.funcs.get(name, []) if d.in_class]
            return bool(members) and name in self.device_names and all(d.is_device_code for d in members)
        return self.member_only(name)


def _mentions(text: str, names: set[str]) -> bool:
    return any(re.search(r"\b" + re.escape(n) + r"\b", text) for n in names)


def _local_type_names(owner, sd) -> set[str]:
    """Identifiers in a __shared__ declaration's type/size that are declared
    inside its function before it (local constexprs, 'using' aliases): such
    arrays cannot be hoisted to the launch site."""
    f = owner.file
    words = set(re.findall(r"[A-Za-z_]\w*", sd.type_text + " " + " ".join(sd.dims)))
    if not words or not owner.body:
        return set()
    found = set()
    for p in range(owner.body[0] + 1, sd.stmt[0]):
        t = f.t(p)
        if t in words and (f.t(p - 1) == "using" and f.t(p + 1) == "=" or
                           f.t(p + 1) in ("=", ";", "{") and (f.is_ident(p - 1) or f.t(p - 1) in (">", "*"))
                           and f.t(p - 1) not in ("return",)):
            found.add(t)
    return found
