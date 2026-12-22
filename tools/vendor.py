"""Vendor the rslab library into another repository.

    python tools/vendor.py <dest> [--rev REV]

Writes the library at commit REV (default HEAD) to <dest> (typically
`vendor/rslab` of the consuming repository): the tracked sources of `src/`
without `src/bin`, the four ordering crates without their tests and
examples, the license files, a manifest trimmed to the library (the
upstream features and dependencies, no benches, tests, examples or
dev-dependencies) with its own `[workspace]` so the consumer's workspace
does not build rslab's, `VENDOR.md` with the provenance, and a
`Cargo.lock` that matches the trimmed manifest: upstream's lock at REV,
pruned by cargo to the library's dependencies, so the pinned versions are
the ones tested upstream and no later cargo run in <dest> (a consumer's
`maturin sdist` runs `cargo metadata` there) rewrites it. Files of an
earlier vendoring are replaced.

A dependency upstream takes from git (`name = { git = .., rev = .. }`) is
vendored along at that revision into `crates/<name>` (its library, README
and license, no tests, examples, dev-dependencies or workspace table) and
taken by path, so the consumer builds without fetching it; so are the git
dependencies of a vendored crate, each once (a second revision of one is an
error), the vendored crates taking each other by path too. Its source is a checkout of
it next to rslab where that holds the revision, else a clone of its
repository.

A crate that upstream patches from git in `[patch.crates-io]` is vendored
along the same way and patched by path in the trimmed manifest. Where the
crate is a member of its repository's workspace, it is taken from its
directory there, with the dependencies it inherits from the workspace
spelled out. A `[patch]` applies only in the workspace that builds, so the
consumer patches the crate to the vendored copy in its own manifest.

A file the vendored sources of rslab take by `#[path]` (a test module of the
shared test code under tests/) is vendored along at REV, so that rustfmt,
which resolves every module whatever its cfg, finds it in the consumer.
"""

import argparse
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import tarfile
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
CRATES = ["rslab-ordering-core", "rslab-metis"]
LICENSES = ["LICENSE", "NOTICE", "LICENSE-THIRD-PARTY"]
DROP = ["src/bin"] + [f"crates/{c}/{d}" for c in CRATES for d in ("tests", "examples", "benches")]


def git(*args, cwd=ROOT):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True).stdout


PATH_MOD = re.compile(r'#\[path\s*=\s*"([^"]+)"\]')
GIT_DEP = re.compile(r"^(?P<name>[\w-]+)\s*=\s*\{(?P<body>[^}\n]*\bgit\s*=[^}\n]*)\}", re.M)


def git_deps(dependencies):
    """`(name, url, rev)` of every dependency taken from git."""
    out = []
    for m in GIT_DEP.finditer(dependencies):
        url = re.search(r'\bgit\s*=\s*"([^"]+)"', m["body"]).group(1)
        rev = re.search(r'\brev\s*=\s*"([^"]+)"', m["body"])
        if rev is None:
            raise SystemExit(f"vendor: the git dependency {m['name']} has no rev")
        out.append((m["name"], url, rev.group(1)))
    return out


WS_DEP = re.compile(r"^(?P<name>[\w-]+)\s*=\s*\{(?P<body>[^}\n]*\bworkspace\s*=\s*true[^}\n]*)\}", re.M)


def keys_of(table):
    """The `key = value` pairs of an inline table's body, in order."""
    pairs = [k.strip() for k in re.split(r",(?![^\[]*\])", table) if k.strip()]
    return [tuple(x.strip() for x in k.split("=", 1)) for k in pairs]


def inherited(crate, workspace):
    """`crate` with every dependency it inherits from the workspace
    (`workspace = true`) spelled out from `[workspace.dependencies]` of
    `workspace`, its own keys added and its features joined to the
    workspace's."""
    table = section(workspace, "workspace.dependencies")

    def sub(m):
        spec = re.search(rf'^{re.escape(m["name"])}\s*=\s*(.+)$', table, re.M).group(1).strip()
        keys = dict(keys_of(spec[1:-1]) if spec.startswith("{") else [("version", spec)])
        for k, v in keys_of(m["body"]):
            if k == "features" and k in keys:
                v = f"[{keys[k][1:-1].rstrip(', ')}, {v[1:-1]}]"
            if k != "workspace":
                keys[k] = v
        return f'{m["name"]} = {{ {", ".join(f"{k} = {v}" for k, v in keys.items())} }}'

    return WS_DEP.sub(sub, crate)


def by_path(dependencies, names, crates="crates"):
    """`dependencies` with the git source of each of `names` replaced by its
    vendored path under `crates`."""

    def sub(m):
        if m["name"] not in names:
            return m[0]
        keys = [k.strip() for k in re.split(r",(?![^\[]*\])", m["body"])]
        keys = [k for k in keys if k and not re.match(r"(git|rev)\s*=", k)]
        return f'{m["name"]} = {{ path = "{crates}/{m["name"]}", {", ".join(keys)} }}'

    return GIT_DEP.sub(sub, dependencies)


def vendor_git_dep(dest, name, url, rev):
    """The library of the git dependency `name` at `rev` into
    `<dest>/crates/<name>`, its own git dependencies taken from the vendored
    crates next to it; returns its short commit and those dependencies."""
    with tempfile.TemporaryDirectory() as tmp:
        src = ROOT.parent / name
        try:
            git("cat-file", "-e", f"{rev}^{{commit}}", cwd=src)
        except (subprocess.CalledProcessError, OSError):
            src = pathlib.Path(tmp) / name
            subprocess.run(["git", "clone", "--quiet", url, str(src)], check=True)
        short = git("rev-parse", "--short", f"{rev}^{{commit}}", cwd=src).decode().strip()
        top = git("ls-tree", "--name-only", rev, cwd=src).decode().split()
        member = name if f"{name}/Cargo.toml" in git("ls-tree", "-r", "--name-only", rev, name, cwd=src).decode().split() else None
        licenses = [f for f in top if f.startswith("LICENSE")]
        if member:
            keep = [f"{member}/src", f"{member}/Cargo.toml", *licenses]
            workspace = git("show", f"{rev}:Cargo.toml", cwd=src).decode()
        else:
            keep = [f for f in top if f in ("src", "Cargo.toml", "README.md")] + licenses
        tar = git("archive", "--format=tar", rev, *keep, cwd=src)
    target = dest / "crates" / name
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(target, filter="data")
    if member:
        for f in (target / member).iterdir():
            f.rename(target / f.name)
        (target / member).rmdir()
    return short, vendor_manifest(target, workspace if member else None)


def vendor_manifest(target, workspace=None):
    path = target / "Cargo.toml"
    crate = path.read_text(encoding="utf-8")
    if workspace is not None:
        crate = re.sub(r'^readme\s*=\s*"\.\./.*\n', "", inherited(crate, workspace), flags=re.M)
    # https://github.com/milanofthe/rslab/issues/292
    crate = re.sub(r"^\[(dev-dependencies|workspace)\]\n.*?(?=^\[|\Z)", "", crate, flags=re.M | re.S)
    deps = git_deps(section(crate, "dependencies"))
    crate = by_path(crate, [d[0] for d in deps], "..")
    path.write_text(crate, encoding="utf-8")
    return deps


def vendor_git_deps(dest, deps):
    """Every git dependency of `deps` and of the crates vendored for them,
    once each: `(name, url, short commit)` in the order vendored."""
    done, queue = {}, list(deps)
    while queue:
        name, url, rev = queue.pop(0)
        if name in done:
            if done[name][1] != rev:
                raise SystemExit(f"vendor: {name} is pinned at {done[name][1]} and at {rev}")
            continue
        short, more = vendor_git_dep(dest, name, url, rev)
        done[name] = (url, rev, short)
        queue.extend(more)
    return [(name, url, short) for name, (url, _, short) in done.items()]


def path_base(f):
    """The directory a `#[path]` in the source file `f` is relative to
    (https://doc.rust-lang.org/reference/items/modules.html#the-path-attribute)."""
    return f.parent if f.name in ("lib.rs", "main.rs", "mod.rs") else f.parent / f.stem


def path_modules(dest, rev, roots):
    """The files the sources under `roots` of `dest` take by `#[path]`, and the
    files those take, written from rslab at `rev` where the vendoring dropped
    them."""
    queue = [f for r in roots for f in (dest / r).rglob("*.rs")]
    seen = set()
    while queue:
        f = queue.pop()
        for rel in PATH_MOD.findall(f.read_text(encoding="utf-8")):
            target = pathlib.Path(os.path.normpath(path_base(f) / rel))
            if target in seen:
                continue
            seen.add(target)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(git("show", f"{rev}:{target.relative_to(dest).as_posix()}"))
            queue.append(target)


def section(manifest, name):
    """Body of the top-level `[name]` table (up to the next header)."""
    m = re.search(rf"^\[{re.escape(name)}\]\n(.*?)(?=^\[|\Z)", manifest, re.M | re.S)
    return m.group(1).strip() if m else ""


def field(package, key):
    m = re.search(rf"^{key}\s*=\s*(.+)$", package, re.M)
    return m.group(1).strip()


def manifest(upstream, rev, vendored, patched):
    package = section(upstream, "package")
    fields = "\n".join(
        f"{k} = {field(package, k)}"
        for k in ("name", "version", "edition", "license", "description", "authors", "repository")
    )
    members = ",\n".join(f'    "{m}"' for m in ["."] + [f"crates/{c}" for c in CRATES + vendored + patched])
    return f"""# Vendored copy of rslab ({field(package, 'repository').strip('"')}) at commit
# {rev}, written by rslab's tools/vendor.py (see VENDOR.md). The upstream
# manifest trimmed to the library: its features and dependencies, no
# benches, tests, examples or dev-dependencies. The own [workspace] keeps
# the vendored tree out of the consuming workspace.
[workspace]
members = [
{members},
]
resolver = "2"

[package]
{fields}

[lib]
name = "rslab"
path = "src/lib.rs"

[features]
{section(upstream, "features")}

[dependencies]
{by_path(section(upstream, "dependencies"), vendored)}
""" + ("\n[patch.crates-io]\n" + "\n".join(f'{n} = {{ path = "crates/{n}" }}' for n in patched) + "\n"
       if patched else "")


def vendor_md(rev, subject, version, dest_rel, along):
    return f"""# Vendored rslab

Library copy of the rslab sparse direct solver
(https://github.com/milanofthe/rslab).

- Vendored from: commit `{rev}` (rslab {version}), "{subject}"
- Contents: `src/` (library only) plus the ordering crates
  `crates/{{{','.join(CRATES)}}}`, the test files its sources take by `#[path]`,
  the license files, and a manifest trimmed to the library.{along}
- Local changes: none. Do not patch this tree; fix upstream and resync.

## Resync

From a checkout of rslab next to this repository:

```sh
python ../rslab/tools/vendor.py {dest_rel} --rev <commit>
```

then build and test this repository. The vendored `Cargo.lock` is upstream's,
pruned to the library; the consumer's own `Cargo.lock` is updated by cargo.
"""


def lock(dest, rev):
    """`<dest>/Cargo.lock`: upstream's lock at `rev`, pruned by cargo to the
    trimmed manifest (the dev-dependencies, benches and binaries are gone).
    Pruning resolves nothing new, so the versions stay upstream's. Also verifies
    that the library-only graph enables `std` and `x86-v4` on `gemm` and
    `gemm-common` so runtime SIMD dispatch stays active without dev-deps."""
    (dest / "Cargo.lock").write_bytes(git("show", f"{rev}:Cargo.lock"))
    out = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--offline"],
        cwd=dest,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    meta = json.loads(out)
    names = {p["id"]: p["name"] for p in meta["packages"]}
    resolved = {names[n["id"]]: set(n["features"]) for n in meta["resolve"]["nodes"]}
    for crate in ("gemm", "gemm-common"):
        missing = {"std", "x86-v4"} - resolved.get(crate, set())
        if missing:
            raise SystemExit(
                f"vendor: library-only graph is missing features {sorted(missing)} on {crate}"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dest", type=pathlib.Path)
    p.add_argument("--rev", default="HEAD")
    a = p.parse_args()
    rev = git("rev-parse", "--short", f"{a.rev}^{{commit}}").decode().strip()
    subject = git("log", "-1", "--format=%s", rev).decode().strip()
    upstream = git("show", f"{rev}:Cargo.toml").decode()
    dest = a.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for old in ["src", "crates", "tests", "README.md", *LICENSES]:
        target = dest / old
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    tar = git("archive", "--format=tar", rev, "src", *[f"crates/{c}" for c in CRATES], *LICENSES)
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(dest, filter="data")
    for d in DROP:
        shutil.rmtree(dest / d, ignore_errors=True)
    path_modules(dest, rev, ["src", *[f"crates/{c}" for c in CRATES]])
    dependencies = git_deps(section(upstream, "dependencies"))
    for c in CRATES:
        dependencies.extend(vendor_manifest(dest / "crates" / c))
    version = field(section(upstream, "package"), "version").strip('"')
    deps = vendor_git_deps(dest, dependencies)
    patches = vendor_git_deps(dest, git_deps(section(upstream, "patch.crates-io")))
    along = "".join(
        f"\n- Vendored along: `crates/{name}` from {url} at commit `{short}`, taken by path."
        for name, url, short in deps
    ) + "".join(
        f"\n- Vendored along: `crates/{name}` from {url} at commit `{short}`, which upstream"
        f" patches over crates.io's `{name}`; the consumer patches `{name}` to it in its own manifest."
        for name, url, short in patches
    )
    manifest_text = manifest(upstream, rev, [d[0] for d in deps], [d[0] for d in patches])
    (dest / "Cargo.toml").write_text(manifest_text, encoding="utf-8")
    try:
        dest_rel = dest.relative_to(pathlib.Path.cwd()).as_posix()
    except ValueError:
        dest_rel = "vendor/rslab"
    (dest / "VENDOR.md").write_text(vendor_md(rev, subject, version, dest_rel, along), encoding="utf-8")
    lock(dest, rev)
    print(f"vendored rslab {version} ({rev}) into {dest}")


if __name__ == "__main__":
    main()
