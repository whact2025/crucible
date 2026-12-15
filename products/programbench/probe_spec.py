# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Declarative probe specifications for a ProgramBench reference program.

A solver learns how the task's reference program behaves by writing probe
specs: JSON documents that are data, never code. Harness code validates each
spec here and a harness-owned driver (``probe_driver.py``) runs it against one
fixed target executable. The same specs are later replayed against the
candidate's build, and the two sets of observations are compared.

Wire form (format ``crucible.programbench.probe_spec.v1``)::

    {
      "args": ["--flag", "value"],            # after argv[0]; argv[0] is
                                              # always "./executable"
      "capture": ["out.txt"],                 # read back after the run
      "env": {"LC_ALL": "C"},                 # added to a fixed base
      "format": "crucible.programbench.probe_spec.v1",
      "setup": [{"content": "...", "encoding": "text", "path": "in.txt"}],
      "stdin": null | {"content": "...", "encoding": "text" | "base64"},
      "timeout_seconds": 10
    }

Limits and rules (each one refused with a message that names the rule and a
position, never the offending content):

- ``args``: at most 64 strings, each at most 4 KiB of UTF-8 and free of NUL.
  Arguments are opaque to the harness, so only lexical checks are
  enforceable. The whole argument, and for an argument that contains ``=``
  the part after the first ``=`` (the value of ``--name=value``), is read as
  a path. It is refused when any component is ``.git``; when a ``..``
  component follows a component that is not ``..`` (a symlink in the working
  tree, such as one to ``.``, makes such a path climb further than it reads);
  when its last component is ``executable`` (the target's link is
  ``executable`` in the working directory, and the working directory can be
  reached under other names: ``../workspace/executable``, ``dir/executable``
  through a link to ``.``, an absolute path); or when, resolved lexically
  against ``/workspace`` with ``..`` stopping at the root, it lies in
  ``/proc``, ``/sys``, ``/dev`` or ``/opt``. This is a mitigation and not a
  proof: a program can build such a path itself from harmless pieces, an
  option can glue its value to a short flag (``-o./executable``), and a
  plain word ``executable`` used as data is refused too. ``/dev/stdin`` and
  similar device names are refused as a consequence; stdin is expressed with
  the ``stdin`` field instead.
- ``stdin``: ``null`` means the program reads an immediately-at-EOF null
  device. An object means a pipe that carries exactly ``content`` (possibly
  empty) and is then closed.
- ``setup``: at most 64 inline files staged into the working directory before
  the run, mode 0644. There is no executable bit and no way to express a
  symlink: a staged executable would let the reference program run solver-
  written code (through a hook option, say), which the container split is
  there to prevent.
- ``stdin`` content plus all setup content: at most 256 KiB decoded.
- Content beginning with an object-file magic is refused, for setup files and
  for stdin alike: ELF, every Mach-O magic (32 and 64 bit, both byte orders,
  and the fat/universal magics, which Java class files share), PE (``MZ``),
  and ``ar`` archives (``!<arch>`` and the thin ``!<thin>``). A text input
  that happens to begin with ``MZ`` is refused too; that false positive is
  accepted.
- ``env``: at most 32 variables. Names match ``[A-Za-z_][A-Za-z0-9_]*`` (at
  most 128 characters, compared case-sensitively, as the C library and the
  interpreters do); values are UTF-8, free of NUL and at most 4 KiB. Refused
  names are listed in ``DENIED_ENV_NAMES`` and ``DENIED_ENV_PREFIXES``:

  * dynamic loader, C library and allocator tuning: ``LD_*``, ``DYLD_*``,
    ``GLIBC_*``, ``MALLOC_*``, ``GCONV_*``, ``LOCPATH``, ``NLSPATH`` (each
    loads code or parses attacker-chosen files inside the C library);
  * sanitizer runtimes: ``ASAN_*``, ``UBSAN_*``, ``MSAN_*``, ``TSAN_*``,
    ``LSAN_*``, ``HWASAN_*`` (they can write logs to chosen paths and change
    the runtime rather than the program's input);
  * interpreter and runtime start-up: ``PYTHON*``, ``PERL*``, ``RUBY*``,
    ``GEM_*``, ``BUNDLE_*``, ``NODE_*``, ``NPM_*``, ``JAVA_*``, ``_JAVA_*``,
    ``JDK_*``, ``CLASSPATH``, ``LUA_*``, ``TCL*``, ``PHP*``, ``GHCRTS`` (each
    loads code, an agent or runtime options at start-up);
  * shells and helpers the program might start: ``BASH_ENV``, ``ENV``,
    ``BASH_FUNC_*``, ``SHELLOPTS``, ``BASHOPTS``, ``PS4``, ``PROMPT_COMMAND``,
    ``IFS``, ``CDPATH``, ``GLOBIGNORE``, ``SHELL``, ``EDITOR``, ``VISUAL``,
    ``PAGER``, ``MANPAGER``, ``BROWSER``, ``LESS*``, ``GIT_*``,
    ``SSH_ASKPASS``, ``SUDO_ASKPASS`` (each names or configures a command
    that would run instead of the target);
  * other runtimes and libraries that load code, plug-ins or a start-up
    file a variable names: ``ERL_*``, ``ELIXIR_*``, ``DOTNET_*``,
    ``CORECLR_*``, ``COREHOST_*``, ``JULIA_*``, ``R_*``, ``GUILE_*``,
    ``OCAML*``, ``CAML_*``, ``OPENSSL_*``, ``SSL_*``, ``GIO_*``, ``GST_*``,
    ``GTK_*``, ``GDK_*``, ``QT_*``, ``SASL_*``, ``KRB5*``, ``GNUTLS_*``,
    ``GOFLAGS``, ``GOENV``, ``ZDOTDIR``, ``INPUTRC``, ``VIMINIT``, ``EXINIT``,
    ``MYVIMRC``, ``GMON_OUT_PREFIX``, ``TEXTDOMAINDIR``, ``TERMCAP``;
  * names the driver fixes: ``PATH`` (the search path for any helper the
    program starts), ``HOME`` and ``TMPDIR`` (per-probe directories), and
    ``PWD``, ``OLDPWD`` (must agree with the real working directory);
  * file-location redirection: ``XDG_*``, ``TERMINFO*``, ``TZDIR``,
    ``HOSTALIASES``, ``RES_OPTIONS``, ``LOCALDOMAIN``.

  ``LANG``, ``LC_*``, ``TERM``, ``TZ``, ``COLUMNS`` and other plain behaviour
  switches are allowed. A program may read any value as a path, so every
  value is held to the argument path rules above: the whole value, the part
  after its first ``=``, and each ``:``-separated part. In addition the
  locale variables (``LANG``, ``LANGUAGE``, ``LC_*``) may not hold ``/`` (the
  C library reads a locale name with a slash as a path), and ``TZ`` may not
  hold a ``..`` component.
- ``capture``: at most 8 paths read back after the run.
- Setup and capture paths are relative, already canonical, and refused when
  they are empty, absolute, hold a NUL or another control character or a
  backslash, have an empty, ``.`` or ``..`` component, have a ``.git`` or
  ``.pb`` component, exceed 1024 bytes, 32 components or 255 bytes in one
  component, or start with the component ``executable`` (the target's name in
  the working directory; ``Executable`` is a different name on Linux and is
  allowed). Two setup files may not share a path and one may not sit below
  another.
- ``timeout_seconds``: an integer from 1 to 180, default 10.

Canonical form: sorted keys, no insignificant whitespace, UTF-8 without
escaping non-ASCII, every key written out (defaults included), setup sorted by
path, capture sorted, and each content block written as ``text`` when its
bytes are valid UTF-8 and as ``base64`` otherwise, so equal specs have equal
bytes. ``spec_hash`` is the sha256 hex digest of those bytes. Parsing rejects
duplicate keys, NaN and Infinity, every float and a bool where an integer is
expected. ``parse_spec`` accepts an authored document in which top-level keys
may be omitted (defaults apply) and lists may be in any order; with
``canonical=True`` it accepts only the exact canonical bytes. A batch holds 1
to 64 specs with distinct hashes. ``batch_response_schema`` states the
schema-expressible part of these rules as a JSON Schema for a list of
canonical specs.

Pure: stdlib only. No filesystem, no process, no network.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

SPEC_FORMAT = "crucible.programbench.probe_spec.v1"

MAX_ARGS = 64
MAX_ARG_BYTES = 4096
MAX_INPUT_BYTES = 256 * 1024
MAX_SETUP_FILES = 64
MAX_CAPTURES = 8
MAX_ENV_VARS = 32
MAX_ENV_NAME_LENGTH = 128
MAX_ENV_VALUE_BYTES = 4096
MAX_PATH_BYTES = 1024
MAX_PATH_COMPONENTS = 32
MAX_PATH_COMPONENT_BYTES = 255
DEFAULT_TIMEOUT_SECONDS = 10
MAX_TIMEOUT_SECONDS = 180
MAX_BATCH_SPECS = 64
# Ceilings on a serialised document, checked before any JSON parsing. A spec
# within every limit above serialises to well under 4 MiB even when its text
# is made of escaped control characters.
MAX_SPEC_DOCUMENT_BYTES = 4 * 1024 * 1024
MAX_BATCH_DOCUMENT_BYTES = 32 * 1024 * 1024

TARGET_NAME = "executable"
WORKING_DIRECTORY = "/workspace"
DENIED_ARGUMENT_ROOTS = ("proc", "sys", "dev", "opt")
RESERVED_COMPONENTS = frozenset({".git", ".pb"})
OBJECT_MAGICS = (
    b"\x7fELF",
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf",
    b"\xbf\xba\xfe\xca",
    b"MZ",
    b"!<arch>\n",
    b"!<thin>\n",
)
DENIED_ENV_PREFIXES = (
    "LD_",
    "DYLD_",
    "GLIBC_",
    "MALLOC_",
    "GCONV_",
    "ASAN_",
    "UBSAN_",
    "MSAN_",
    "TSAN_",
    "LSAN_",
    "HWASAN_",
    "PYTHON",
    "PERL",
    "RUBY",
    "GEM_",
    "BUNDLE_",
    "NODE_",
    "NPM_",
    "JAVA_",
    "_JAVA_",
    "JDK_",
    "LUA_",
    "TCL",
    "PHP",
    "BASH_FUNC_",
    "LESS",
    "GIT_",
    "XDG_",
    "TERMINFO",
    "ERL_",
    "ELIXIR_",
    "DOTNET_",
    "CORECLR_",
    "COREHOST_",
    "JULIA_",
    "R_",
    "GUILE_",
    "OCAML",
    "CAML_",
    "OPENSSL_",
    "SSL_",
    "GIO_",
    "GST_",
    "GTK_",
    "GDK_",
    "QT_",
    "SASL_",
    "KRB5",
    "GNUTLS_",
)
DENIED_ENV_NAMES = frozenset(
    {
        "GOFLAGS",
        "GOENV",
        "ZDOTDIR",
        "INPUTRC",
        "VIMINIT",
        "EXINIT",
        "MYVIMRC",
        "GMON_OUT_PREFIX",
        "TEXTDOMAINDIR",
        "TERMCAP",
        "PATH",
        "HOME",
        "TMPDIR",
        "PWD",
        "OLDPWD",
        "LOCPATH",
        "NLSPATH",
        "CLASSPATH",
        "GHCRTS",
        "BASH_ENV",
        "ENV",
        "SHELLOPTS",
        "BASHOPTS",
        "PS4",
        "PROMPT_COMMAND",
        "IFS",
        "CDPATH",
        "GLOBIGNORE",
        "SHELL",
        "EDITOR",
        "VISUAL",
        "PAGER",
        "MANPAGER",
        "BROWSER",
        "SSH_ASKPASS",
        "SUDO_ASKPASS",
        "TZDIR",
        "HOSTALIASES",
        "RES_OPTIONS",
        "LOCALDOMAIN",
    }
)

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TOP_KEYS = frozenset(
    {"args", "capture", "env", "format", "setup", "stdin", "timeout_seconds"}
)
_CONTENT_KEYS = frozenset({"content", "encoding"})
_SETUP_KEYS = frozenset({"content", "encoding", "path"})
_ENCODINGS = frozenset({"text", "base64"})


class ProbeSpecError(ValueError):
    """Raised when a probe spec or a batch of them fails validation."""


# ---------- field rules ----------


def _utf8(value: str, label: str) -> bytes:
    try:
        return value.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise ProbeSpecError(f"{label} is not valid UTF-8 text") from None


def check_relative_path(value: Any, *, label: str) -> str:
    """Return ``value`` when it is a canonical relative path (module rules)."""

    if type(value) is not str:
        raise ProbeSpecError(f"{label} must be a string")
    if not value:
        raise ProbeSpecError(f"{label} is empty")
    raw = _utf8(value, label)
    if len(raw) > MAX_PATH_BYTES:
        raise ProbeSpecError(f"{label} exceeds {MAX_PATH_BYTES} bytes")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
        raise ProbeSpecError(f"{label} holds NUL or another control character")
    if "\\" in value:
        raise ProbeSpecError(f"{label} holds a backslash")
    if value.startswith("/"):
        raise ProbeSpecError(f"{label} is absolute")
    parts = value.split("/")
    if len(parts) > MAX_PATH_COMPONENTS:
        raise ProbeSpecError(f"{label} has more than {MAX_PATH_COMPONENTS} components")
    for index, part in enumerate(parts):
        where = f"{label} component {index}"
        if part == "":
            raise ProbeSpecError(f"{where} is empty")
        if part == ".":
            raise ProbeSpecError(f"{where} is '.'")
        if part == "..":
            raise ProbeSpecError(f"{where} is '..'")
        if len(part.encode("utf-8")) > MAX_PATH_COMPONENT_BYTES:
            raise ProbeSpecError(
                f"{where} exceeds {MAX_PATH_COMPONENT_BYTES} bytes"
            )
        if part in RESERVED_COMPONENTS:
            raise ProbeSpecError(f"{where} is a reserved name")
    if parts[0] == TARGET_NAME:
        raise ProbeSpecError(f"{label} names the target executable")
    return value


def _lexical_components(path: str) -> list[str]:
    """Resolve ``path`` lexically against the working directory."""

    if path.startswith("/"):
        resolved: list[str] = []
    else:
        resolved = WORKING_DIRECTORY.strip("/").split("/")
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if resolved:
                resolved.pop()
            continue
        resolved.append(part)
    return resolved


def _path_problem(candidate: str) -> str | None:
    """Why ``candidate``, read as a path, is refused; None when it is not."""

    parts = candidate.split("/")
    if ".git" in parts:
        return "names a .git path"
    named = False
    for part in parts:
        if part in ("", "."):
            continue
        if part != "..":
            named = True
        elif named:
            return "climbs back out of a directory with '..'"
    resolved = _lexical_components(candidate)
    if resolved and resolved[-1] == TARGET_NAME:
        return "names the target executable"
    if resolved and resolved[0] in DENIED_ARGUMENT_ROOTS:
        return "names a path below a denied root"
    return None


def _path_candidates(value: str, *, lists: bool) -> list[str]:
    candidates = [value]
    if "=" in value:
        candidates.append(value.split("=", 1)[1])
    if lists and ":" in value:
        candidates.extend(value.split(":"))
    return candidates


def check_argument(value: Any, *, label: str) -> str:
    """Return ``value`` when it passes the argument rules (module docstring)."""

    if type(value) is not str:
        raise ProbeSpecError(f"{label} must be a string")
    raw = _utf8(value, label)
    if len(raw) > MAX_ARG_BYTES:
        raise ProbeSpecError(f"{label} exceeds {MAX_ARG_BYTES} bytes")
    if "\0" in value:
        raise ProbeSpecError(f"{label} holds NUL")
    for candidate in _path_candidates(value, lists=False):
        problem = _path_problem(candidate)
        if problem is not None:
            raise ProbeSpecError(f"{label} {problem}")
    return value


def check_env_name(name: Any, *, label: str) -> str:
    """Return ``name`` when it is an allowed environment variable name."""

    if type(name) is not str:
        raise ProbeSpecError(f"{label} must be a string")
    if len(name) > MAX_ENV_NAME_LENGTH or not _ENV_NAME.match(name):
        raise ProbeSpecError(f"{label} is not a valid variable name")
    if name in DENIED_ENV_NAMES or name.startswith(DENIED_ENV_PREFIXES):
        raise ProbeSpecError(f"{label} is a denied variable name")
    return name


def _is_locale_name(name: str) -> bool:
    return name in ("LANG", "LANGUAGE") or name.startswith("LC_")


def _check_env_value(value: Any, *, name: str, label: str) -> str:
    if type(value) is not str:
        raise ProbeSpecError(f"{label} must be a string")
    raw = _utf8(value, label)
    if "\0" in value:
        raise ProbeSpecError(f"{label} holds NUL")
    if len(raw) > MAX_ENV_VALUE_BYTES:
        raise ProbeSpecError(f"{label} exceeds {MAX_ENV_VALUE_BYTES} bytes")
    if _is_locale_name(name) and "/" in value:
        raise ProbeSpecError(f"{label} holds a slash in a locale name")
    if name == "TZ" and ".." in value.split("/"):
        raise ProbeSpecError(f"{label} holds a '..' component")
    for candidate in _path_candidates(value, lists=True):
        problem = _path_problem(candidate)
        if problem is not None:
            raise ProbeSpecError(f"{label} {problem}")
    return value


def _check_content(value: Any, *, label: str) -> bytes:
    if type(value) is not bytes:
        raise ProbeSpecError(f"{label} must be bytes")
    if value.startswith(OBJECT_MAGICS):
        raise ProbeSpecError(f"{label} begins with an object-file magic")
    return value


def _encode_content(content: bytes) -> dict[str, str]:
    try:
        return {"content": content.decode("utf-8", errors="strict"), "encoding": "text"}
    except UnicodeDecodeError:
        return {
            "content": base64.b64encode(content).decode("ascii"),
            "encoding": "base64",
        }


def _decode_content(value: Any, keys: frozenset[str], *, label: str) -> bytes:
    if type(value) is not dict:
        raise ProbeSpecError(f"{label} must be an object")
    observed = set(value)
    if observed != keys:
        raise ProbeSpecError(
            f"{label} keys differ: missing={sorted(keys - observed)!r}, "
            f"unknown={len(observed - keys)}"
        )
    encoding = value["encoding"]
    content = value["content"]
    if type(encoding) is not str or encoding not in _ENCODINGS:
        raise ProbeSpecError(f"{label}.encoding must be 'text' or 'base64'")
    if type(content) is not str:
        raise ProbeSpecError(f"{label}.content must be a string")
    if encoding == "text":
        return _utf8(content, f"{label}.content")
    if len(content) > (MAX_INPUT_BYTES // 3 + 1) * 4:
        raise ProbeSpecError(f"{label}.content exceeds the input ceiling")
    try:
        decoded = base64.b64decode(content.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError):
        raise ProbeSpecError(f"{label}.content is not valid base64") from None
    if base64.b64encode(decoded).decode("ascii") != content:
        raise ProbeSpecError(f"{label}.content is not canonical base64")
    return decoded


# ---------- records ----------


@dataclass(frozen=True)
class SetupFile:
    """One inline file staged into the working directory, mode 0644."""

    path: str
    content: bytes

    def __post_init__(self) -> None:
        check_relative_path(self.path, label="setup path")
        _check_content(self.content, label="setup content")


@dataclass(frozen=True)
class ProbeSpec:
    """One validated probe. Fields are held in canonical order: ``setup`` by
    path, ``env`` by name, ``capture`` sorted; ``ProbeSpec.build`` sorts for
    the caller. ``stdin`` ``None`` means a null input at EOF."""

    args: tuple[str, ...] = ()
    stdin: bytes | None = None
    setup: tuple[SetupFile, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    capture: tuple[str, ...] = ()
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if type(self.args) is not tuple:
            raise ProbeSpecError("args must be a tuple")
        if len(self.args) > MAX_ARGS:
            raise ProbeSpecError(f"args holds more than {MAX_ARGS} arguments")
        for index, arg in enumerate(self.args):
            check_argument(arg, label=f"args[{index}]")
        total = 0
        if self.stdin is not None:
            total += len(_check_content(self.stdin, label="stdin content"))
        if type(self.setup) is not tuple:
            raise ProbeSpecError("setup must be a tuple")
        if len(self.setup) > MAX_SETUP_FILES:
            raise ProbeSpecError(f"setup holds more than {MAX_SETUP_FILES} files")
        paths: list[str] = []
        for index, item in enumerate(self.setup):
            if type(item) is not SetupFile:
                raise ProbeSpecError(f"setup[{index}] must be a SetupFile")
            total += len(item.content)
            paths.append(item.path)
        if total > MAX_INPUT_BYTES:
            raise ProbeSpecError(
                f"stdin and setup content exceed {MAX_INPUT_BYTES} bytes together"
            )
        _require_sorted_unique(paths, label="setup paths")
        known = set(paths)
        for index, path in enumerate(paths):
            parts = path.split("/")
            for cut in range(1, len(parts)):
                if "/".join(parts[:cut]) in known:
                    raise ProbeSpecError(
                        f"setup[{index}] lies below another setup file"
                    )
        if type(self.env) is not tuple:
            raise ProbeSpecError("env must be a tuple")
        if len(self.env) > MAX_ENV_VARS:
            raise ProbeSpecError(f"env holds more than {MAX_ENV_VARS} variables")
        names: list[str] = []
        for index, pair in enumerate(self.env):
            if type(pair) is not tuple or len(pair) != 2:
                raise ProbeSpecError(f"env[{index}] must be a (name, value) pair")
            names.append(check_env_name(pair[0], label=f"env[{index}] name"))
            _check_env_value(pair[1], name=pair[0], label=f"env[{index}] value")
        _require_sorted_unique(names, label="env names")
        if type(self.capture) is not tuple:
            raise ProbeSpecError("capture must be a tuple")
        if len(self.capture) > MAX_CAPTURES:
            raise ProbeSpecError(f"capture holds more than {MAX_CAPTURES} paths")
        for index, path in enumerate(self.capture):
            check_relative_path(path, label=f"capture[{index}]")
        _require_sorted_unique(list(self.capture), label="capture paths")
        if type(self.timeout_seconds) is not int:
            raise ProbeSpecError("timeout_seconds must be an integer")
        if not 1 <= self.timeout_seconds <= MAX_TIMEOUT_SECONDS:
            raise ProbeSpecError(
                f"timeout_seconds must be from 1 to {MAX_TIMEOUT_SECONDS}"
            )

    @classmethod
    def build(
        cls,
        *,
        args: Iterable[str] = (),
        stdin: bytes | None = None,
        setup: Mapping[str, bytes] | None = None,
        env: Mapping[str, str] | None = None,
        capture: Iterable[str] = (),
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> ProbeSpec:
        """Build a spec, putting setup, env and capture in canonical order."""

        setup_items = sorted((setup or {}).items())
        return cls(
            args=tuple(args),
            stdin=stdin,
            setup=tuple(SetupFile(path, content) for path, content in setup_items),
            env=tuple(sorted((env or {}).items())),
            capture=tuple(sorted(capture)),
            timeout_seconds=timeout_seconds,
        )

    def to_payload(self) -> dict[str, Any]:
        """The canonical wire object, every key present."""

        return {
            "args": list(self.args),
            "capture": list(self.capture),
            "env": dict(self.env),
            "format": SPEC_FORMAT,
            "setup": [
                {"path": item.path, **_encode_content(item.content)}
                for item in self.setup
            ],
            "stdin": None if self.stdin is None else _encode_content(self.stdin),
            "timeout_seconds": self.timeout_seconds,
        }

    def canonical_bytes(self) -> bytes:
        """The canonical serialisation (module docstring)."""

        return _dumps(self.to_payload())

    @property
    def spec_hash(self) -> str:
        """sha256 hex digest of ``canonical_bytes()``."""

        return hashlib.sha256(self.canonical_bytes()).hexdigest()


def _require_sorted_unique(values: list[str], *, label: str) -> None:
    for index in range(1, len(values)):
        if values[index - 1] == values[index]:
            raise ProbeSpecError(f"{label} repeat an entry at position {index}")
        if values[index - 1] > values[index]:
            raise ProbeSpecError(f"{label} are not sorted at position {index}")


def _dumps(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


# ---------- parsing ----------


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ProbeSpecError("a JSON object repeats a key")
        out[key] = value
    return out


def _refuse_constant(_name: str) -> Any:
    raise ProbeSpecError("NaN and Infinity are not allowed")


def _refuse_float(_text: str) -> Any:
    raise ProbeSpecError("a number with a fraction or exponent is not allowed")


def _load_json(data: Any, *, limit: int, label: str) -> tuple[Any, bytes]:
    if type(data) is str:
        if len(data) > limit:
            raise ProbeSpecError(f"{label} exceeds {limit} bytes")
        raw = _utf8(data, label)
    elif type(data) is bytes:
        raw = data
    else:
        raise ProbeSpecError(f"{label} must be str or bytes")
    if len(raw) > limit:
        raise ProbeSpecError(f"{label} exceeds {limit} bytes")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise ProbeSpecError(f"{label} is not valid UTF-8") from None
    try:
        value = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_refuse_constant,
            parse_float=_refuse_float,
        )
    except ProbeSpecError:
        raise
    except json.JSONDecodeError as exc:
        raise ProbeSpecError(
            f"{label} is not valid JSON (line {exc.lineno}, column {exc.colno})"
        ) from None
    except (RecursionError, ValueError):
        raise ProbeSpecError(f"{label} is not valid JSON") from None
    return value, raw


def spec_from_payload(payload: Any, *, label: str = "spec") -> ProbeSpec:
    """Validate one decoded JSON object. Top-level keys other than ``format``
    may be omitted (their defaults apply); lists may be in any order."""

    if type(payload) is not dict:
        raise ProbeSpecError(f"{label} must be a JSON object")
    unknown = set(payload) - _TOP_KEYS
    if unknown:
        raise ProbeSpecError(f"{label} has {len(unknown)} unknown key(s)")
    if payload.get("format") != SPEC_FORMAT:
        raise ProbeSpecError(f"{label}.format must be {SPEC_FORMAT!r}")
    args = payload.get("args", [])
    if type(args) is not list:
        raise ProbeSpecError(f"{label}.args must be a list")
    if len(args) > MAX_ARGS:
        raise ProbeSpecError(f"{label}.args holds more than {MAX_ARGS} arguments")
    stdin_value = payload.get("stdin")
    stdin = (
        None
        if stdin_value is None
        else _decode_content(stdin_value, _CONTENT_KEYS, label=f"{label}.stdin")
    )
    setup_value = payload.get("setup", [])
    if type(setup_value) is not list:
        raise ProbeSpecError(f"{label}.setup must be a list")
    if len(setup_value) > MAX_SETUP_FILES:
        raise ProbeSpecError(f"{label}.setup holds more than {MAX_SETUP_FILES} files")
    setup: dict[str, bytes] = {}
    for index, item in enumerate(setup_value):
        where = f"{label}.setup[{index}]"
        content = _decode_content(item, _SETUP_KEYS, label=where)
        path = check_relative_path(item["path"], label=f"{where}.path")
        if path in setup:
            raise ProbeSpecError(f"{where}.path repeats an earlier setup path")
        setup[path] = content
    env_value = payload.get("env", {})
    if type(env_value) is not dict:
        raise ProbeSpecError(f"{label}.env must be an object")
    capture = payload.get("capture", [])
    if type(capture) is not list:
        raise ProbeSpecError(f"{label}.capture must be a list")
    timeout = payload.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
    if type(timeout) is not int:
        raise ProbeSpecError(f"{label}.timeout_seconds must be an integer")
    try:
        return ProbeSpec.build(
            args=args,
            stdin=stdin,
            setup=setup,
            env=env_value,
            capture=capture,
            timeout_seconds=timeout,
        )
    except ProbeSpecError as exc:
        raise ProbeSpecError(f"{label}: {exc}") from None
    except TypeError:
        # sorted() over values of mixed types; the record check names it.
        raise ProbeSpecError(f"{label}: a list holds a value of the wrong type") from None


def parse_spec(data: str | bytes, *, canonical: bool = False) -> ProbeSpec:
    """Parse one spec from untrusted text or bytes.

    The size ceiling is checked before parsing. With ``canonical=True`` the
    input must be exactly the spec's canonical bytes.
    """

    payload, raw = _load_json(data, limit=MAX_SPEC_DOCUMENT_BYTES, label="spec document")
    spec = spec_from_payload(payload)
    if canonical and spec.canonical_bytes() != raw:
        raise ProbeSpecError("spec document is not in canonical form")
    return spec


def serialise_batch(specs: Iterable[ProbeSpec]) -> bytes:
    """The canonical batch: a JSON list of canonical spec objects."""

    items = tuple(specs)
    _check_batch(items)
    raw = _dumps([spec.to_payload() for spec in items])
    if len(raw) > MAX_BATCH_DOCUMENT_BYTES:
        raise ProbeSpecError(f"batch document exceeds {MAX_BATCH_DOCUMENT_BYTES} bytes")
    return raw


def _check_batch(specs: tuple[ProbeSpec, ...]) -> None:
    if not specs:
        raise ProbeSpecError("a batch holds no spec")
    if len(specs) > MAX_BATCH_SPECS:
        raise ProbeSpecError(f"a batch holds more than {MAX_BATCH_SPECS} specs")
    seen: dict[str, int] = {}
    for index, spec in enumerate(specs):
        if type(spec) is not ProbeSpec:
            raise ProbeSpecError(f"batch[{index}] must be a ProbeSpec")
        digest = spec.spec_hash
        if digest in seen:
            raise ProbeSpecError(
                f"batch[{index}] has the same spec hash as batch[{seen[digest]}]"
            )
        seen[digest] = index


def parse_batch(data: str | bytes, *, canonical: bool = False) -> tuple[ProbeSpec, ...]:
    """Parse a JSON list of 1 to 64 specs with distinct hashes.

    With ``canonical=True`` the input must equal ``serialise_batch`` of the
    result byte for byte.
    """

    payload, raw = _load_json(
        data, limit=MAX_BATCH_DOCUMENT_BYTES, label="batch document"
    )
    if type(payload) is not list:
        raise ProbeSpecError("batch document must be a JSON list")
    if len(payload) > MAX_BATCH_SPECS:
        raise ProbeSpecError(f"a batch holds more than {MAX_BATCH_SPECS} specs")
    specs = tuple(
        spec_from_payload(item, label=f"batch[{index}]")
        for index, item in enumerate(payload)
    )
    _check_batch(specs)
    if canonical and serialise_batch(specs) != raw:
        raise ProbeSpecError("batch document is not in canonical form")
    return specs


# Longest content string a spec can carry: base64 of ``MAX_INPUT_BYTES``
# bytes. Text content of at most that many bytes has at most that many
# characters, which is fewer.
_MAX_CONTENT_CHARACTERS = (MAX_INPUT_BYTES // 3 + 1) * 4


def _content_schema(*, with_path: bool) -> dict[str, object]:
    properties: dict[str, object] = {
        "content": {"type": "string", "maxLength": _MAX_CONTENT_CHARACTERS},
        "encoding": {"type": "string", "enum": sorted(_ENCODINGS)},
    }
    if with_path:
        properties["path"] = {
            "type": "string",
            "minLength": 1,
            "maxLength": MAX_PATH_BYTES,
        }
    return {
        "type": "object",
        "properties": properties,
        "required": sorted(properties),
        "additionalProperties": False,
    }


def batch_response_schema() -> dict[str, object]:
    """JSON Schema of a list of 0 to ``MAX_BATCH_SPECS`` canonical spec objects.

    It is the response format asked of a role that proposes probes. Every key
    of a spec is required and no other key is allowed; the counts, integer
    range, enumerations and constant equal the ones ``parse_batch`` enforces.
    JSON Schema counts characters where this module counts UTF-8 bytes, so
    the byte ceilings appear as character ceilings of the same value, which a
    document within the byte ceilings always meets. The path, argument,
    environment and content rules that a schema cannot state are left to
    ``parse_batch``, which still decides every non-empty answer. The empty
    list is valid here only, so that a role can answer that it has nothing
    more to probe; ``parse_batch`` keeps refusing an empty batch, and the
    caller tests for one before parsing.

    A new object is returned on every call, so a caller may change its copy.
    """

    spec: dict[str, object] = {
        "type": "object",
        "properties": {
            "args": {
                "type": "array",
                "maxItems": MAX_ARGS,
                "items": {"type": "string", "maxLength": MAX_ARG_BYTES},
            },
            "capture": {
                "type": "array",
                "maxItems": MAX_CAPTURES,
                "uniqueItems": True,
                "items": {"type": "string", "minLength": 1, "maxLength": MAX_PATH_BYTES},
            },
            "env": {
                "type": "object",
                "maxProperties": MAX_ENV_VARS,
                "propertyNames": {
                    "type": "string",
                    "maxLength": MAX_ENV_NAME_LENGTH,
                    "pattern": "^[A-Za-z_][A-Za-z0-9_]*$",
                },
                "additionalProperties": {
                    "type": "string",
                    "maxLength": MAX_ENV_VALUE_BYTES,
                },
            },
            "format": {"type": "string", "const": SPEC_FORMAT},
            "setup": {
                "type": "array",
                "maxItems": MAX_SETUP_FILES,
                "items": _content_schema(with_path=True),
            },
            "stdin": {
                "anyOf": [
                    {"type": "null"},
                    _content_schema(with_path=False),
                ]
            },
            "timeout_seconds": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_TIMEOUT_SECONDS,
            },
        },
        "required": sorted(_TOP_KEYS),
        "additionalProperties": False,
    }
    return {
        "type": "array",
        "minItems": 0,
        "maxItems": MAX_BATCH_SPECS,
        "items": spec,
    }


# ---------- seed specs ----------

SEED_NO_ARGS = ProbeSpec()
SEED_HELP_LONG = ProbeSpec(args=("--help",))
SEED_HELP_SHORT = ProbeSpec(args=("-h",))
SEED_VERSION = ProbeSpec(args=("--version",))
SEED_EMPTY_STDIN = ProbeSpec(stdin=b"")
SEED_ONE_LINE_STDIN = ProbeSpec(stdin=b"hello\n")
SEED_SPECS: tuple[ProbeSpec, ...] = (
    SEED_NO_ARGS,
    SEED_HELP_LONG,
    SEED_HELP_SHORT,
    SEED_VERSION,
    SEED_EMPTY_STDIN,
    SEED_ONE_LINE_STDIN,
)
"""The fixed, task-agnostic seed survey, in run order."""


__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "DENIED_ARGUMENT_ROOTS",
    "DENIED_ENV_NAMES",
    "DENIED_ENV_PREFIXES",
    "MAX_ARGS",
    "MAX_ARG_BYTES",
    "MAX_BATCH_DOCUMENT_BYTES",
    "MAX_BATCH_SPECS",
    "MAX_CAPTURES",
    "MAX_ENV_NAME_LENGTH",
    "MAX_ENV_VALUE_BYTES",
    "MAX_ENV_VARS",
    "MAX_INPUT_BYTES",
    "MAX_PATH_BYTES",
    "MAX_PATH_COMPONENTS",
    "MAX_PATH_COMPONENT_BYTES",
    "MAX_SETUP_FILES",
    "MAX_SPEC_DOCUMENT_BYTES",
    "MAX_TIMEOUT_SECONDS",
    "OBJECT_MAGICS",
    "RESERVED_COMPONENTS",
    "SEED_EMPTY_STDIN",
    "SEED_HELP_LONG",
    "SEED_HELP_SHORT",
    "SEED_NO_ARGS",
    "SEED_ONE_LINE_STDIN",
    "SEED_SPECS",
    "SEED_VERSION",
    "SPEC_FORMAT",
    "TARGET_NAME",
    "WORKING_DIRECTORY",
    "ProbeSpec",
    "ProbeSpecError",
    "SetupFile",
    "batch_response_schema",
    "check_argument",
    "check_env_name",
    "check_relative_path",
    "parse_batch",
    "parse_spec",
    "serialise_batch",
    "spec_from_payload",
]
