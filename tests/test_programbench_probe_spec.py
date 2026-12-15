# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.probe_spec``.

Pure validation over invented specs. No process, no container, no model.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from typing import Any

import pytest

from crucible.products.programbench.probe_spec import (
    DEFAULT_TIMEOUT_SECONDS,
    MAX_ARG_BYTES,
    MAX_ARGS,
    MAX_BATCH_DOCUMENT_BYTES,
    MAX_BATCH_SPECS,
    MAX_CAPTURES,
    MAX_ENV_VALUE_BYTES,
    MAX_ENV_VARS,
    MAX_INPUT_BYTES,
    MAX_SETUP_FILES,
    MAX_SPEC_DOCUMENT_BYTES,
    MAX_TIMEOUT_SECONDS,
    SEED_SPECS,
    SPEC_FORMAT,
    ProbeSpec,
    ProbeSpecError,
    SetupFile,
    batch_response_schema,
    check_argument,
    check_env_name,
    check_relative_path,
    parse_batch,
    parse_spec,
    serialise_batch,
    spec_from_payload,
)


def _doc(**fields: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"format": SPEC_FORMAT}
    payload.update(fields)
    return payload


def _parse(**fields: Any) -> ProbeSpec:
    return parse_spec(json.dumps(_doc(**fields)))


# ---------- canonical form and hashing ----------


_SEED_HASHES = (
    "4e7cef44b3e52c217480d782d3d3e728c60869b260a872ed7e435ba4aa4c86ef",
    "99f649f5af64fd44ce8a95205a1f708edfb066bf04b5c0dc736f86c145fa0707",
    "31c494b705a0d7dc0e6c3d6c7bcb45036b76bcb4cab93921c3e07d379717e97c",
    "58e7683834aa3bafe38c36c71bac0b937d059efdb3a765bf81eebd7c64906b1a",
    "4e3bc822219f7a9279efde4297bd931031555dd18a26e47cf85714c28ed7dffd",
    "dc6c9757ef95d2f6c7ca3bf907907fc2d62be988ed177d21b865c738fa4d3e91",
)


def test_seed_specs_are_pinned_in_order():
    assert [spec.spec_hash for spec in SEED_SPECS] == list(_SEED_HASHES)
    assert len(set(_SEED_HASHES)) == 6
    no_args, help_long, help_short, version, empty_stdin, one_line = SEED_SPECS
    assert no_args.args == () and no_args.stdin is None
    assert help_long.args == ("--help",)
    assert help_short.args == ("-h",)
    assert version.args == ("--version",)
    assert empty_stdin.args == () and empty_stdin.stdin == b""
    assert one_line.stdin is not None and one_line.stdin.endswith(b"\n")
    assert one_line.stdin.count(b"\n") == 1


def test_canonical_bytes_write_every_default():
    assert SEED_SPECS[0].canonical_bytes() == (
        b'{"args":[],"capture":[],"env":{},"format":"'
        + SPEC_FORMAT.encode()
        + b'","setup":[],"stdin":null,"timeout_seconds":10}'
    )


def test_omitted_keys_take_defaults_and_hash_like_explicit_ones():
    short = parse_spec(json.dumps({"format": SPEC_FORMAT}))
    assert short == SEED_SPECS[0]
    assert short.timeout_seconds == DEFAULT_TIMEOUT_SECONDS
    assert short.spec_hash == SEED_SPECS[0].spec_hash


def test_round_trip_is_byte_identical():
    spec = ProbeSpec.build(
        args=("--mode=fast", "inputé.txt"),
        stdin=b"\xff\x00binary",
        setup={"dir/b.txt": "ünïcode\n".encode(), "a.bin": b"\x80\x81"},
        env={"LC_ALL": "C", "COLUMNS": "80"},
        capture=("out.txt", "dir/b.txt"),
        timeout_seconds=30,
    )
    raw = spec.canonical_bytes()
    assert "é".encode() in raw  # non-ASCII is not escaped
    again = parse_spec(raw, canonical=True)
    assert again == spec
    assert again.canonical_bytes() == raw
    assert parse_spec(raw.decode("utf-8"), canonical=True) == spec
    payload = json.loads(raw)
    assert payload["stdin"]["encoding"] == "base64"
    assert [item["path"] for item in payload["setup"]] == ["a.bin", "dir/b.txt"]
    assert payload["setup"][1]["encoding"] == "text"
    assert payload["capture"] == ["dir/b.txt", "out.txt"]


def test_equal_content_in_either_encoding_gives_one_hash():
    text = _parse(stdin={"content": "abc", "encoding": "text"})
    b64 = _parse(stdin={"content": base64.b64encode(b"abc").decode(), "encoding": "base64"})
    assert text == b64
    assert text.spec_hash == b64.spec_hash


def test_order_of_lists_does_not_change_the_hash():
    left = _parse(capture=["b", "a"], setup=[
        {"path": "y", "content": "1", "encoding": "text"},
        {"path": "x", "content": "2", "encoding": "text"},
    ])
    right = _parse(capture=["a", "b"], setup=[
        {"path": "x", "content": "2", "encoding": "text"},
        {"path": "y", "content": "1", "encoding": "text"},
    ])
    assert left.spec_hash == right.spec_hash


def test_canonical_mode_refuses_non_canonical_bytes():
    raw = SEED_SPECS[1].canonical_bytes()
    with pytest.raises(ProbeSpecError, match="canonical"):
        parse_spec(raw.replace(b",", b", "), canonical=True)
    with pytest.raises(ProbeSpecError, match="canonical"):
        parse_spec(json.dumps({"format": SPEC_FORMAT}), canonical=True)
    b64 = json.dumps(
        _doc(args=[], capture=[], env={}, setup=[], timeout_seconds=10,
             stdin={"content": "YWJj", "encoding": "base64"}),
        sort_keys=True, separators=(",", ":"),
    )
    with pytest.raises(ProbeSpecError, match="canonical"):
        parse_spec(b64, canonical=True)


# ---------- JSON-level refusals ----------


@pytest.mark.parametrize(
    ("text", "rule"),
    [
        ('{"format":"x","format":"y"}', "repeats a key"),
        ('{"format":"%s","timeout_seconds":NaN}' % SPEC_FORMAT, "NaN"),
        ('{"format":"%s","timeout_seconds":Infinity}' % SPEC_FORMAT, "NaN"),
        ('{"format":"%s","timeout_seconds":10.0}' % SPEC_FORMAT, "fraction"),
        ('{"format":"%s","timeout_seconds":1e1}' % SPEC_FORMAT, "fraction"),
        ('{"format":"%s","timeout_seconds":true}' % SPEC_FORMAT, "integer"),
        ('{"format":"%s"' % SPEC_FORMAT, "not valid JSON"),
        ("[]", "JSON object"),
        ('{"format":"other"}', "format"),
        ('{"format":"%s","extra":1}' % SPEC_FORMAT, "unknown key"),
    ],
)
def test_json_level_refusals(text: str, rule: str):
    with pytest.raises(ProbeSpecError, match=rule):
        parse_spec(text)


def test_size_ceiling_applies_before_parsing():
    with pytest.raises(ProbeSpecError, match="exceeds"):
        parse_spec(b" " * (MAX_SPEC_DOCUMENT_BYTES + 1))
    with pytest.raises(ProbeSpecError, match="exceeds"):
        parse_spec(" " * (MAX_SPEC_DOCUMENT_BYTES + 1))


def test_non_utf8_and_wrong_input_types_are_refused():
    with pytest.raises(ProbeSpecError, match="UTF-8"):
        parse_spec(b'{"format":"\xff"}')
    with pytest.raises(ProbeSpecError, match="str or bytes"):
        parse_spec(bytearray(b"{}"))  # type: ignore[arg-type]
    with pytest.raises(ProbeSpecError, match="UTF-8"):
        parse_spec('{"format":"\\ud800"}'.encode().decode("unicode_escape"))


def test_deep_nesting_is_refused_without_a_crash():
    with pytest.raises(ProbeSpecError):
        parse_spec("[" * 100000 + "]" * 100000)


def test_error_messages_do_not_echo_content():
    secret = "zz-private-marker-zz"
    for doc in (
        _doc(args=["/proc/" + secret]),
        _doc(env={"LD_" + secret.upper().replace("-", "_"): "1"}),
        _doc(setup=[{"path": "../" + secret, "content": "", "encoding": "text"}]),
        _doc(**{secret: 1}),
    ):
        with pytest.raises(ProbeSpecError) as caught:
            parse_spec(json.dumps(doc))
        assert secret not in str(caught.value).lower()


# ---------- args ----------


def test_argument_limits():
    assert _parse(args=["a"] * MAX_ARGS).args == ("a",) * MAX_ARGS
    with pytest.raises(ProbeSpecError, match="more than"):
        _parse(args=["a"] * (MAX_ARGS + 1))
    assert _parse(args=["é" * (MAX_ARG_BYTES // 2)]).args
    with pytest.raises(ProbeSpecError, match="exceeds"):
        _parse(args=["é" * (MAX_ARG_BYTES // 2) + "x"])
    with pytest.raises(ProbeSpecError, match="NUL"):
        _parse(args=["a\0b"])
    with pytest.raises(ProbeSpecError, match="must be a string"):
        _parse(args=[1])
    with pytest.raises(ProbeSpecError, match="must be a list"):
        _parse(args="--help")


@pytest.mark.parametrize(
    "arg",
    [
        "/proc/self/mem",
        "/proc",
        "/sys/kernel",
        "/dev/stdin",
        "/opt/x/executable",
        "//proc/self",
        "/tmp/../proc/1",
        "../../../../../../proc/self/exe",
        "../dev/null",
        "--file=/opt/thing",
        "--in=../proc/x",
        "key=/sys",
        "executable",
        "./executable",
        ".//executable",
        "a/../executable",
        "./executable/",
        "/workspace/executable",
        "../workspace/./executable",
        "--path=./executable",
        ".git",
        "sub/.git/config",
        "--repo=.git",
        # The driver's working directory is <scratch>/workspace and the target
        # link is executable inside it, so every path ending in the target's
        # name is refused, whatever directory it names first (a pristine link
        # to "." can make any directory the working directory).
        "dir/executable",
        "../workspace2/executable",
        "../workspace/executable",
        "../work/executable",
        "/workspace/workspace/executable",
        "/srv/scratch/workspace/executable",
        "--in=../workspace/executable",
        # '..' after a name is refused: a link to "." adds a lexical level but
        # no real one, so the lexical result would be wrong.
        "s/s/s/../../../../opt/x",
        "a/../b",
        "--in=x/../../proc/1",
    ],
)
def test_denied_arguments(arg: str):
    with pytest.raises(ProbeSpecError):
        check_argument(arg, label="args[0]")


@pytest.mark.parametrize(
    "arg",
    [
        "",
        "-",
        "--help",
        "Executable",
        "EXECUTABLE",
        "executables",
        "my-executable",
        "executable/x",
        "/usr/share/doc",
        "/tmp/proc",
        "proc/self",
        "../home/x",
        "../../x",
        "--level=3",
        ".gitignore",
        "a.git/b",
        "-o/opt",  # glued short options are not parsed (a documented gap)
    ],
)
def test_allowed_arguments(arg: str):
    assert check_argument(arg, label="args[0]") == arg


# ---------- stdin and setup ----------


def test_stdin_absent_empty_and_content_are_distinct():
    absent = _parse()
    empty = _parse(stdin={"content": "", "encoding": "text"})
    filled = _parse(stdin={"content": "x\n", "encoding": "text"})
    assert absent.stdin is None and empty.stdin == b"" and filled.stdin == b"x\n"
    assert len({absent.spec_hash, empty.spec_hash, filled.spec_hash}) == 3


@pytest.mark.parametrize(
    "stdin",
    [
        {"content": "x"},
        {"content": "x", "encoding": "hex"},
        {"content": 1, "encoding": "text"},
        {"content": "!!", "encoding": "base64"},
        {"content": "YWJ", "encoding": "base64"},
        {"content": "YWI=", "encoding": "base64", "extra": 1},
        {"content": "YR==", "encoding": "base64"},  # non-zero padding bits
        "text",
    ],
)
def test_malformed_content_objects(stdin: Any):
    with pytest.raises(ProbeSpecError):
        _parse(stdin=stdin)


def test_input_ceiling_counts_stdin_and_setup_together():
    half = MAX_INPUT_BYTES // 2
    ok = _parse(
        stdin={"content": "a" * half, "encoding": "text"},
        setup=[{"path": "f", "content": "b" * half, "encoding": "text"}],
    )
    assert ok.stdin is not None
    with pytest.raises(ProbeSpecError, match="exceed"):
        _parse(
            stdin={"content": "a" * half, "encoding": "text"},
            setup=[{"path": "f", "content": "b" * (half + 1), "encoding": "text"}],
        )


def test_setup_file_count_limit():
    files = [{"path": f"f{index}", "content": "", "encoding": "text"} for index in range(MAX_SETUP_FILES)]
    assert len(_parse(setup=files).setup) == MAX_SETUP_FILES
    files.append({"path": "extra", "content": "", "encoding": "text"})
    with pytest.raises(ProbeSpecError, match="more than"):
        _parse(setup=files)


@pytest.mark.parametrize(
    "magic",
    [
        b"\x7fELF\x02\x01",
        b"\xfe\xed\xfa\xce",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xcf\xfa\xed\xfe",
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
        b"\xca\xfe\xba\xbf",
        b"\xbf\xba\xfe\xca",
        b"MZ\x90\x00",
        b"!<arch>\nfile",
        b"!<thin>\n",
    ],
)
def test_object_file_magic_is_refused_in_setup_and_stdin(magic: bytes):
    encoded = {"content": base64.b64encode(magic).decode(), "encoding": "base64"}
    try:
        magic.decode("utf-8")
        encoded = {"content": magic.decode("utf-8"), "encoding": "text"}
    except UnicodeDecodeError:
        pass
    with pytest.raises(ProbeSpecError, match="magic"):
        _parse(setup=[{"path": "f", **encoded}])
    with pytest.raises(ProbeSpecError, match="magic"):
        _parse(stdin=encoded)


def test_content_near_a_magic_is_allowed():
    assert _parse(stdin={"content": " MZ", "encoding": "text"}).stdin == b" MZ"
    assert _parse(stdin={"content": "ELF", "encoding": "text"}).stdin == b"ELF"
    assert _parse(stdin={"content": "!<arch", "encoding": "text"}).stdin == b"!<arch"


def test_setup_refuses_keys_beyond_the_closed_set():
    with pytest.raises(ProbeSpecError, match="keys differ"):
        _parse(setup=[{"path": "f", "content": "", "encoding": "text", "executable": True}])
    with pytest.raises(ProbeSpecError, match="keys differ"):
        _parse(setup=[{"path": "f", "content": "", "encoding": "text", "symlink": "g"}])


def test_setup_paths_repeat_or_nest():
    with pytest.raises(ProbeSpecError, match="repeats"):
        _parse(setup=[
            {"path": "f", "content": "", "encoding": "text"},
            {"path": "f", "content": "x", "encoding": "text"},
        ])
    with pytest.raises(ProbeSpecError, match="below another"):
        _parse(setup=[
            {"path": "d", "content": "", "encoding": "text"},
            {"path": "d/f", "content": "", "encoding": "text"},
        ])


# ---------- paths ----------


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/abs",
        "/workspace/x",
        "..",
        "../x",
        "a/../b",
        "a/../executable",
        ".",
        "./a",
        "a/.",
        "a//b",
        "a/",
        "a\\b",
        "a\0b",
        "a\nb",
        "a\x7fb",
        ".git",
        "x/.git/config",
        ".pb",
        ".pb/obs",
        "executable",
        "./executable",
        ".//executable",
        "executable/x",
        "a" * 256,
        "/".join(["d"] * 33),
        ("abcdefgh/" * 114) + "x",
    ],
)
def test_refused_relative_paths(path: str):
    with pytest.raises(ProbeSpecError):
        check_relative_path(path, label="path")


@pytest.mark.parametrize(
    "path",
    ["a", "a/b/c.txt", "Executable", "EXECUTABLE", "dir/executable", ".gitignore", ".pbx", "a b", "ü"],
)
def test_allowed_relative_paths(path: str):
    assert check_relative_path(path, label="path") == path


def test_path_must_be_a_string():
    with pytest.raises(ProbeSpecError, match="string"):
        check_relative_path(1, label="path")
    with pytest.raises(ProbeSpecError, match="string"):
        _parse(capture=[1])
    with pytest.raises(ProbeSpecError, match="wrong type"):
        _parse(capture=[1, "a"])


def test_capture_limits_and_duplicates():
    assert len(_parse(capture=[f"c{index}" for index in range(MAX_CAPTURES)]).capture) == MAX_CAPTURES
    with pytest.raises(ProbeSpecError, match="more than"):
        _parse(capture=[f"c{index}" for index in range(MAX_CAPTURES + 1)])
    with pytest.raises(ProbeSpecError, match="repeat"):
        _parse(capture=["a", "a"])
    with pytest.raises(ProbeSpecError, match="must be a list"):
        _parse(capture="a")


# ---------- env ----------


@pytest.mark.parametrize(
    "name",
    [
        "LD_PRELOAD",
        "LD_AUDIT",
        "LD_LIBRARY_PATH",
        "GLIBC_TUNABLES",
        "MALLOC_CHECK_",
        "MALLOC_PERTURB_",
        "DYLD_INSERT_LIBRARIES",
        "GCONV_PATH",
        "LOCPATH",
        "NLSPATH",
        "ASAN_OPTIONS",
        "UBSAN_OPTIONS",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PERL5LIB",
        "PERL5OPT",
        "PERLLIB",
        "RUBYOPT",
        "RUBYLIB",
        "NODE_OPTIONS",
        "JAVA_TOOL_OPTIONS",
        "_JAVA_OPTIONS",
        "JDK_JAVA_OPTIONS",
        "CLASSPATH",
        "LUA_INIT",
        "TCLLIBPATH",
        "PHPRC",
        "GHCRTS",
        "BASH_ENV",
        "ENV",
        "IFS",
        "PS4",
        "SHELLOPTS",
        "PATH",
        "HOME",
        "TMPDIR",
        "PWD",
        "EDITOR",
        "PAGER",
        "LESSOPEN",
        "GIT_DIR",
        "XDG_CONFIG_HOME",
        "TERMINFO",
        # Variables that make a runtime or a linked library load code or a
        # configuration file the spec chooses.
        "OPENSSL_CONF",
        "OPENSSL_ENGINES",
        "OPENSSL_MODULES",
        "GIO_EXTRA_MODULES",
        "GIO_MODULE_DIR",
        "GST_PLUGIN_PATH",
        "QT_PLUGIN_PATH",
        "GTK_PATH",
        "SASL_PATH",
        "ERL_AFLAGS",
        "ERL_FLAGS",
        "DOTNET_STARTUP_HOOKS",
        "CORECLR_PROFILER_PATH",
        "JULIA_LOAD_PATH",
        "R_PROFILE_USER",
        "GUILE_LOAD_PATH",
        "OCAMLRUNPARAM",
        "ZDOTDIR",
        "INPUTRC",
        "VIMINIT",
        "EXINIT",
        "GMON_OUT_PREFIX",
        "GOFLAGS",
        "TEXTDOMAINDIR",
    ],
)
def test_denied_environment_names(name: str):
    with pytest.raises(ProbeSpecError, match="denied"):
        check_env_name(name, label="env")


@pytest.mark.parametrize(
    "name",
    ["LANG", "LC_ALL", "TERM", "TZ", "COLUMNS", "NO_COLOR", "RUST_BACKTRACE", "ld_preload", "path", "X1"],
)
def test_allowed_environment_names(name: str):
    assert check_env_name(name, label="env") == name


@pytest.mark.parametrize("name", ["", "1A", "A-B", "A=B", "A B", "A\0", "Ä", "A" * 129, 5])
def test_invalid_environment_names(name: Any):
    with pytest.raises(ProbeSpecError):
        check_env_name(name, label="env")


def test_environment_values_and_count():
    assert _parse(env={"LANG": ""}).env == (("LANG", ""),)
    with pytest.raises(ProbeSpecError, match="NUL"):
        _parse(env={"LANG": "a\0"})
    with pytest.raises(ProbeSpecError, match="exceeds"):
        _parse(env={"LANG": "x" * (MAX_ENV_VALUE_BYTES + 1)})
    with pytest.raises(ProbeSpecError, match="must be a string"):
        _parse(env={"LANG": 1})
    with pytest.raises(ProbeSpecError, match="must be an object"):
        _parse(env=[["LANG", "C"]])
    many = {f"V{index}": "" for index in range(MAX_ENV_VARS + 1)}
    with pytest.raises(ProbeSpecError, match="more than"):
        _parse(env=many)


@pytest.mark.parametrize(
    "env",
    [
        {"TZ": ":/opt/pb-ref/executable"},
        {"TZ": "../../x"},
        {"LC_ALL": "/proc/self"},
        {"LANG": "de/x"},
        {"LANGUAGE": "de:../x"},
        {"MYPROG_CONFIG": "/opt/pb-ref/executable"},
        {"MYPROG_PATH": "/usr/lib:/proc/self/mem"},
        {"MYPROG_FILE": "--in=../work/executable"},
        {"MYPROG_FILE": "a/../../dev/null"},
        {"MYPROG_REPO": ".git/config"},
    ],
)
def test_environment_values_follow_the_argument_path_rules(env: dict[str, str]):
    with pytest.raises(ProbeSpecError, match="env"):
        _parse(env=env)
    with pytest.raises(ProbeSpecError):
        ProbeSpec.build(env=env)


@pytest.mark.parametrize(
    "env",
    [
        {"TZ": "America/New_York"},
        {"TZ": "UTC0"},
        {"LANG": "C.UTF-8"},
        {"LANGUAGE": "de:en"},
        {"MYPROG_FILE": "/tmp/x"},
        {"MYPROG_PATH": "/usr/lib:/usr/local/lib"},
        {"COLUMNS": "80"},
    ],
)
def test_plain_environment_values_are_allowed(env: dict[str, str]):
    assert dict(_parse(env=env).env) == env


# ---------- timeout ----------


def test_timeout_range():
    assert _parse(timeout_seconds=1).timeout_seconds == 1
    assert _parse(timeout_seconds=MAX_TIMEOUT_SECONDS).timeout_seconds == MAX_TIMEOUT_SECONDS
    for value in (0, -1, MAX_TIMEOUT_SECONDS + 1):
        with pytest.raises(ProbeSpecError, match="from 1 to"):
            _parse(timeout_seconds=value)
    with pytest.raises(ProbeSpecError, match="integer"):
        _parse(timeout_seconds="10")


# ---------- direct construction ----------


def test_direct_construction_is_validated():
    with pytest.raises(ProbeSpecError, match="tuple"):
        ProbeSpec(args=["--help"])  # type: ignore[arg-type]
    with pytest.raises(ProbeSpecError, match="sorted"):
        ProbeSpec(capture=("b", "a"))
    with pytest.raises(ProbeSpecError, match="sorted"):
        ProbeSpec(env=(("B", "1"), ("A", "2")))
    with pytest.raises(ProbeSpecError, match="bytes"):
        ProbeSpec(stdin="text")  # type: ignore[arg-type]
    with pytest.raises(ProbeSpecError, match="integer"):
        ProbeSpec(timeout_seconds=True)
    with pytest.raises(ProbeSpecError, match="SetupFile"):
        ProbeSpec(setup=(("a", b""),))  # type: ignore[arg-type]
    with pytest.raises(ProbeSpecError, match="bytes"):
        SetupFile("a", bytearray(b"x"))  # type: ignore[arg-type]


def test_spec_from_payload_requires_an_object():
    with pytest.raises(ProbeSpecError, match="JSON object"):
        spec_from_payload([])


# ---------- batches ----------


def test_batch_round_trip():
    raw = serialise_batch(SEED_SPECS)
    assert parse_batch(raw, canonical=True) == SEED_SPECS
    assert raw == b"[" + b",".join(spec.canonical_bytes() for spec in SEED_SPECS) + b"]"


def test_batch_refusals():
    with pytest.raises(ProbeSpecError, match="no spec"):
        parse_batch("[]")
    with pytest.raises(ProbeSpecError, match="JSON list"):
        parse_batch("{}")
    with pytest.raises(ProbeSpecError, match="same spec hash"):
        parse_batch(serialise_batch(SEED_SPECS[:1])[:-1] + b"," + SEED_SPECS[0].canonical_bytes() + b"]")
    with pytest.raises(ProbeSpecError, match="same spec hash"):
        serialise_batch((SEED_SPECS[0], SEED_SPECS[0]))
    too_many = [ProbeSpec(args=(f"a{index}",)) for index in range(MAX_BATCH_SPECS + 1)]
    with pytest.raises(ProbeSpecError, match="more than"):
        serialise_batch(too_many)
    with pytest.raises(ProbeSpecError, match="more than"):
        parse_batch(json.dumps([spec.to_payload() for spec in too_many]))
    with pytest.raises(ProbeSpecError, match="exceeds"):
        parse_batch(b" " * (MAX_BATCH_DOCUMENT_BYTES + 1))
    with pytest.raises(ProbeSpecError, match=r"batch\[1\]"):
        parse_batch(json.dumps([_doc(), _doc(args=["/proc/x"])]))
    with pytest.raises(ProbeSpecError, match="canonical"):
        parse_batch(json.dumps([_doc()]), canonical=True)


# ---------- response schema ----------


def _schema_validator() -> Any:
    jsonschema = pytest.importorskip("jsonschema")
    schema = batch_response_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def _payloads(count: int) -> list[dict[str, Any]]:
    return [ProbeSpec(args=(f"a{index}",)).to_payload() for index in range(count)]


def _without(payload: dict[str, Any], key: str) -> dict[str, Any]:
    return {name: value for name, value in payload.items() if name != key}


def _text_block(content: str) -> dict[str, str]:
    return {"content": content, "encoding": "text"}


# Each entry breaks one rule the schema states; parse_batch refuses each too.
_SCHEMA_VIOLATIONS: list[tuple[str, Callable[[dict[str, Any]], Any]]] = [
    ("too many args", lambda p: {**p, "args": [f"x{i}" for i in range(MAX_ARGS + 1)]}),
    ("long arg", lambda p: {**p, "args": ["a" * (MAX_ARG_BYTES + 1)]}),
    ("arg not a string", lambda p: {**p, "args": [1]}),
    ("args not a list", lambda p: {**p, "args": "x"}),
    ("extra key", lambda p: {**p, "extra": 1}),
    ("missing env", lambda p: _without(p, "env")),
    ("missing format", lambda p: _without(p, "format")),
    ("wrong format", lambda p: {**p, "format": "other"}),
    ("timeout zero", lambda p: {**p, "timeout_seconds": 0}),
    ("timeout high", lambda p: {**p, "timeout_seconds": MAX_TIMEOUT_SECONDS + 1}),
    ("timeout bool", lambda p: {**p, "timeout_seconds": True}),
    ("timeout string", lambda p: {**p, "timeout_seconds": "10"}),
    ("stdin encoding", lambda p: {**p, "stdin": {"content": "", "encoding": "hex"}}),
    ("stdin extra key", lambda p: {**p, "stdin": {**_text_block(""), "x": 1}}),
    ("stdin missing content", lambda p: {**p, "stdin": {"encoding": "text"}}),
    ("stdin a string", lambda p: {**p, "stdin": "hello"}),
    (
        "too many setup files",
        lambda p: {
            **p,
            "setup": [{"path": f"f{i:03d}", **_text_block("")} for i in range(MAX_SETUP_FILES + 1)],
        },
    ),
    ("setup missing path", lambda p: {**p, "setup": [_text_block("x")]}),
    ("setup empty path", lambda p: {**p, "setup": [{"path": "", **_text_block("x")}]}),
    ("setup long path", lambda p: {**p, "setup": [{"path": "a" * 1025, **_text_block("x")}]}),
    ("too many env", lambda p: {**p, "env": {f"V{i:02d}": "x" for i in range(MAX_ENV_VARS + 1)}}),
    ("env bad name", lambda p: {**p, "env": {"A-B": "x"}}),
    ("env long name", lambda p: {**p, "env": {"A" * 129: "x"}}),
    ("env value type", lambda p: {**p, "env": {"MYVAR": 1}}),
    ("env long value", lambda p: {**p, "env": {"MYVAR": "v" * (MAX_ENV_VALUE_BYTES + 1)}}),
    ("env a list", lambda p: {**p, "env": []}),
    ("too many captures", lambda p: {**p, "capture": [f"c{i}" for i in range(MAX_CAPTURES + 1)]}),
    ("capture repeat", lambda p: {**p, "capture": ["a", "a"]}),
    ("capture empty", lambda p: {**p, "capture": [""]}),
    ("capture long", lambda p: {**p, "capture": ["c" * 1025]}),
    ("not an object", lambda p: [p]),
]


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def test_response_schema_states_the_module_limits():
    schema = batch_response_schema()
    assert schema["type"] == "array"
    assert schema["minItems"] == 0
    assert schema["maxItems"] == MAX_BATCH_SPECS
    spec = schema["items"]
    assert isinstance(spec, dict)
    assert spec["additionalProperties"] is False
    assert sorted(spec["required"]) == sorted(SEED_SPECS[0].to_payload())
    properties = spec["properties"]
    assert properties["format"]["const"] == SPEC_FORMAT
    assert properties["args"]["maxItems"] == MAX_ARGS
    assert properties["args"]["items"]["maxLength"] == MAX_ARG_BYTES
    assert properties["setup"]["maxItems"] == MAX_SETUP_FILES
    assert properties["env"]["maxProperties"] == MAX_ENV_VARS
    assert properties["env"]["additionalProperties"]["maxLength"] == MAX_ENV_VALUE_BYTES
    assert properties["capture"]["maxItems"] == MAX_CAPTURES
    assert properties["timeout_seconds"]["minimum"] == 1
    assert properties["timeout_seconds"]["maximum"] == MAX_TIMEOUT_SECONDS
    # A plain JSON value, and a fresh one on each call.
    assert json.loads(json.dumps(schema)) == schema
    properties["args"]["maxItems"] = 0
    assert batch_response_schema()["items"]["properties"]["args"]["maxItems"] == MAX_ARGS


def test_response_schema_accepts_an_empty_answer_that_parse_batch_refuses():
    validator = _schema_validator()
    assert validator.is_valid([])
    with pytest.raises(ProbeSpecError, match="no spec"):
        parse_batch("[]")


def test_response_schema_accepts_every_seed_and_varied_specs():
    validator = _schema_validator()
    varied = ProbeSpec.build(
        args=("--x=1", "ü"),
        stdin=b"\xff\xfe",
        setup={"a/b.txt": b"text\n", "raw.bin": b"\xff"},
        env={"LC_ALL": "C", "TZ": "UTC"},
        capture=("out.txt", "a/b.txt"),
        timeout_seconds=MAX_TIMEOUT_SECONDS,
    )
    batch = [spec.to_payload() for spec in (*SEED_SPECS, varied)]
    assert validator.is_valid(batch)
    assert len(parse_batch(_dump(batch), canonical=True)) == len(batch)


@pytest.mark.parametrize("length", range(1, MAX_BATCH_SPECS + 1))
def test_response_schema_and_parse_batch_agree_for_every_length(length: int):
    validator = _schema_validator()
    valid = _payloads(length)
    assert validator.is_valid(valid)
    assert len(parse_batch(_dump(valid), canonical=True)) == length
    for name, breaks in _SCHEMA_VIOLATIONS:
        invalid = valid[:-1] + [breaks(valid[-1])]
        assert not validator.is_valid(invalid), name
        # The schema describes canonical specs, every key written out.
        with pytest.raises(ProbeSpecError):
            parse_batch(_dump(invalid), canonical=True)
            pytest.fail(name)
    # One spec too many is refused by both.
    over = _payloads(MAX_BATCH_SPECS + 1)
    assert not validator.is_valid(over)
    with pytest.raises(ProbeSpecError, match="more than"):
        parse_batch(_dump(over))
