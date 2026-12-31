#!/usr/bin/env python3
"""
Pure-stdlib runtime validation, path safety, release integrity, PNG structural
verification, and atomic dir_fd publishing guards for the d = 483 SIC-POVM
repository.
"""
import sys

sys.dont_write_bytecode = True

import errno
import hashlib
import io
import json
import math
import os
import re
import secrets
import stat
import struct
import unicodedata
import zlib
from fractions import Fraction
from pathlib import Path

MAX_ALLOWED_DIGITS = 10_000
MAX_ALLOWED_EXP = 10_000
MAX_TEXT_BYTES = 16 * 1024 * 1024
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_PNG_BYTES = 16 * 1024 * 1024
MAX_PNG_PIXELS = 16_000_000
MAX_PNG_DECOMPRESSED_BYTES = 64 * 1024 * 1024
CANONICAL_PNG_SIZE = (1596, 980)
CANONICAL_PNG_MAX_BYTES = 150_000

EXPECTED_ORCID = "0009-0002-3379-4540"
EXPECTED_CREATOR_NAME = "Lyle, Wayde"

PINNED_NON_PNG_SHA256 = {
    ".gitignore": "00256b4fddd74373bd31f7726469936deee31f171515a2e0e1b2364a5c543223",
    ".zenodo.json": "d20fe41ce9ba9fbb56d17a4530b121cb645a53023767890a0428134ada8fd94d",
    "LICENSE": "87139eeaa93ec7b45b301588027b7eac36bbdf2a43389ce15e93724649624c5b",
    "README.md": "7e8d5f5c11c46e01fb0926ed48effc8a0f9a0868c35e7fde0c6a6f561328732e",
    "requirements.txt": "8729270a287968d3dd65693c3e5441c48af31ab31560a773f859a767c636c2d5",
    "witnesses/seed23.json": "65ee1fc2677ddc2c31b7dae76963818468e27af956ae5aea77977bb1eb4b52bc",
    "witnesses/sic483.json": "858e8262945d3bf17d7f9b37383cc0b1a9c73afa866afc98a82faa47c2189112",
    "witnesses/sic483_second.json": "36f32966f216d31590dda099737ab067c1db4bc23325482f1785db3fd22334ba",
}

PINNED_CANONICAL_PNG_SHA256 = (
    "53c543684026610af641e936241cd1b67d0df2a9e4055a8efd8cba91cb0afb52"
)

EXPECTED_MANIFEST_FILES = frozenset(
    {
        ".gitignore",
        ".zenodo.json",
        "LICENSE",
        "README.md",
        "figures/diagnostic.png",
        "figures/make_diagnostic.py",
        "requirements.txt",
        "verification/alignment.py",
        "verification/clean_audit.py",
        "verification/compare.py",
        "verification/integers.py",
        "verification/release_guard.py",
        "witnesses/seed23.json",
        "witnesses/sic483.json",
        "witnesses/sic483_second.json",
    }
)

EXPECTED_REPO_FILES = frozenset(set(EXPECTED_MANIFEST_FILES) | {"SHA256SUMS"})
EXPECTED_REPO_DIRS = frozenset({"figures", "verification", "witnesses"})

DECIMAL_TOKEN_RE = re.compile(
    r"\A(-?)(0|[1-9][0-9]*)(?:\.([0-9]+))?(?:[eE]([+-]?[0-9]+))?\Z"
)
INT_TOKEN_RE = re.compile(r"\A(-?)(0|[1-9][0-9]*)\Z")
FRACTION_TOKEN_RE = re.compile(
    r"\A(-?(?:0|[1-9][0-9]*))/([1-9][0-9]*)\Z"
)
SHA256_LINE_RE = re.compile(r"\A([0-9a-f]{64})  ([^\x00\r\n]+)\Z")
ORCID_RE = re.compile(r"\A([0-9]{4})-([0-9]{4})-([0-9]{4})-([0-9]{3})([0-9X])\Z")
GIT_HEAD_REF_RE = re.compile(r"\Aref: refs/[A-Za-z0-9._/\-]+\Z")
GIT_HEAD_HEX_RE = re.compile(r"\A[0-9a-f]{40}(?:[0-9a-f]{24})?\Z")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
KNOWN_CRITICAL_PNG_CHUNKS = frozenset({b"IHDR", b"PLTE", b"IDAT", b"IEND"})
VALID_PNG_BIT_DEPTHS = {
    0: frozenset({1, 2, 4, 8, 16}),
    2: frozenset({8, 16}),
    3: frozenset({1, 2, 4, 8}),
    4: frozenset({8, 16}),
    6: frozenset({8, 16}),
}
PNG_SAMPLES_PER_PIXEL = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
ADAM7_PASSES = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)


def _require_label(name):
    if type(name) is not str or not name:
        raise TypeError("Parameter 'name' must be a non-empty str")
    return name


def require_exact_bool(val, name):
    label = _require_label(name)
    if type(val) is not bool:
        raise TypeError(f"{label} must be exact bool, got {type(val).__name__}")
    return val


def require_exact_int(val, name, *, lo=None, hi=None):
    label = _require_label(name)
    if lo is not None and type(lo) is not int:
        raise TypeError(f"{label} lower bound lo must be exact int")
    if hi is not None and type(hi) is not int:
        raise TypeError(f"{label} upper bound hi must be exact int")
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"{label} invalid bounds: lo > hi")
    if type(val) is not int:
        raise TypeError(f"{label} must be exact int, got {type(val).__name__}")
    if lo is not None and val < lo:
        raise ValueError(f"{label} must be >= {lo}")
    if hi is not None and val > hi:
        raise ValueError(f"{label} must be <= {hi}")
    return val


def require_exact_str(val, name, *, non_empty=False, max_len=None):
    label = _require_label(name)
    require_exact_bool(non_empty, "non_empty")
    if max_len is not None:
        require_exact_int(max_len, "max_len", lo=0, hi=MAX_TEXT_BYTES)
    if type(val) is not str:
        raise TypeError(f"{label} must be exact str, got {type(val).__name__}")
    if non_empty and not val:
        raise ValueError(f"{label} must be non-empty")
    if max_len is not None and len(val) > max_len:
        raise ValueError(f"{label} length exceeds {max_len}")
    return val


def require_exact_bytes(val, name, *, max_len=None):
    label = _require_label(name)
    if max_len is not None:
        require_exact_int(max_len, "max_len", lo=0, hi=MAX_PNG_DECOMPRESSED_BYTES)
    if type(val) is not bytes:
        raise TypeError(f"{label} must be exact bytes, got {type(val).__name__}")
    if max_len is not None and len(val) > max_len:
        raise ValueError(f"{label} length exceeds {max_len}")
    return val


def _to_finite_float_checked(val, label):
    if isinstance(val, bool) or type(val).__name__ == "bool_":
        raise TypeError(f"{label} must be a finite real number, not bool")
    if type(val) is int:
        check_int_digit_bound(val, 308, label)
        fval = float(val)
    elif type(val) is float:
        fval = val
    else:
        raise TypeError(
            f"{label} must be exact int or float, got {type(val).__name__}"
        )
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite")
    return fval


def require_finite_real(val, name, *, lo=None, hi=None):
    label = _require_label(name)
    lo_f = _to_finite_float_checked(lo, f"{label}.lo") if lo is not None else None
    hi_f = _to_finite_float_checked(hi, f"{label}.hi") if hi is not None else None
    if lo_f is not None and hi_f is not None and lo_f > hi_f:
        raise ValueError(f"{label} invalid real bounds: lo > hi")
    fval = _to_finite_float_checked(val, label)
    if lo_f is not None and fval < lo_f:
        raise ValueError(f"{label} must be >= {lo_f}")
    if hi_f is not None and fval > hi_f:
        raise ValueError(f"{label} must be <= {hi_f}")
    return fval


def check_int_digit_bound(val, max_digits, name="value"):
    label = _require_label(name)
    require_exact_int(val, label)
    require_exact_int(max_digits, "max_digits", lo=1, hi=MAX_ALLOWED_DIGITS)
    aval = -val if val < 0 else val
    if aval.bit_length() > max_digits * 4:
        raise ValueError(f"{label} exceeds {max_digits} base-10 digits")
    if aval >= 10**max_digits:
        raise ValueError(f"{label} exceeds {max_digits} base-10 digits")
    return val


def parse_bounded_int_str(s, *, max_digits=250, name="integer"):
    label = _require_label(name)
    require_exact_str(s, label, non_empty=True, max_len=MAX_ALLOWED_DIGITS + 2)
    require_exact_int(max_digits, "max_digits", lo=1, hi=MAX_ALLOWED_DIGITS)
    m = INT_TOKEN_RE.fullmatch(s)
    if m is None:
        raise ValueError(f"{label} is not a valid base-10 integer string")
    digits = m.group(2)
    if len(digits) > max_digits:
        raise ValueError(f"{label} exceeds {max_digits} base-10 digits")
    val = int(s)
    check_int_digit_bound(val, max_digits, label)
    return val


def parse_bounded_decimal_str(s, *, max_digits=250, max_exp=1000, name="decimal"):
    label = _require_label(name)
    require_exact_str(s, label, non_empty=True, max_len=MAX_ALLOWED_DIGITS + 32)
    require_exact_int(max_digits, "max_digits", lo=1, hi=MAX_ALLOWED_DIGITS)
    require_exact_int(max_exp, "max_exp", lo=0, hi=MAX_ALLOWED_EXP)
    m = DECIMAL_TOKEN_RE.fullmatch(s)
    if m is None:
        raise ValueError(f"{label} is not a valid decimal token")
    sign_str, int_part, frac_part, exp_part = m.groups()
    frac_digits = frac_part if frac_part is not None else ""
    total_digits = len(int_part) + len(frac_digits)
    if total_digits < 1 or total_digits > max_digits:
        raise ValueError(f"{label} mantissa exceeds {max_digits} base-10 digits")
    exp_val = 0
    if exp_part is not None:
        exp_digits = exp_part[1:] if exp_part[0] in "+-" else exp_part
        if len(exp_digits) > 6:
            raise ValueError(f"{label} exponent exceeds digit bound")
        exp_val = int(exp_part)
        if abs(exp_val) > max_exp:
            raise ValueError(f"{label} exponent exceeds +/-{max_exp}")
    return (sign_str == "-", int_part, frac_digits, exp_val)


def decimal_str_to_fraction(s, *, max_digits=250, max_exp=1000, name="decimal"):
    is_neg, int_part, frac_digits, exp_val = parse_bounded_decimal_str(
        s, max_digits=max_digits, max_exp=max_exp, name=name
    )
    mantissa_str = int_part + frac_digits
    if len(mantissa_str) > max_digits:
        raise ValueError(f"{name} mantissa exceeds {max_digits} base-10 digits")
    mantissa = int(mantissa_str)
    if is_neg:
        mantissa = -mantissa
    if mantissa == 0:
        return Fraction(0, 1)
    scale = exp_val - len(frac_digits)
    if abs(scale) > max_exp + max_digits:
        raise ValueError(f"{name} scaled exponent out of bounds")
    if scale >= 0:
        return Fraction(mantissa * (10**scale), 1)
    return Fraction(mantissa, 10 ** (-scale))


def parse_bounded_fraction_str(s, *, max_digits=250, max_exp=1000, name="fraction"):
    label = _require_label(name)
    require_exact_str(s, label, non_empty=True, max_len=2 * MAX_ALLOWED_DIGITS + 32)
    require_exact_int(max_digits, "max_digits", lo=1, hi=MAX_ALLOWED_DIGITS)
    require_exact_int(max_exp, "max_exp", lo=0, hi=MAX_ALLOWED_EXP)
    m = FRACTION_TOKEN_RE.fullmatch(s)
    if m is not None:
        num = parse_bounded_int_str(
            m.group(1), max_digits=max_digits, name=f"{label}.num"
        )
        den = parse_bounded_int_str(
            m.group(2), max_digits=max_digits, name=f"{label}.den"
        )
        if den <= 0:
            raise ValueError(f"{label} denominator must be positive")
        return Fraction(num, den)
    return decimal_str_to_fraction(
        s, max_digits=max_digits, max_exp=max_exp, name=label
    )


def _validate_strict_text_str(text, *, name="text", max_bytes=MAX_TEXT_BYTES):
    label = _require_label(name)
    require_exact_str(text, label)
    require_exact_int(max_bytes, "max_bytes", lo=0, hi=MAX_FILE_BYTES)
    if text.startswith("\ufeff") or "\ufeff" in text:
        raise ValueError(f"{label} contains UTF-8 BOM")
    if "\x00" in text:
        raise ValueError(f"{label} contains NUL character")
    if "\r" in text:
        raise ValueError(f"{label} contains CR or CRLF line ending")
    if "\x85" in text or "\u2028" in text or "\u2029" in text:
        raise ValueError(f"{label} contains forbidden Unicode line separator")
    encoded = text.encode("utf-8", errors="strict")
    if len(encoded) > max_bytes:
        raise ValueError(f"{label} exceeds {max_bytes} bytes")
    return text


def decode_strict_utf8_lf(raw, *, name="file", max_bytes=MAX_TEXT_BYTES):
    label = _require_label(name)
    require_exact_int(max_bytes, "max_bytes", lo=0, hi=MAX_FILE_BYTES)
    require_exact_bytes(raw, label, max_len=max_bytes)
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"{label} contains UTF-8 BOM")
    if b"\x00" in raw:
        raise ValueError(f"{label} contains NUL byte")
    if b"\r" in raw:
        raise ValueError(f"{label} contains CR or CRLF byte")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8") from exc
    return _validate_strict_text_str(text, name=label, max_bytes=max_bytes)


def _check_json_depth(text, max_depth, label):
    require_exact_str(text, "text")
    require_exact_int(max_depth, "max_depth", lo=1, hi=128)
    _require_label(label)
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"{label} JSON nesting depth exceeds {max_depth}")
        elif ch in "}]":
            depth -= 1
            if depth < 0:
                raise ValueError(f"{label} JSON has unmatched closing delimiter")


def _reject_duplicate_json_keys(pairs):
    out = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        out[key] = val
    return out


def _reject_json_constant(token):
    raise ValueError(f"Forbidden JSON constant: {token!r}")


def _parse_bounded_json_int(token):
    return parse_bounded_int_str(token, max_digits=64, name="json_int")


def _parse_bounded_json_float(token):
    parse_bounded_decimal_str(token, max_digits=64, max_exp=308, name="json_float")
    val = float(token)
    if not math.isfinite(val):
        raise ValueError("Non-finite JSON float")
    return val


def parse_strict_json(
    raw_or_text, *, name="json", max_bytes=MAX_JSON_BYTES, max_depth=32
):
    label = _require_label(name)
    require_exact_int(max_bytes, "max_bytes", lo=1, hi=MAX_FILE_BYTES)
    require_exact_int(max_depth, "max_depth", lo=1, hi=128)
    if type(raw_or_text) is bytes:
        text = decode_strict_utf8_lf(raw_or_text, name=label, max_bytes=max_bytes)
    elif type(raw_or_text) is str:
        text = _validate_strict_text_str(raw_or_text, name=label, max_bytes=max_bytes)
    else:
        raise TypeError(
            f"{label} must be exact bytes or str, got {type(raw_or_text).__name__}"
        )
    _check_json_depth(text, max_depth, label)
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
            parse_int=_parse_bounded_json_int,
            parse_float=_parse_bounded_json_float,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} invalid JSON: {exc}") from exc


def dumps_strict_json(obj, *, indent=None, sort_keys=False):
    if indent is not None:
        require_exact_int(indent, "indent", lo=0, hi=16)
    require_exact_bool(sort_keys, "sort_keys")
    return json.dumps(obj, indent=indent, sort_keys=sort_keys, allow_nan=False)


def _is_forbidden_git_component(comp):
    require_exact_str(comp, "comp")
    return (
        comp.casefold() == ".git"
        or unicodedata.normalize("NFKC", comp).casefold() == ".git"
        or unicodedata.normalize("NFD", comp).casefold() == ".git"
    )


def _resolve_absolute_existing_dir(raw_dir_str, *, forbid_git=True):
    require_exact_str(raw_dir_str, "raw_dir_str", non_empty=True)
    require_exact_bool(forbid_git, "forbid_git")
    if not raw_dir_str.startswith("/"):
        raise ValueError("base_dir must be an absolute POSIX path")
    if raw_dir_str == "/":
        return "/"
    return resolve_safe_posix_path(
        raw_dir_str,
        allow_nonexistent_leaf=False,
        base_dir="/",
        forbid_git=forbid_git,
    )


def resolve_safe_posix_path(
    raw_path, *, allow_nonexistent_leaf=False, base_dir=None, forbid_git=True
):
    require_exact_bool(allow_nonexistent_leaf, "allow_nonexistent_leaf")
    require_exact_bool(forbid_git, "forbid_git")
    if type(raw_path) is str:
        raw_str = raw_path
    elif isinstance(raw_path, Path):
        raw_str = os.fspath(raw_path)
    else:
        raise TypeError(
            f"raw_path must be str or Path, got {type(raw_path).__name__}"
        )

    if not raw_str:
        raise ValueError("Path must not be empty")
    for ch in ("\x00", "\r", "\n", "\x85", "\u2028", "\u2029"):
        if ch in raw_str:
            raise ValueError("Path contains forbidden control or separator character")
    if raw_str == "/":
        return "/"
    if raw_str.endswith("/"):
        raise ValueError(f"Trailing slash rejected in path: {raw_str!r}")
    if raw_str == "." or raw_str.endswith("/."):
        raise ValueError(f"Trailing '/.' rejected in path: {raw_str!r}")
    if "//" in raw_str:
        raise ValueError(f"Empty component ('//') rejected in path: {raw_str!r}")

    if raw_str.startswith("/"):
        cur = "/"
        parts = raw_str[1:].split("/")
    else:
        if base_dir is None:
            cur = _resolve_absolute_existing_dir(os.getcwd(), forbid_git=forbid_git)
        else:
            if type(base_dir) is str:
                base_str = base_dir
            elif isinstance(base_dir, Path):
                base_str = os.fspath(base_dir)
            else:
                raise TypeError("base_dir must be None, str, or Path")
            cur = _resolve_absolute_existing_dir(base_str, forbid_git=forbid_git)
        parts = raw_str.split("/")

    total = len(parts)
    for idx, comp in enumerate(parts):
        is_last = idx == total - 1
        if not comp:
            raise ValueError(f"Empty path component in {raw_str!r}")
        if forbid_git and _is_forbidden_git_component(comp):
            raise ValueError(f"Forbidden .git component in path: {raw_str!r}")

        if comp == ".":
            if is_last:
                raise ValueError(f"Trailing '/.' rejected in path: {raw_str!r}")
            st_cur = os.lstat(cur)
            if stat.S_ISLNK(st_cur.st_mode) or not stat.S_ISDIR(st_cur.st_mode):
                raise ValueError(f"Intermediate path is not a real directory: {cur!r}")
            continue

        if comp == "..":
            st_cur = os.lstat(cur)
            if stat.S_ISLNK(st_cur.st_mode) or not stat.S_ISDIR(st_cur.st_mode):
                raise ValueError(
                    f"Parent traversal ('..') from non-directory rejected: {cur!r}"
                )
            cur = os.path.dirname(cur) if cur != "/" else "/"
            continue

        if cur != "/":
            st_cur = os.lstat(cur)
            if stat.S_ISLNK(st_cur.st_mode) or not stat.S_ISDIR(st_cur.st_mode):
                raise ValueError(f"Parent path is not a real directory: {cur!r}")

        candidate = f"/{comp}" if cur == "/" else f"{cur}/{comp}"
        try:
            st = os.lstat(candidate)
        except FileNotFoundError:
            if allow_nonexistent_leaf and is_last:
                return candidate
            raise

        if stat.S_ISLNK(st.st_mode):
            if (
                sys.platform == "darwin"
                and cur == "/"
                and comp in ("tmp", "var", "etc")
            ):
                link_target = os.readlink(candidate)
                if link_target in (f"private/{comp}", f"/private/{comp}"):
                    real_prefix = f"/private/{comp}"
                    st_real = os.lstat(real_prefix)
                    if stat.S_ISLNK(st_real.st_mode) or not stat.S_ISDIR(
                        st_real.st_mode
                    ):
                        raise ValueError(
                            f"macOS system target is not a directory: {real_prefix!r}"
                        )
                    cur = real_prefix
                    continue
            raise ValueError(f"Symlink component rejected: {candidate!r}")

        if not is_last and not stat.S_ISDIR(st.st_mode):
            raise ValueError(
                f"Non-directory intermediate component rejected: {candidate!r}"
            )
        cur = candidate

    if forbid_git:
        for comp in cur.lstrip("/").split("/"):
            if comp and _is_forbidden_git_component(comp):
                raise ValueError(f"Resolved path contains forbidden .git: {cur!r}")
    return cur


def read_regular_file_bytes(
    path, *, max_bytes=MAX_FILE_BYTES, bytes_cache=None, base_dir=None
):
    require_exact_int(max_bytes, "max_bytes", lo=0, hi=MAX_FILE_BYTES)
    if bytes_cache is not None and type(bytes_cache) is not dict:
        raise TypeError("bytes_cache must be None or exact dict")
    resolved = resolve_safe_posix_path(
        path, allow_nonexistent_leaf=False, base_dir=base_dir, forbid_git=True
    )
    if bytes_cache is not None and resolved in bytes_cache:
        cached = bytes_cache[resolved]
        require_exact_bytes(cached, "bytes_cache entry", max_len=max_bytes)
        return cached

    st_l = os.lstat(resolved)
    if not stat.S_ISREG(st_l.st_mode):
        raise ValueError(f"Path is not a regular file: {resolved!r}")
    if st_l.st_size > max_bytes:
        raise ValueError(f"File exceeds {max_bytes} bytes: {resolved!r}")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(resolved, flags)
    try:
        st_f = os.fstat(fd)
        if not stat.S_ISREG(st_f.st_mode):
            raise ValueError(f"Opened descriptor is not a regular file: {resolved!r}")
        if (st_f.st_dev, st_f.st_ino) != (st_l.st_dev, st_l.st_ino):
            raise ValueError(f"File identity changed during open: {resolved!r}")
        if st_f.st_size > max_bytes:
            raise ValueError(f"File exceeds {max_bytes} bytes: {resolved!r}")
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"File read exceeded {max_bytes} bytes: {resolved!r}")
            chunks.append(chunk)
        data = b"".join(chunks)
    finally:
        os.close(fd)

    if bytes_cache is not None:
        bytes_cache[resolved] = data
    return data


def _validate_orcid(orcid):
    require_exact_str(orcid, "orcid", non_empty=True, max_len=32)
    m = ORCID_RE.fullmatch(orcid)
    if m is None:
        raise ValueError(f"Malformed ORCID: {orcid!r}")
    digits = "".join(m.groups()[:4])
    check_char = m.group(5)
    total = 0
    for ch in digits:
        total = (total + int(ch)) * 2
    remainder = total % 11
    result = (12 - remainder) % 11
    expected_check = "X" if result == 10 else str(result)
    if check_char != expected_check:
        raise ValueError(f"Invalid ORCID checksum: {orcid!r}")
    return orcid


def verify_zenodo_metadata(raw_bytes):
    require_exact_bytes(raw_bytes, "zenodo_bytes", max_len=MAX_JSON_BYTES)
    obj = parse_strict_json(raw_bytes, name=".zenodo.json", max_bytes=1024 * 1024, max_depth=8)
    if type(obj) is not dict:
        raise ValueError(".zenodo.json root must be a JSON object")
    if "version" in obj:
        raise ValueError(".zenodo.json must preserve v1.0.0 schema with 'version' omitted")
    for req_key in ("title", "upload_type", "description", "creators", "license", "keywords"):
        if req_key not in obj:
            raise ValueError(f".zenodo.json missing required key: {req_key}")
    require_exact_str(obj["title"], ".zenodo.json.title", non_empty=True)
    if obj["upload_type"] != "dataset":
        raise ValueError(".zenodo.json upload_type must be 'dataset'")
    require_exact_str(obj["description"], ".zenodo.json.description", non_empty=True)
    if obj["license"] != "MIT":
        raise ValueError(".zenodo.json license must be 'MIT'")
    keywords = obj["keywords"]
    if type(keywords) is not list or not keywords:
        raise ValueError(".zenodo.json keywords must be a non-empty list")
    for kw in keywords:
        require_exact_str(kw, ".zenodo.json.keyword", non_empty=True)
    creators = obj["creators"]
    if type(creators) is not list or not creators:
        raise ValueError(".zenodo.json creators must be a non-empty list")
    found_primary = False
    for creator in creators:
        if type(creator) is not dict:
            raise ValueError(".zenodo.json creator entry must be an object")
        require_exact_str(creator.get("name"), ".zenodo.json.creator.name", non_empty=True)
        if creator["name"] == EXPECTED_CREATOR_NAME:
            found_primary = True
            orcid = creator.get("orcid")
            if orcid != EXPECTED_ORCID:
                raise ValueError(
                    f".zenodo.json creator {EXPECTED_CREATOR_NAME!r} must have ORCID {EXPECTED_ORCID}"
                )
            _validate_orcid(orcid)
    if not found_primary:
        raise ValueError(f".zenodo.json missing creator {EXPECTED_CREATOR_NAME!r}")
    return obj


def validate_git_directory(git_dir_path):
    require_exact_str(git_dir_path, "git_dir_path", non_empty=True)
    if os.path.basename(git_dir_path) != ".git":
        raise ValueError(f"Git directory basename must be '.git': {git_dir_path!r}")
    st_root = os.lstat(git_dir_path)
    if stat.S_ISLNK(st_root.st_mode) or not stat.S_ISDIR(st_root.st_mode):
        raise ValueError(f".git must be a real directory: {git_dir_path!r}")
    top_entries = set(os.listdir(git_dir_path))
    for req_dir in ("objects", "refs"):
        if req_dir not in top_entries:
            raise ValueError(f".git missing required directory: {req_dir}")
        st_d = os.lstat(f"{git_dir_path}/{req_dir}")
        if stat.S_ISLNK(st_d.st_mode) or not stat.S_ISDIR(st_d.st_mode):
            raise ValueError(f".git/{req_dir} must be a real directory")
    if "HEAD" not in top_entries:
        raise ValueError(".git missing required HEAD file")
    head_path = f"{git_dir_path}/HEAD"
    st_h = os.lstat(head_path)
    if not stat.S_ISREG(st_h.st_mode):
        raise ValueError(".git/HEAD must be a regular file")
    if st_h.st_size == 0 or st_h.st_size > 4096:
        raise ValueError(".git/HEAD size out of bounds")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(head_path, flags)
    try:
        st_hf = os.fstat(fd)
        if not stat.S_ISREG(st_hf.st_mode) or (st_hf.st_dev, st_hf.st_ino) != (
            st_h.st_dev,
            st_h.st_ino,
        ):
            raise ValueError(".git/HEAD identity changed during open")
        head_raw = os.read(fd, 4097)
    finally:
        os.close(fd)
    head_text = decode_strict_utf8_lf(head_raw, name=".git/HEAD", max_bytes=4096)
    head_line = head_text[:-1] if head_text.endswith("\n") else head_text
    if (
        GIT_HEAD_REF_RE.fullmatch(head_line) is None
        and GIT_HEAD_HEX_RE.fullmatch(head_line) is None
    ):
        raise ValueError(f".git/HEAD has invalid content: {head_line!r}")

    stack = [git_dir_path]
    visited_entries = 0
    max_git_entries = 100_000
    while stack:
        cur_dir = stack.pop()
        for entry in os.listdir(cur_dir):
            visited_entries += 1
            if visited_entries > max_git_entries:
                raise ValueError(".git directory entry count exceeds safety cap")
            full = f"{cur_dir}/{entry}"
            st_e = os.lstat(full)
            if stat.S_ISLNK(st_e.st_mode):
                raise ValueError(f"Symlink forbidden inside .git: {full!r}")
            if stat.S_ISDIR(st_e.st_mode):
                stack.append(full)
            elif not stat.S_ISREG(st_e.st_mode):
                raise ValueError(f"Non-regular special file forbidden inside .git: {full!r}")


def verify_repo_inventory(repo_root):
    resolved_root = resolve_safe_posix_path(
        repo_root, allow_nonexistent_leaf=False, forbid_git=True
    )
    st_root = os.lstat(resolved_root)
    if not stat.S_ISDIR(st_root.st_mode):
        raise ValueError(f"Repository root is not a directory: {resolved_root!r}")

    found_files = set()
    found_dirs = set()

    stack = [("", resolved_root)]
    while stack:
        rel_dir, abs_dir = stack.pop()
        for entry in os.listdir(abs_dir):
            rel_path = entry if not rel_dir else f"{rel_dir}/{entry}"
            abs_path = f"{abs_dir}/{entry}"
            if _is_forbidden_git_component(entry):
                if rel_dir == "" and entry == ".git":
                    validate_git_directory(abs_path)
                    continue
                raise ValueError(f"Forbidden .git entry in repository: {rel_path!r}")
            st = os.lstat(abs_path)
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"Symlink forbidden in repository: {rel_path!r}")
            if stat.S_ISDIR(st.st_mode):
                if rel_path not in EXPECTED_REPO_DIRS:
                    raise ValueError(f"Unexpected directory in repository: {rel_path!r}")
                found_dirs.add(rel_path)
                stack.append((rel_path, abs_path))
            elif stat.S_ISREG(st.st_mode):
                if rel_path not in EXPECTED_REPO_FILES:
                    raise ValueError(f"Unexpected file in repository: {rel_path!r}")
                found_files.add(rel_path)
            else:
                raise ValueError(f"Special file forbidden in repository: {rel_path!r}")

    missing_dirs = sorted(EXPECTED_REPO_DIRS - found_dirs)
    if missing_dirs:
        raise ValueError(f"Missing expected repository directories: {missing_dirs}")
    missing_files = sorted(EXPECTED_REPO_FILES - found_files)
    if missing_files:
        raise ValueError(f"Missing expected repository files: {missing_files}")
    return resolved_root


def verify_sha256sums(repo_root, *, bytes_cache=None):
    resolved_root = resolve_safe_posix_path(
        repo_root, allow_nonexistent_leaf=False, forbid_git=True
    )
    cache = bytes_cache if bytes_cache is not None else {}
    if type(cache) is not dict:
        raise TypeError("bytes_cache must be None or exact dict")
    manifest_raw = read_regular_file_bytes(
        f"{resolved_root}/SHA256SUMS", max_bytes=1024 * 1024, bytes_cache=cache
    )
    text = decode_strict_utf8_lf(manifest_raw, name="SHA256SUMS", max_bytes=1024 * 1024)
    if not text or not text.endswith("\n"):
        raise ValueError("SHA256SUMS must be non-empty and end with LF")
    lines = text[:-1].split("\n")
    paths = []
    seen = set()
    entries = {}
    for line in lines:
        m = SHA256_LINE_RE.fullmatch(line)
        if m is None:
            raise ValueError(f"Malformed SHA256SUMS line: {line!r}")
        digest, rel_path = m.group(1), m.group(2)
        if rel_path == "SHA256SUMS":
            raise ValueError("SHA256SUMS must not list itself")
        if rel_path in seen:
            raise ValueError(f"Duplicate path in SHA256SUMS: {rel_path!r}")
        seen.add(rel_path)
        paths.append(rel_path)
        entries[rel_path] = digest

    if paths != sorted(paths):
        raise ValueError("SHA256SUMS entries must be strictly sorted")
    if seen != EXPECTED_MANIFEST_FILES:
        missing = sorted(EXPECTED_MANIFEST_FILES - seen)
        extra = sorted(seen - EXPECTED_MANIFEST_FILES)
        raise ValueError(
            f"SHA256SUMS file set mismatch: missing={missing}, extra={extra}"
        )

    for rel_path in paths:
        data = read_regular_file_bytes(
            f"{resolved_root}/{rel_path}", max_bytes=MAX_FILE_BYTES, bytes_cache=cache
        )
        actual = hashlib.sha256(data).hexdigest()
        if actual != entries[rel_path]:
            raise ValueError(
                f"SHA256SUMS digest mismatch for {rel_path}: "
                f"expected {entries[rel_path]}, got {actual}"
            )
    return entries


def _unfilter_scanline(filter_type, raw_row, prev_row, bpp_bytes):
    require_exact_int(filter_type, "filter_type", lo=0, hi=4)
    require_exact_bytes(raw_row, "raw_row", max_len=MAX_PNG_DECOMPRESSED_BYTES)
    require_exact_bytes(prev_row, "prev_row", max_len=MAX_PNG_DECOMPRESSED_BYTES)
    require_exact_int(bpp_bytes, "bpp_bytes", lo=1, hi=8)
    n = len(raw_row)
    if len(prev_row) != n:
        raise ValueError("Scanline length mismatch with previous row")
    if filter_type == 0:
        return raw_row
    out = bytearray(n)
    if filter_type == 1:
        for i in range(n):
            left = out[i - bpp_bytes] if i >= bpp_bytes else 0
            out[i] = (raw_row[i] + left) & 0xFF
    elif filter_type == 2:
        for i in range(n):
            out[i] = (raw_row[i] + prev_row[i]) & 0xFF
    elif filter_type == 3:
        for i in range(n):
            left = out[i - bpp_bytes] if i >= bpp_bytes else 0
            out[i] = (raw_row[i] + ((left + prev_row[i]) >> 1)) & 0xFF
    else:
        for i in range(n):
            a = out[i - bpp_bytes] if i >= bpp_bytes else 0
            b = prev_row[i]
            c = prev_row[i - bpp_bytes] if i >= bpp_bytes else 0
            p = a + b - c
            pa = abs(p - a)
            pb = abs(p - b)
            pc = abs(p - c)
            pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            out[i] = (raw_row[i] + pred) & 0xFF
    return bytes(out)


def _validate_palette_row(row, width, bit_depth, palette_entries):
    require_exact_bytes(row, "row", max_len=MAX_PNG_DECOMPRESSED_BYTES)
    require_exact_int(width, "width", lo=1, hi=0x7FFFFFFF)
    require_exact_int(bit_depth, "bit_depth", lo=1, hi=8)
    require_exact_int(palette_entries, "palette_entries", lo=1, hi=256)
    if bit_depth not in (1, 2, 4, 8):
        raise ValueError(f"Invalid indexed PNG bit_depth: {bit_depth}")
    expected_len = (width * bit_depth + 7) // 8
    if len(row) != expected_len:
        raise ValueError("Indexed scanline byte length mismatch")
    if bit_depth == 8:
        if palette_entries < 256 and row and max(row) >= palette_entries:
            raise ValueError("Indexed PNG pixel exceeds palette entry count")
        return
    pixels_per_byte = 8 // bit_depth
    mask = (1 << bit_depth) - 1
    checked = 0
    for byte_val in row:
        for shift in range(8 - bit_depth, -1, -bit_depth):
            if checked >= width:
                return
            idx = (byte_val >> shift) & mask
            if idx >= palette_entries:
                raise ValueError("Indexed PNG pixel exceeds palette entry count")
            checked += 1


def _validate_png_scanlines(
    raw_scanlines, width, height, bit_depth, color_type, interlace, palette_entries
):
    require_exact_bytes(
        raw_scanlines, "raw_scanlines", max_len=MAX_PNG_DECOMPRESSED_BYTES
    )
    require_exact_int(width, "width", lo=1, hi=0x7FFFFFFF)
    require_exact_int(height, "height", lo=1, hi=0x7FFFFFFF)
    require_exact_int(bit_depth, "bit_depth", lo=1, hi=16)
    require_exact_int(color_type, "color_type", lo=0, hi=6)
    if color_type not in VALID_PNG_BIT_DEPTHS:
        raise ValueError(f"Unsupported PNG color type: {color_type}")
    if bit_depth not in VALID_PNG_BIT_DEPTHS[color_type]:
        raise ValueError(
            f"Invalid PNG bit depth {bit_depth} for color type {color_type}"
        )
    require_exact_int(interlace, "interlace", lo=0, hi=1)
    if palette_entries is not None:
        require_exact_int(palette_entries, "palette_entries", lo=1, hi=256)
    elif color_type == 3:
        raise ValueError("palette_entries is required for indexed PNG color_type=3")

    samples = PNG_SAMPLES_PER_PIXEL[color_type]
    bpp_bits = samples * bit_depth
    bpp_bytes = max(1, (bpp_bits + 7) // 8)

    if interlace == 0:
        passes = ((width, height),)
    else:
        passes = tuple(
            (
                (width - x0 + dx - 1) // dx if width > x0 else 0,
                (height - y0 + dy - 1) // dy if height > y0 else 0,
            )
            for x0, y0, dx, dy in ADAM7_PASSES
        )

    pos = 0
    for pw, ph in passes:
        if pw == 0 or ph == 0:
            continue
        row_bytes = (pw * bpp_bits + 7) // 8
        prev = b"\x00" * row_bytes
        for _ in range(ph):
            if pos + 1 + row_bytes > len(raw_scanlines):
                raise ValueError("Truncated decompressed PNG scanline data")
            ftype = raw_scanlines[pos]
            if ftype > 4:
                raise ValueError(f"Invalid PNG scanline filter type: {ftype}")
            raw_row = raw_scanlines[pos + 1 : pos + 1 + row_bytes]
            pos += 1 + row_bytes
            if color_type == 3:
                unfiltered = _unfilter_scanline(ftype, raw_row, prev, bpp_bytes)
                _validate_palette_row(unfiltered, pw, bit_depth, palette_entries)
                prev = unfiltered
    if pos != len(raw_scanlines):
        raise ValueError("Extra bytes after PNG scanlines")


def validate_png_bytes(
    data,
    *,
    expected_size=None,
    max_bytes=MAX_PNG_BYTES,
    max_pixels=MAX_PNG_PIXELS,
    max_decompressed_bytes=MAX_PNG_DECOMPRESSED_BYTES,
    use_pillow=True,
):
    require_exact_int(max_bytes, "max_bytes", lo=8, hi=MAX_FILE_BYTES)
    require_exact_int(max_pixels, "max_pixels", lo=1, hi=100_000_000)
    require_exact_int(
        max_decompressed_bytes,
        "max_decompressed_bytes",
        lo=1,
        hi=MAX_PNG_DECOMPRESSED_BYTES,
    )
    require_exact_bool(use_pillow, "use_pillow")
    require_exact_bytes(data, "png_bytes", max_len=max_bytes)

    if expected_size is not None:
        if type(expected_size) is not tuple or len(expected_size) != 2:
            raise TypeError("expected_size must be None or a 2-tuple of exact ints")
        exp_w = require_exact_int(expected_size[0], "expected_size[0]", lo=1, hi=0x7FFFFFFF)
        exp_h = require_exact_int(expected_size[1], "expected_size[1]", lo=1, hi=0x7FFFFFFF)
        expected_size = (exp_w, exp_h)

    if len(data) < 8 or data[:8] != PNG_SIGNATURE:
        raise ValueError("Invalid PNG file signature")

    pos = 8
    seen_ihdr = False
    seen_plte = False
    seen_trns = False
    seen_idat = False
    idat_closed = False
    seen_iend = False
    palette_entries = None
    width = 0
    height = 0
    bit_depth = 0
    color_type = 0
    interlace = 0
    idat_chunks = []
    idat_compressed_total = 0

    while pos < len(data):
        if seen_iend:
            raise ValueError("Trailing bytes after PNG IEND chunk")
        if pos + 12 > len(data):
            raise ValueError("Truncated PNG chunk header")
        chunk_len = struct.unpack(">I", data[pos : pos + 4])[0]
        if chunk_len > 0x7FFFFFFF:
            raise ValueError("PNG chunk length exceeds 2^31 - 1")
        ctype = data[pos + 4 : pos + 8]
        if not all((65 <= b <= 90) or (97 <= b <= 122) for b in ctype):
            raise ValueError(f"Invalid PNG chunk type bytes: {ctype!r}")
        payload_start = pos + 8
        payload_end = payload_start + chunk_len
        if payload_end + 4 > len(data):
            raise ValueError(f"Truncated PNG chunk {ctype!r}")
        payload = data[payload_start:payload_end]
        stored_crc = struct.unpack(">I", data[payload_end : payload_end + 4])[0]
        calc_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if calc_crc != stored_crc:
            raise ValueError(f"PNG CRC mismatch in chunk {ctype!r}")
        pos = payload_end + 4

        is_critical = (ctype[0] & 0x20) == 0
        if is_critical and ctype not in KNOWN_CRITICAL_PNG_CHUNKS:
            raise ValueError(f"Unknown critical PNG chunk: {ctype!r}")

        if not seen_ihdr:
            if ctype != b"IHDR":
                raise ValueError("First PNG chunk must be IHDR")
            if chunk_len != 13:
                raise ValueError("PNG IHDR chunk must be 13 bytes")
            (
                width,
                height,
                bit_depth,
                color_type,
                compression,
                filter_method,
                interlace,
            ) = struct.unpack(">IIBBBBB", payload)
            if width < 1 or width > 0x7FFFFFFF or height < 1 or height > 0x7FFFFFFF:
                raise ValueError("Invalid PNG dimensions")
            if width * height > max_pixels:
                raise ValueError("PNG pixel count exceeds limit")
            if expected_size is not None and (width, height) != expected_size:
                raise ValueError(
                    f"PNG size {(width, height)} does not match expected {expected_size}"
                )
            if color_type not in VALID_PNG_BIT_DEPTHS:
                raise ValueError(f"Unsupported PNG color type: {color_type}")
            if bit_depth not in VALID_PNG_BIT_DEPTHS[color_type]:
                raise ValueError(
                    f"Invalid PNG bit depth {bit_depth} for color type {color_type}"
                )
            if compression != 0 or filter_method != 0 or interlace not in (0, 1):
                raise ValueError("Invalid PNG IHDR compression/filter/interlace field")
            seen_ihdr = True
            continue

        if ctype == b"IHDR":
            raise ValueError("Duplicate PNG IHDR chunk")

        if seen_idat and ctype != b"IDAT":
            idat_closed = True

        if ctype == b"PLTE":
            if seen_plte:
                raise ValueError("Duplicate PNG PLTE chunk")
            if seen_idat:
                raise ValueError("PNG PLTE chunk must appear before IDAT")
            if seen_trns:
                raise ValueError("PNG PLTE chunk must appear before tRNS")
            if color_type in (0, 4):
                raise ValueError(f"PNG PLTE chunk forbidden for color type {color_type}")
            if chunk_len == 0 or chunk_len % 3 != 0:
                raise ValueError("PNG PLTE chunk length must be a positive multiple of 3")
            entries = chunk_len // 3
            max_entries = min(256, 1 << bit_depth) if color_type == 3 else 256
            if entries > max_entries:
                raise ValueError("PNG PLTE exceeds maximum palette entries")
            palette_entries = entries
            seen_plte = True
            continue

        if ctype == b"tRNS":
            if seen_trns:
                raise ValueError("Duplicate PNG tRNS chunk")
            if seen_idat:
                raise ValueError("PNG tRNS chunk must appear before IDAT")
            if color_type in (4, 6):
                raise ValueError(f"PNG tRNS chunk forbidden for color type {color_type}")
            if color_type == 0:
                if chunk_len != 2:
                    raise ValueError("PNG grayscale tRNS chunk must be 2 bytes")
                gray_val = struct.unpack(">H", payload)[0]
                if gray_val >= (1 << bit_depth):
                    raise ValueError("PNG grayscale tRNS sample exceeds bit depth")
            elif color_type == 2:
                if chunk_len != 6:
                    raise ValueError("PNG RGB tRNS chunk must be 6 bytes")
                r_val, g_val, b_val = struct.unpack(">HHH", payload)
                limit = 1 << bit_depth
                if r_val >= limit or g_val >= limit or b_val >= limit:
                    raise ValueError("PNG RGB tRNS sample exceeds bit depth")
            elif color_type == 3:
                if not seen_plte or palette_entries is None:
                    raise ValueError("PNG indexed tRNS chunk must appear after PLTE")
                if chunk_len > palette_entries:
                    raise ValueError("PNG indexed tRNS length exceeds PLTE entries")
            seen_trns = True
            continue

        if ctype == b"IDAT":
            if idat_closed:
                raise ValueError("PNG IDAT chunks must be consecutive")
            if color_type == 3 and not seen_plte:
                raise ValueError("PNG indexed image requires PLTE before IDAT")
            idat_compressed_total += chunk_len
            if idat_compressed_total > max_bytes:
                raise ValueError("PNG IDAT compressed size exceeds limit")
            idat_chunks.append(payload)
            seen_idat = True
            continue

        if ctype == b"IEND":
            if chunk_len != 0:
                raise ValueError("PNG IEND chunk must be empty")
            seen_iend = True
            continue

    if not seen_ihdr or not seen_idat or not seen_iend:
        raise ValueError("PNG missing required IHDR, IDAT, or IEND chunk")
    if color_type == 3 and not seen_plte:
        raise ValueError("PNG indexed image missing required PLTE chunk")

    samples = PNG_SAMPLES_PER_PIXEL[color_type]
    bpp_bits = samples * bit_depth
    if interlace == 0:
        expected_raw = height * (1 + (width * bpp_bits + 7) // 8)
    else:
        expected_raw = 0
        for x0, y0, dx, dy in ADAM7_PASSES:
            pw = (width - x0 + dx - 1) // dx if width > x0 else 0
            ph = (height - y0 + dy - 1) // dy if height > y0 else 0
            if pw > 0 and ph > 0:
                expected_raw += ph * (1 + (pw * bpp_bits + 7) // 8)
    if expected_raw > max_decompressed_bytes:
        raise ValueError("PNG expected decompressed size exceeds limit")

    decomp = zlib.decompressobj()
    out_parts = []
    decompressed_total = 0
    for chunk in idat_chunks:
        remaining = expected_raw + 1 - decompressed_total
        try:
            piece = decomp.decompress(chunk, remaining)
        except zlib.error as exc:
            raise ValueError(f"PNG IDAT zlib decompression error: {exc}") from exc
        decompressed_total += len(piece)
        if decompressed_total > expected_raw:
            raise ValueError("PNG decompressed IDAT exceeds expected image size")
        if decomp.unconsumed_tail:
            raise ValueError("PNG decompressed IDAT exceeds expected image size")
        out_parts.append(piece)
    try:
        tail = decomp.flush(expected_raw + 1 - decompressed_total)
    except zlib.error as exc:
        raise ValueError(f"PNG IDAT zlib flush error: {exc}") from exc
    decompressed_total += len(tail)
    if decompressed_total != expected_raw:
        raise ValueError(
            f"PNG decompressed size {decompressed_total} != expected {expected_raw}"
        )
    if not decomp.eof or decomp.unused_data:
        raise ValueError("PNG zlib stream incomplete or has trailing data")
    out_parts.append(tail)
    raw_scanlines = b"".join(out_parts)

    _validate_png_scanlines(
        raw_scanlines,
        width,
        height,
        bit_depth,
        color_type,
        interlace,
        palette_entries,
    )

    if use_pillow and not sys.flags.no_site:
        try:
            from PIL import Image
        except ImportError:
            Image = None
        if Image is not None:
            with Image.open(io.BytesIO(data)) as img_v:
                if img_v.format != "PNG":
                    raise ValueError(f"Pillow format mismatch: {img_v.format!r}")
                img_v.verify()
            with Image.open(io.BytesIO(data)) as img_l:
                if img_l.size != (width, height):
                    raise ValueError("Pillow dimensions disagree with IHDR")
                img_l.load()

    return {
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "interlace": interlace,
        "palette_entries": palette_entries,
        "bytes": len(data),
    }


def _fs_alias_key(name):
    require_exact_str(name, "name", non_empty=True)
    return unicodedata.normalize("NFD", name).casefold()


def _same_fs_alias(a, b):
    return (
        _fs_alias_key(a) == _fs_alias_key(b)
        or unicodedata.normalize("NFC", a).casefold()
        == unicodedata.normalize("NFC", b).casefold()
    )


def _unique_sibling_name(dir_fd, prefix):
    require_exact_int(dir_fd, "dir_fd", lo=0)
    require_exact_str(prefix, "prefix", non_empty=True)
    for _ in range(64):
        cand = f".{prefix}_{os.getpid()}_{secrets.token_hex(8)}"
        try:
            os.lstat(cand, dir_fd=dir_fd)
        except FileNotFoundError:
            return cand
    raise RuntimeError("Unable to allocate unique staging filename")


def _restore_backup_entry(dir_fd, backup_name, dest_name):
    require_exact_int(dir_fd, "dir_fd", lo=0)
    require_exact_str(backup_name, "backup_name", non_empty=True, max_len=255)
    require_exact_str(dest_name, "dest_name", non_empty=True, max_len=255)
    try:
        os.replace(backup_name, dest_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        return
    except OSError:
        pass
    try:
        os.unlink(dest_name, dir_fd=dir_fd)
    except FileNotFoundError:
        pass
    os.link(backup_name, dest_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    os.unlink(backup_name, dir_fd=dir_fd)


def atomic_publish_files(dir_path, file_map, *, file_mode=0o644):
    resolved_dir = resolve_safe_posix_path(
        dir_path, allow_nonexistent_leaf=False, forbid_git=True
    )
    st_dir_l = os.lstat(resolved_dir)
    if not stat.S_ISDIR(st_dir_l.st_mode):
        raise ValueError(f"Publish target directory is not a directory: {resolved_dir!r}")
    if type(file_map) is not dict or not file_map:
        raise TypeError("file_map must be a non-empty exact dict")
    require_exact_int(file_mode, "file_mode", lo=0, hi=0o777)

    seen_alias_keys = set()
    for name, payload in file_map.items():
        require_exact_str(name, "file_map key", non_empty=True, max_len=255)
        if "/" in name or "\x00" in name or name in (".", ".."):
            raise ValueError(f"Invalid target filename: {name!r}")
        if _is_forbidden_git_component(name):
            raise ValueError(f"Forbidden target filename: {name!r}")
        key = _fs_alias_key(name)
        if key in seen_alias_keys:
            raise ValueError(f"Conflicting case/Unicode target filenames: {name!r}")
        seen_alias_keys.add(key)
        require_exact_bytes(payload, f"file_map[{name!r}]", max_len=MAX_FILE_BYTES)

    dir_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    dir_fd = os.open(resolved_dir, dir_flags)
    try:
        st_dir_f = os.fstat(dir_fd)
        if not stat.S_ISDIR(st_dir_f.st_mode) or (st_dir_f.st_dev, st_dir_f.st_ino) != (
            st_dir_l.st_dev,
            st_dir_l.st_ino,
        ):
            raise ValueError("Publish directory identity changed during open")

        existing_entries = os.listdir(dir_fd)
        existing_set = set(existing_entries)
        exact_targets = []
        alias_targets = []

        for canonical_name in file_map:
            if canonical_name in existing_set:
                st_ex = os.lstat(canonical_name, dir_fd=dir_fd)
                if not stat.S_ISREG(st_ex.st_mode):
                    raise ValueError(
                        f"Existing target is not a regular file: {canonical_name!r}"
                    )
                exact_targets.append(canonical_name)
            else:
                try:
                    st_canon = os.lstat(canonical_name, dir_fd=dir_fd)
                except FileNotFoundError:
                    st_canon = None
                if st_canon is not None:
                    if not stat.S_ISREG(st_canon.st_mode):
                        raise ValueError(
                            f"Existing alias target is not a regular file: {canonical_name!r}"
                        )
                    matched_aliases = []
                    for entry in existing_entries:
                        if entry == canonical_name or not _same_fs_alias(
                            entry, canonical_name
                        ):
                            continue
                        st_al = os.lstat(entry, dir_fd=dir_fd)
                        if (st_al.st_dev, st_al.st_ino) == (
                            st_canon.st_dev,
                            st_canon.st_ino,
                        ):
                            if not stat.S_ISREG(st_al.st_mode):
                                raise ValueError(
                                    f"Existing alias is not a regular file: {entry!r}"
                                )
                            matched_aliases.append(entry)
                    if not matched_aliases:
                        raise ValueError(
                            f"Unable to locate case/Unicode alias for {canonical_name!r}"
                        )
                    for alias_name in matched_aliases:
                        alias_targets.append((canonical_name, alias_name))

        staged_tmps = []
        exact_backups = []
        moved_backups = []
        published_names = []
        consumed_tmps = set()

        try:
            # Phase 1: stage every temp file with O_CREAT | O_EXCL
            for canonical_name, payload in file_map.items():
                tmp_name = _unique_sibling_name(dir_fd, "publish_tmp")
                tmp_fd = os.open(
                    tmp_name,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_NOFOLLOW", 0),
                    file_mode,
                    dir_fd=dir_fd,
                )
                staged_tmps.append((canonical_name, tmp_name))
                try:
                    mv = memoryview(payload)
                    written = 0
                    while written < len(payload):
                        n = os.write(tmp_fd, mv[written:])
                        if n <= 0:
                            raise OSError("Short write while staging file")
                        written += n
                    os.fchmod(tmp_fd, file_mode)
                    os.fsync(tmp_fd)
                finally:
                    os.close(tmp_fd)

            # Phase 2: prepare ALL original-inode hardlink backups BEFORE any swap
            for canonical_name in exact_targets:
                bak_name = _unique_sibling_name(dir_fd, "publish_bak")
                os.link(
                    canonical_name,
                    bak_name,
                    src_dir_fd=dir_fd,
                    dst_dir_fd=dir_fd,
                )
                exact_backups.append((canonical_name, bak_name))

            # Phase 3: move case/Unicode aliases aside BEFORE replacement
            for _canonical_name, alias_name in alias_targets:
                bak_name = _unique_sibling_name(dir_fd, "publish_alias")
                os.replace(
                    alias_name,
                    bak_name,
                    src_dir_fd=dir_fd,
                    dst_dir_fd=dir_fd,
                )
                moved_backups.append((alias_name, bak_name))

            # Phase 4: atomically replace all targets
            for canonical_name, tmp_name in staged_tmps:
                os.replace(
                    tmp_name,
                    canonical_name,
                    src_dir_fd=dir_fd,
                    dst_dir_fd=dir_fd,
                )
                consumed_tmps.add(tmp_name)
                published_names.append(canonical_name)

            # Phase 5: verify exact canonical entries with zero residual aliases
            post_entries = os.listdir(dir_fd)
            post_set = set(post_entries)
            for canonical_name, payload in file_map.items():
                if canonical_name not in post_set:
                    raise RuntimeError(
                        f"Canonical filename absent after publish: {canonical_name!r}"
                    )
                for entry in post_entries:
                    if entry != canonical_name and _same_fs_alias(
                        entry, canonical_name
                    ):
                        raise RuntimeError(
                            f"Residual case/Unicode alias after publish: {entry!r}"
                        )
                st_post = os.lstat(canonical_name, dir_fd=dir_fd)
                if not stat.S_ISREG(st_post.st_mode) or st_post.st_size != len(payload):
                    raise RuntimeError(
                        f"Published file verification failed for {canonical_name!r}"
                    )

            # Commit durability point: propagate genuine directory fsync errors while
            # rollback backups are still intact.
            try:
                os.fsync(dir_fd)
            except OSError as exc:
                if exc.errno not in (
                    getattr(errno, "EINVAL", None),
                    getattr(errno, "EBADF", None),
                    getattr(errno, "ENOTSUP", None),
                    getattr(errno, "EOPNOTSUPP", None),
                    getattr(errno, "EROFS", None),
                ):
                    raise
        except BaseException:
            exact_bak_map = dict(exact_backups)
            restored_exact_baks = set()

            for canonical_name in reversed(published_names):
                if canonical_name in exact_bak_map:
                    bak_name = exact_bak_map[canonical_name]
                    try:
                        _restore_backup_entry(dir_fd, bak_name, canonical_name)
                        restored_exact_baks.add(bak_name)
                    except OSError:
                        pass
                else:
                    try:
                        os.unlink(canonical_name, dir_fd=dir_fd)
                    except OSError:
                        pass

            for alias_name, bak_name in reversed(moved_backups):
                try:
                    _restore_backup_entry(dir_fd, bak_name, alias_name)
                except OSError:
                    pass

            for _canonical_name, bak_name in exact_backups:
                if bak_name not in restored_exact_baks:
                    try:
                        os.unlink(bak_name, dir_fd=dir_fd)
                    except OSError:
                        pass

            for _canonical_name, tmp_name in staged_tmps:
                if tmp_name not in consumed_tmps:
                    try:
                        os.unlink(tmp_name, dir_fd=dir_fd)
                    except OSError:
                        pass
            try:
                os.fsync(dir_fd)
            except OSError:
                pass
            raise

        # Phase 6: post-commit cleanup (separate from transactional rollback so
        # cleanup errors never delete or revert committed target files).
        cleanup_errors = []
        for _canonical_name, bak_name in exact_backups:
            try:
                os.unlink(bak_name, dir_fd=dir_fd)
            except FileNotFoundError:
                pass
            except OSError as exc:
                cleanup_errors.append(f"unlink backup {bak_name}: {exc}")
        for _alias_name, bak_name in moved_backups:
            try:
                os.unlink(bak_name, dir_fd=dir_fd)
            except FileNotFoundError:
                pass
            except OSError as exc:
                cleanup_errors.append(f"unlink alias backup {bak_name}: {exc}")
        try:
            os.fsync(dir_fd)
        except OSError as exc:
            if exc.errno not in (
                getattr(errno, "EINVAL", None),
                getattr(errno, "EBADF", None),
                getattr(errno, "ENOTSUP", None),
                getattr(errno, "EOPNOTSUPP", None),
                getattr(errno, "EROFS", None),
            ):
                cleanup_errors.append(f"post-cleanup dir fsync: {exc}")
        if cleanup_errors:
            raise OSError(
                f"Files committed safely, but post-commit cleanup failed: {'; '.join(cleanup_errors)}"
            )
    finally:
        os.close(dir_fd)


def verify_release_integrity(
    repo_root,
    *,
    bytes_cache=None,
    check_canonical_png=True,
    validate_png_structure=True,
    use_pillow=True,
):
    require_exact_bool(check_canonical_png, "check_canonical_png")
    require_exact_bool(validate_png_structure, "validate_png_structure")
    require_exact_bool(use_pillow, "use_pillow")
    cache = bytes_cache if bytes_cache is not None else {}
    if type(cache) is not dict:
        raise TypeError("bytes_cache must be None or exact dict")

    resolved_root = verify_repo_inventory(repo_root)

    for rel_path, expected_digest in sorted(PINNED_NON_PNG_SHA256.items()):
        data = read_regular_file_bytes(
            f"{resolved_root}/{rel_path}", max_bytes=MAX_FILE_BYTES, bytes_cache=cache
        )
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected_digest:
            raise ValueError(
                f"Pinned release input mismatch for {rel_path}: "
                f"expected {expected_digest}, got {actual}"
            )

    zenodo_path = f"{resolved_root}/.zenodo.json"
    verify_zenodo_metadata(cache[zenodo_path])
    verify_sha256sums(resolved_root, bytes_cache=cache)

    if check_canonical_png:
        png_path = f"{resolved_root}/figures/diagnostic.png"
        png_bytes = read_regular_file_bytes(
            png_path, max_bytes=MAX_PNG_BYTES, bytes_cache=cache
        )
        actual_png = hashlib.sha256(png_bytes).hexdigest()
        if actual_png != PINNED_CANONICAL_PNG_SHA256:
            raise ValueError(
                f"Pinned canonical PNG mismatch for figures/diagnostic.png: "
                f"expected {PINNED_CANONICAL_PNG_SHA256}, got {actual_png}"
            )
        if validate_png_structure:
            validate_png_bytes(
                png_bytes,
                expected_size=CANONICAL_PNG_SIZE,
                max_bytes=CANONICAL_PNG_MAX_BYTES,
                use_pillow=use_pillow,
            )

    return cache


def load_witness_json(
    path,
    *,
    expected_d=None,
    max_digits=250,
    max_exp=1000,
    bytes_cache=None,
    base_dir=None,
):
    if expected_d is not None:
        require_exact_int(expected_d, "expected_d", lo=1, hi=10_000)
    require_exact_int(max_digits, "max_digits", lo=1, hi=MAX_ALLOWED_DIGITS)
    require_exact_int(max_exp, "max_exp", lo=0, hi=MAX_ALLOWED_EXP)

    raw = read_regular_file_bytes(
        path, max_bytes=MAX_JSON_BYTES, bytes_cache=bytes_cache, base_dir=base_dir
    )
    obj = parse_strict_json(raw, name=str(path), max_bytes=MAX_JSON_BYTES, max_depth=8)
    if type(obj) is not dict:
        raise ValueError("Witness JSON root must be an object")
    if set(obj.keys()) != {"d", "k", "v"}:
        raise ValueError("Witness JSON must contain exact keys {'d', 'k', 'v'}")

    d = require_exact_int(obj["d"], "witness.d", lo=1, hi=10_000)
    if expected_d is not None and d != expected_d:
        raise ValueError(f"Expected witness dimension d={expected_d}, got {d}")
    k = require_exact_int(obj["k"], "witness.k", lo=1, hi=1)
    v_raw = obj["v"]
    if type(v_raw) is not list or len(v_raw) != d:
        raise ValueError(f"Witness 'v' must be a list of length {d}")

    pairs = []
    min_sig_digits = 10**9
    for idx, pair in enumerate(v_raw):
        if type(pair) is not list or len(pair) != 2:
            raise ValueError(f"Witness entry at index {idx} must be a 2-element list")
        re_s, im_s = pair
        for part_name, token in (("re", re_s), ("im", im_s)):
            _, int_part, frac_digits, _ = parse_bounded_decimal_str(
                token,
                max_digits=max_digits,
                max_exp=max_exp,
                name=f"v[{idx}].{part_name}",
            )
            if token != "0":
                sig = (int_part + frac_digits).lstrip("0")
                if sig:
                    min_sig_digits = min(min_sig_digits, len(sig))
        pairs.append((re_s, im_s))
    return d, k, pairs, min_sig_digits


def python_subprocess_args():
    args = [sys.executable, "-B"]
    if sys.flags.optimize >= 2:
        args.append("-OO")
    elif sys.flags.optimize == 1:
        args.append("-O")
    if sys.flags.no_site:
        args.append("-S")
    return args


def _build_png_chunk(ctype, payload):
    require_exact_bytes(ctype, "ctype", max_len=4)
    if len(ctype) != 4:
        raise ValueError("Chunk type must be 4 bytes")
    require_exact_bytes(payload, "payload", max_len=MAX_PNG_BYTES)
    crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)


def _make_minimal_png(
    width=2,
    height=2,
    bit_depth=8,
    color_type=2,
    extra_chunks_before_idat=(),
    raw_scanlines=None,
):
    require_exact_int(width, "width", lo=1, hi=0x7FFFFFFF)
    require_exact_int(height, "height", lo=1, hi=0x7FFFFFFF)
    require_exact_int(bit_depth, "bit_depth", lo=1, hi=16)
    require_exact_int(color_type, "color_type", lo=0, hi=6)
    if color_type not in VALID_PNG_BIT_DEPTHS or bit_depth not in VALID_PNG_BIT_DEPTHS[color_type]:
        raise ValueError("Invalid PNG color_type / bit_depth pair")
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    if raw_scanlines is None:
        samples = PNG_SAMPLES_PER_PIXEL[color_type]
        row_bytes = (width * samples * bit_depth + 7) // 8
        raw_scanlines = (b"\x00" + (b"\x00" * row_bytes)) * height
    else:
        require_exact_bytes(raw_scanlines, "raw_scanlines", max_len=MAX_PNG_DECOMPRESSED_BYTES)
    idat = zlib.compress(raw_scanlines)
    parts = [PNG_SIGNATURE, _build_png_chunk(b"IHDR", ihdr)]
    for ctype, payload in extra_chunks_before_idat:
        parts.append(_build_png_chunk(ctype, payload))
    parts.append(_build_png_chunk(b"IDAT", idat))
    parts.append(_build_png_chunk(b"IEND", b""))
    return b"".join(parts)


def run_selftest():
    import tempfile

    def expect_exc(fn, exc_types, desc):
        try:
            fn()
        except exc_types:
            return
        raise RuntimeError(f"Selftest failed: expected {exc_types} for {desc}")

    # 1. Exact types and digit bounds
    expect_exc(lambda: require_exact_int(True, "x"), TypeError, "bool as int")
    expect_exc(lambda: require_exact_int(1, "x", lo=True), TypeError, "bool lo")
    expect_exc(lambda: require_exact_int(1, "x", hi=False), TypeError, "bool hi")
    expect_exc(lambda: require_exact_bool(1, "b"), TypeError, "int as bool")
    expect_exc(lambda: require_finite_real(True, "r"), TypeError, "bool real")
    expect_exc(lambda: require_finite_real(float("nan"), "r"), ValueError, "NaN real")
    expect_exc(lambda: require_finite_real(float("inf"), "r"), ValueError, "Inf real")
    expect_exc(lambda: check_int_digit_bound(10**5, 5, "n"), ValueError, "10**5 > 5 digits")
    check_int_digit_bound(10**5 - 1, 5, "n")
    expect_exc(
        lambda: parse_bounded_decimal_str("123456", max_digits=5),
        ValueError,
        "decimal digits overflow",
    )
    expect_exc(
        lambda: parse_bounded_decimal_str("1e10000", max_exp=100),
        ValueError,
        "decimal exp overflow",
    )
    if decimal_str_to_fraction("-1.25e-1") != Fraction(-1, 8):
        raise RuntimeError("Selftest failed: decimal_str_to_fraction")

    # 2. Strict UTF-8 LF and JSON
    expect_exc(lambda: decode_strict_utf8_lf(b"\xef\xbb\xbfabc"), ValueError, "UTF-8 BOM")
    expect_exc(lambda: decode_strict_utf8_lf(b"a\r\nb"), ValueError, "CRLF")
    expect_exc(lambda: decode_strict_utf8_lf(b"a\x00b"), ValueError, "NUL")
    expect_exc(lambda: decode_strict_utf8_lf("a\u2028b".encode("utf-8")), ValueError, "U+2028")
    expect_exc(lambda: parse_strict_json(b'{"a":1,"a":2}'), ValueError, "dup JSON key")
    expect_exc(lambda: parse_strict_json(b'{"a":NaN}'), ValueError, "JSON NaN")
    expect_exc(lambda: parse_strict_json(b'{"a":1} trailing'), ValueError, "JSON trailing")
    expect_exc(
        lambda: parse_strict_json(b"[" * 40 + b"]" * 40, max_depth=16),
        ValueError,
        "JSON depth limit",
    )

    # 3. PNG structural validation
    good_rgb = _make_minimal_png(2, 2, 8, 2)
    validate_png_bytes(good_rgb, expected_size=(2, 2), use_pillow=False)
    expect_exc(
        lambda: validate_png_bytes(good_rgb, expected_size=(True, 2), use_pillow=False),
        TypeError,
        "bool in expected_size",
    )
    bad_crc = good_rgb[:-1] + bytes([good_rgb[-1] ^ 0xFF])
    expect_exc(
        lambda: validate_png_bytes(bad_crc, use_pillow=False),
        ValueError,
        "PNG bad CRC",
    )
    unk_crit = _make_minimal_png(2, 2, 8, 2, extra_chunks_before_idat=[(b"AbCd", b"123")])
    expect_exc(
        lambda: validate_png_bytes(unk_crit, use_pillow=False),
        ValueError,
        "PNG unknown critical chunk",
    )
    trns_before_plte_rgb = _make_minimal_png(
        2,
        2,
        8,
        2,
        extra_chunks_before_idat=[
            (b"tRNS", struct.pack(">HHH", 1, 2, 3)),
            (b"PLTE", b"\x00\x00\x00"),
        ],
    )
    expect_exc(
        lambda: validate_png_bytes(trns_before_plte_rgb, use_pillow=False),
        ValueError,
        "PNG tRNS before PLTE on RGB",
    )
    trns_rgba = _make_minimal_png(
        2, 2, 8, 6, extra_chunks_before_idat=[(b"tRNS", b"\x00\x00")]
    )
    expect_exc(
        lambda: validate_png_bytes(trns_rgba, use_pillow=False),
        ValueError,
        "PNG tRNS on RGBA",
    )
    trns_gray_oob = _make_minimal_png(
        2, 2, 4, 0, extra_chunks_before_idat=[(b"tRNS", struct.pack(">H", 16))]
    )
    expect_exc(
        lambda: validate_png_bytes(trns_gray_oob, use_pillow=False),
        ValueError,
        "PNG grayscale tRNS >= 2**bit_depth",
    )
    trns_rgb_oob = _make_minimal_png(
        2, 2, 8, 2, extra_chunks_before_idat=[(b"tRNS", struct.pack(">HHH", 0, 256, 0))]
    )
    expect_exc(
        lambda: validate_png_bytes(trns_rgb_oob, use_pillow=False),
        ValueError,
        "PNG RGB tRNS >= 2**bit_depth",
    )
    trns_idx_too_long = _make_minimal_png(
        2,
        2,
        8,
        3,
        extra_chunks_before_idat=[
            (b"PLTE", b"\x00\x00\x00\xff\xff\xff"),
            (b"tRNS", b"\x00\x80\xff"),
        ],
    )
    expect_exc(
        lambda: validate_png_bytes(trns_idx_too_long, use_pillow=False),
        ValueError,
        "PNG indexed tRNS > palette entries",
    )
    idx_bad_pixel = _make_minimal_png(
        2,
        2,
        8,
        3,
        extra_chunks_before_idat=[(b"PLTE", b"\x00\x00\x00\xff\xff\xff")],
        raw_scanlines=b"\x00\x00\x05\x00\x00\x00",
    )
    expect_exc(
        lambda: validate_png_bytes(idx_bad_pixel, use_pillow=False),
        ValueError,
        "PNG indexed pixel out of palette bounds",
    )

    # 4. Path safety, non-blocking FIFO rejection, and atomic publishing
    with tempfile.TemporaryDirectory() as tmpdir:
        td = resolve_safe_posix_path(tmpdir, allow_nonexistent_leaf=False)
        reg = f"{td}/regular.txt"
        with open(reg, "wb") as f:
            f.write(b"hello\n")
        sym = f"{td}/link.txt"
        os.symlink(reg, sym)
        fifo = f"{td}/pipe.fifo"
        os.mkfifo(fifo)

        expect_exc(lambda: resolve_safe_posix_path(f"{reg}/"), ValueError, "trailing /")
        expect_exc(lambda: resolve_safe_posix_path(f"{reg}/."), ValueError, "trailing /.")
        expect_exc(
            lambda: resolve_safe_posix_path(f"{reg}/../regular.txt"),
            ValueError,
            "file/../",
        )
        expect_exc(
            lambda: resolve_safe_posix_path(f"{sym}/../regular.txt"),
            ValueError,
            "sym/../",
        )
        expect_exc(lambda: resolve_safe_posix_path(sym), ValueError, "symlink")
        expect_exc(
            lambda: resolve_safe_posix_path(f"{td}/.GIT/config", allow_nonexistent_leaf=True),
            ValueError,
            ".GIT component",
        )
        expect_exc(
            lambda: read_regular_file_bytes(fifo), ValueError, "non-blocking FIFO read"
        )

        pub_dir = f"{td}/pub"
        os.mkdir(pub_dir)
        target_a = f"{pub_dir}/a.bin"
        target_b = f"{pub_dir}/b.bin"
        with open(target_a, "wb") as f:
            f.write(b"orig_a")
        with open(target_b, "wb") as f:
            f.write(b"orig_b")
        st_a0 = os.lstat(target_a)
        st_b0 = os.lstat(target_b)

        # Simulate ENOTSUP and ENOSPC on os.link: must abort cleanly without touching originals
        orig_link = os.link
        for err_code, label in ((errno.ENOTSUP, "ENOTSUP"), (errno.ENOSPC, "ENOSPC")):
            def fail_link(*_args, _code=err_code, _label=label, **_kwargs):
                raise OSError(_code, _label)

            os.link = fail_link
            try:
                expect_exc(
                    lambda: atomic_publish_files(pub_dir, {"a.bin": b"new_a", "b.bin": b"new_b"}),
                    OSError,
                    f"os.link {label}",
                )
            finally:
                os.link = orig_link

            st_a1 = os.lstat(target_a)
            st_b1 = os.lstat(target_b)
            if (
                (st_a1.st_ino, st_a1.st_nlink, st_a1.st_mode, st_a1.st_mtime_ns)
                != (st_a0.st_ino, st_a0.st_nlink, st_a0.st_mode, st_a0.st_mtime_ns)
                or (st_b1.st_ino, st_b1.st_nlink, st_b1.st_mode, st_b1.st_mtime_ns)
                != (st_b0.st_ino, st_b0.st_nlink, st_b0.st_mode, st_b0.st_mtime_ns)
                or set(os.listdir(pub_dir)) != {"a.bin", "b.bin"}
            ):
                raise RuntimeError(
                    f"Selftest failed: os.link {label} left debris or altered sentinel"
                )

        # Simulate persistent os.replace failure after first swap
        orig_replace = os.replace
        call_count = [0]

        def fail_second_replace(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] >= 2:
                raise OSError(5, "persistent replace fault")
            return orig_replace(*args, **kwargs)

        os.replace = fail_second_replace
        try:
            expect_exc(
                lambda: atomic_publish_files(pub_dir, {"a.bin": b"new_a", "b.bin": b"new_b"}),
                OSError,
                "persistent os.replace fault",
            )
        finally:
            os.replace = orig_replace

        st_a2 = os.lstat(target_a)
        st_b2 = os.lstat(target_b)
        if (
            (st_a2.st_ino, st_a2.st_nlink, st_a2.st_mode, st_a2.st_mtime_ns)
            != (st_a0.st_ino, st_a0.st_nlink, st_a0.st_mode, st_a0.st_mtime_ns)
            or (st_b2.st_ino, st_b2.st_nlink, st_b2.st_mode, st_b2.st_mtime_ns)
            != (st_b0.st_ino, st_b0.st_nlink, st_b0.st_mode, st_b0.st_mtime_ns)
            or set(os.listdir(pub_dir)) != {"a.bin", "b.bin"}
            or read_regular_file_bytes(target_a) != b"orig_a"
            or read_regular_file_bytes(target_b) != b"orig_b"
        ):
            raise RuntimeError("Selftest failed: persistent os.replace rollback altered state")

        # Successful atomic publish
        atomic_publish_files(pub_dir, {"a.bin": b"final_a", "b.bin": b"final_b"})
        if (
            read_regular_file_bytes(target_a) != b"final_a"
            or read_regular_file_bytes(target_b) != b"final_b"
            or set(os.listdir(pub_dir)) != {"a.bin", "b.bin"}
        ):
            raise RuntimeError("Selftest failed: successful atomic publish mismatch")

        # Case-alias normalization check (especially on case-insensitive APFS)
        alias_dir = f"{td}/alias_pub"
        os.mkdir(alias_dir)
        upper_path = f"{alias_dir}/DIAGNOSTIC.PNG"
        with open(upper_path, "wb") as f:
            f.write(b"old_alias")
        atomic_publish_files(alias_dir, {"diagnostic.png": good_rgb})
        entries = os.listdir(alias_dir)
        if "diagnostic.png" not in entries:
            raise RuntimeError("Selftest failed: canonical filename missing after alias publish")
        if any(e != "diagnostic.png" and _same_fs_alias(e, "diagnostic.png") for e in entries):
            raise RuntimeError(f"Selftest failed: residual case alias in {entries!r}")

    print("PASS release_guard selftest")


if __name__ == "__main__":
    run_selftest()
