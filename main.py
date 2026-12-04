#!/usr/bin/env python3
"""Entry for make.fun bounty "news-image-20261204".

Reads the bundled 1024x1024 front-page PNG (entry.png), validates the
full PNG chunk chain, and writes it out as entry.png to the output
directory ($MAKEFUN_OUTPUT_DIR, default /output).

Usage:
    python3 main.py [source.png] [output.png]

Both arguments are optional and only for local testing: without them
the bundled entry.png next to this script is read and the result is
written to $MAKEFUN_OUTPUT_DIR/entry.png (or /output/entry.png).

Python standard library only.
"""

import os
import struct
import sys
import zlib

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_BYTES = 1 * 1024 * 1024  # 1 MiB
EXPECTED_WIDTH = 1024
EXPECTED_HEIGHT = 1024


class PngError(ValueError):
    """Raised when the bundled PNG fails validation."""


def read_source(path):
    """Read the bundled PNG bytes, guarding against empty/oversize files."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        raise PngError(f"cannot read {path}: {exc}") from exc
    if not data:
        raise PngError(f"{path} is empty")
    if len(data) > MAX_BYTES:
        raise PngError(
            f"{path} is {len(data)} bytes, over the 1 MiB limit"
        )
    return data


def check_signature(data):
    """Reject anything that does not start with the PNG magic bytes."""
    if len(data) < len(PNG_SIGNATURE) or data[:8] != PNG_SIGNATURE:
        raise PngError("not a PNG file: bad magic bytes")


def iter_chunks(data):
    """Yield (offset, type, payload) for every chunk after the signature.

    Each chunk is verified structurally: its length field must fit inside
    the file, and its stored CRC must match crc32(type + payload).
    """
    pos = len(PNG_SIGNATURE)
    while pos < len(data):
        if pos + 8 > len(data):
            raise PngError(
                f"truncated chunk header at offset {pos}"
            )
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        start = pos + 8
        end = start + length
        if end + 4 > len(data):
            raise PngError(
                f"truncated {ctype.decode('latin-1')} chunk at offset {pos}"
            )
        payload = data[start:end]
        stored_crc = struct.unpack(">I", data[end:end + 4])[0]
        actual_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if actual_crc != stored_crc:
            raise PngError(
                f"bad CRC in {ctype.decode('latin-1')} chunk at offset {pos}"
            )
        yield pos, ctype, payload
        pos = end + 4


def validate_png(data):
    """Validate the full PNG chunk chain and return (width, height)."""
    check_signature(data)

    seen_ihdr = False
    seen_idat = False
    seen_iend = False
    width = height = None

    for offset, ctype, payload in iter_chunks(data):
        if seen_iend:
            raise PngError(
                f"trailing bytes after IEND at offset {offset}"
            )
        if ctype == b"IHDR":
            if seen_ihdr:
                raise PngError(
                    f"duplicate IHDR chunk at offset {offset}"
                )
            if offset != len(PNG_SIGNATURE):
                raise PngError(
                    f"IHDR is not the first chunk (offset {offset})"
                )
            if len(payload) != 13:
                raise PngError(
                    f"IHDR has {len(payload)} bytes, expected 13"
                )
            width, height, bit_depth, color_type = struct.unpack(
                ">IIBB", payload[:10]
            )
            compression, filter_method, interlace = payload[10:13]
            if bit_depth != 8:
                raise PngError(
                    f"unsupported bit depth {bit_depth}, expected 8"
                )
            if color_type not in (2, 6):
                raise PngError(
                    f"unsupported color type {color_type}, expected 2 or 6"
                )
            if compression != 0 or filter_method != 0:
                raise PngError(
                    "unsupported PNG compression/filter method"
                )
            if interlace not in (0, 1):
                raise PngError(
                    f"unsupported interlace method {interlace}"
                )
            if width != EXPECTED_WIDTH or height != EXPECTED_HEIGHT:
                raise PngError(
                    f"entry.png is {width}x{height}, "
                    f"expected {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}"
                )
            seen_ihdr = True
        elif ctype == b"IDAT":
            if not seen_ihdr:
                raise PngError(
                    f"IDAT before IHDR at offset {offset}"
                )
            if len(payload) == 0:
                raise PngError(
                    f"empty IDAT chunk at offset {offset}"
                )
            seen_idat = True
        elif ctype == b"IEND":
            if len(payload) != 0:
                raise PngError(
                    f"IEND has {len(payload)} bytes, expected 0"
                )
            seen_iend = True
        elif not seen_ihdr:
            raise PngError(
                f"first chunk is {ctype.decode('latin-1')}, expected IHDR"
            )

    if not seen_ihdr:
        raise PngError("missing IHDR chunk")
    if not seen_idat:
        raise PngError("missing IDAT chunk")
    if not seen_iend:
        raise PngError("missing IEND chunk")

    # The concatenated IDAT payloads form a single zlib stream. It
    # must decompress to exactly one filter byte plus one row of
    # pixels per scanline: 1024 rows x (1 + 1024 x bytes_per_pixel),
    # where bytes_per_pixel is 3 for color type 2 and 4 for type 6.
    # A file whose IDAT payload was tampered with (even with its
    # chunk CRCs fixed) fails here: the zlib stream either errors
    # or yields the wrong number of bytes.
    idat_data = b"".join(
        payload for _offset, ctype, payload in iter_chunks(data)
        if ctype == b"IDAT"
    )
    bytes_per_pixel = 3 if color_type == 2 else 4
    expected_raw = EXPECTED_HEIGHT * (1 + EXPECTED_WIDTH * bytes_per_pixel)
    try:
        decompressor = zlib.decompressobj()
        raw = decompressor.decompress(idat_data)
        if not decompressor.eof:
            raise PngError("IDAT zlib stream is truncated")
        if decompressor.unused_data:
            raise PngError("trailing bytes after IDAT zlib stream")
    except zlib.error as exc:
        raise PngError(f"IDAT data does not decompress: {exc}") from exc
    if len(raw) != expected_raw:
        raise PngError(
            f"decompressed IDAT is {len(raw)} bytes, expected "
            f"{expected_raw} for {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}"
        )
    return width, height


def write_and_verify(data, out_path):
    """Write the PNG out and verify the copy by reading it back."""
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "wb") as fh:
        fh.write(data)
    with open(out_path, "rb") as fh:
        written = fh.read()
    if written != data:
        raise PngError(f"read-back verification failed for {out_path}")
    return out_path


def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    source = argv[1] if len(argv) > 1 else os.path.join(here, "entry.png")
    if len(argv) > 2:
        out_path = argv[2]
    else:
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        out_path = os.path.join(out_dir, "entry.png")

    try:
        data = read_source(source)
        width, height = validate_png(data)
        written = write_and_verify(data, out_path)
    except PngError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"wrote {written} ({width}x{height}, {len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
