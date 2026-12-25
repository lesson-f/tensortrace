"""Unit tests for pure-Python SCALE decoder, SS58 encoder, and extrinsic parser."""

from __future__ import annotations

import struct
import pytest

from tensortrace.scale import (
    ScaleReader,
    base58_encode,
    decode_block_extrinsic,
    decode_ip,
    ss58_encode,
)


def _encode_compact(n: int) -> bytes:
    if n < 1 << 6:
        return bytes([n << 2])
    if n < 1 << 14:
        return struct.pack("<H", (n << 2) | 1)
    if n < 1 << 30:
        return struct.pack("<I", (n << 2) | 2)
    b = n.to_bytes((n.bit_length() + 7) // 8, "little")
    return bytes([((len(b) - 4) << 2) | 3]) + b


def test_compact_all_modes():
    samples = [0, 1, 63, 64, 16383, 16384, 1_000_000, 10**12, 10**18]
    for val in samples:
        r = ScaleReader(_encode_compact(val))
        assert r.read_compact() == val
        assert r.remaining == 0


def test_fixed_point_decoders():
    # I32F32 = 2.5 -> int64(2.5 * 2^32)
    raw32 = struct.pack("<q", int(2.5 * (1 << 32)))
    assert ScaleReader(raw32).read_i32f32() == pytest.approx(2.5)

    # I96F32 = -1.25
    val128 = int(-1.25 * (1 << 32))
    raw96 = val128.to_bytes(16, "little", signed=True)
    assert ScaleReader(raw96).read_i96f32() == pytest.approx(-1.25)


def test_ss58_encode_known_bittensor_prefix():
    # Zero pubkey with format 42 -> well-known Substrate Alice-zero address starting with '5C4hrfjw...'
    addr = ss58_encode(b"\x00" * 32, ss58_format=42)
    assert addr == "5C4hrfjw9DjXZTzV3MwzrrAr9P1MJhSrvWGWqi1eSuyUpnhM"
    assert addr.startswith("5")

    with pytest.raises(ValueError):
        ss58_encode(b"\x00" * 31)


def test_decode_ip():
    # 127.0.0.1 = 0x7f000001
    assert decode_ip(0x7F000001, 4) == "127.0.0.1"
    assert decode_ip(0, 4) == "0.0.0.0"
    assert decode_ip(1, 6) == "::1"


def test_decode_block_extrinsic_signed_set_weights():
    # Build synthetic signed v4 extrinsic calling SubtensorModule (7), set_weights (0)
    signer_pub = bytes(range(32))
    sig = b"\xaa" * 64
    call_body = (
        bytes([7, 0])  # SubtensorModule.set_weights
        + struct.pack("<H", 18)  # netuid=18
        + _encode_compact(2)
        + struct.pack("<HH", 5, 12)  # dests=[5, 12]
        + _encode_compact(2)
        + struct.pack("<HH", 32768, 32767)  # vals
        + struct.pack("<Q", 42)  # version_key=42
    )
    inner = (
        bytes([0x84])  # signed v4
        + bytes([0x00]) + signer_pub  # MultiAddress::Id
        + bytes([0x01]) + sig  # MultiSignature::Sr25519
        + bytes([0x00])  # Immortal era
        + _encode_compact(7)  # nonce
        + _encode_compact(0)  # tip
        + bytes([0x00])  # CheckMetadataHash::Disabled
        + call_body
    )
    full = _encode_compact(len(inner)) + inner
    ex = decode_block_extrinsic("0x" + full.hex(), 12345, "0xdeadbeef", 3)
    assert ex.signed is True
    assert ex.pallet_index == 7
    assert ex.pallet_name == "SubtensorModule"
    assert ex.call_index == 0
    assert ex.call_name == "set_weights"
    assert ex.netuid == 18
    assert ex.signer == ss58_encode(signer_pub)
    assert ex.details["uid_count"] == 2
    assert ex.details["sample_uids"] == [5, 12]
    assert ex.details["version_key"] == 42


def test_base58_leading_zeros():
    assert base58_encode(b"\x00\x00\x01") == "112"
