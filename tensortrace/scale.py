"""Pure-Python Substrate SCALE decoder, SS58 address encoder, and Subtensor extrinsic parser.

Zero third-party dependencies — implements exact wire decoding for Subtensor runtime v602+:
- SCALE Compact<T>, primitives, Vec<T>, Option<T>, I32F32, I96F32
- SS58 address encoding (Bittensor prefix 42, BLAKE2b-512 checksum, Base58)
- SubnetHyperparams / SubnetHyperparamsV2
- DynamicInfo & SubnetIdentityV3
- NeuronInfo & NeuronInfoLite (including full validator weights & bonds vectors)
- Block extrinsic inspection for SubtensorModule calls (set_weights, commit_weights, reveal_weights, etc.)
"""

from __future__ import annotations

import hashlib
import ipaddress
import struct
from typing import Any

from .models import (
    U16_MAX,
    BlockExtrinsic,
    DynamicSubnet,
    NeuronMetrics,
    SubnetHyperparams,
)

BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
SS58_PREFIX = b"SS58PRE"
BITTENSOR_SS58_FORMAT = 42

# Subtensor runtime pallet index map (node-subtensor specVersion 602)
PALLET_NAMES: dict[int, str] = {
    0: "System",
    1: "RandomnessCollectiveFlip",
    2: "Timestamp",
    3: "Aura",
    4: "Grandpa",
    5: "Balances",
    6: "TransactionPayment",
    7: "SubtensorModule",
    11: "Utility",
    12: "Sudo",
    13: "Multisig",
    14: "Preimage",
    15: "Scheduler",
    16: "Proxy",
    18: "Commitments",
    19: "AdminUtils",
    20: "SafeMode",
    21: "Ethereum",
    22: "EVM",
    23: "EVMChainId",
    25: "BaseFee",
    26: "Drand",
    27: "Crowdloan",
    28: "Swap",
    29: "Contracts",
    30: "MevShield",
    31: "AlphaAssets",
    32: "LimitOrders",
    33: "HashedAccounts",
    34: "PqKeys",
    35: "Lending",
    36: "TransactionFeeParameters",
}

# SubtensorModule (pallet index 7) dispatch call indices (verified against state_getMetadata specVersion 602)
SUBTENSOR_CALLS: dict[int, str] = {
    0: "set_weights",
    2: "add_stake",
    3: "remove_stake",
    4: "serve_axon",
    5: "serve_prometheus",
    6: "register",
    7: "burned_register",
    40: "serve_axon_tls",
    59: "register_network",
    61: "dissolve_network",
    62: "root_register",
    65: "decrease_take",
    66: "increase_take",
    67: "set_children",
    68: "set_identity",
    69: "sudo_set_tx_childkey_take_rate_limit",
    70: "swap_hotkey",
    72: "swap_hotkey_v2",
    73: "schedule_swap_coldkey",
    75: "set_childkey_take",
    76: "sudo_set_min_childkey_take",
    77: "sudo_set_max_childkey_take",
    78: "set_subnet_identity",
    79: "register_network_with_identity",
    80: "batch_set_weights",
    83: "unstake_all",
    84: "unstake_all_alpha",
    85: "move_stake",
    86: "transfer_stake",
    87: "swap_stake",
    88: "add_stake_limit",
    89: "remove_stake_limit",
    90: "swap_stake_limit",
    91: "try_associate_hotkey",
    92: "start_call",
    93: "associate_evm_key",
    96: "commit_weights",
    97: "reveal_weights",
    98: "batch_reveal_weights",
    100: "batch_commit_weights",
    101: "recycle_alpha",
    102: "burn_alpha",
    103: "remove_stake_full_limit",
    109: "set_pending_childkey_cooldown",
    110: "register_leased_network",
    111: "terminate_lease",
    112: "update_symbol",
    113: "commit_timelocked_weights",
    114: "set_coldkey_auto_stake_hotkey",
    115: "commit_mechanism_weights",
    116: "reveal_mechanism_weights",
    117: "commit_crv3_mechanism_weights",
    118: "commit_timelocked_mechanism_weights",
    119: "set_mechanism_weights",
    120: "root_dissolve_network",
    121: "claim_root",
    124: "sudo_set_root_claim_threshold",
    125: "announce_coldkey_swap",
    126: "swap_coldkey_announced",
    127: "dispute_coldkey_swap",
    128: "reset_coldkey_swap",
    129: "enable_voting_power_tracking",
    130: "disable_voting_power_tracking",
    131: "sudo_set_voting_power_ema_alpha",
    132: "add_stake_burn",
    133: "clear_coldkey_swap_announcement",
    134: "register_limit",
    135: "set_auto_parent_delegation_enabled",
    136: "lock_stake",
    137: "move_lock",
    138: "set_perpetual_lock",
    139: "set_tempo",
    140: "set_activity_cutoff_factor",
    141: "trigger_epoch",
    142: "set_reject_locked_alpha",
    143: "transfer_stake_and_hotkey",
    144: "add_collateral",
    145: "set_min_collateral",
    147: "stake_into_basket",
    148: "claim_root_with_hotkey",
    149: "move_stake_limit",
    150: "swap_basket",
    151: "swap_basket_many",
    152: "pow_register",
    153: "set_reject_staking_hotkey_growth",
    154: "release_own_coldkey_swap_destination_reservation",
    155: "announce_coldkey_swap_v2",
    156: "reset_coldkey_swap_keep_locked",
    157: "feed_tao_usd_price",
    160: "move_gamma",
    161: "close_gamma_deposit",
    163: "set_gamma_deposit_daily_spend_cap",
    166: "mint_gamma",
    167: "mint_gamma_with_stake",
    168: "spend_gamma",
    169: "set_service",
    170: "set_mech_weight_delegate",
    171: "set_mechanism_weights_for",
    172: "commit_mechanism_weights_for",
    173: "reveal_mechanism_weights_for",
    174: "commit_timelocked_mechanism_weights_for",
    175: "deposit_gamma",
    176: "withdraw_gamma",
    177: "transfer_gamma",
    178: "disassociate_hotkey",
    179: "associate_pq_evm_key",
    180: "add_stake_and_lock",
    181: "subnet_owner_remark",
    182: "redeem_basket",
    200: "swap_coldkey",
}


def base58_encode(data: bytes) -> str:
    """Encode bytes into Bitcoin/Substrate Base58 string."""
    num = int.from_bytes(data, "big")
    encoded = []
    while num > 0:
        num, rem = divmod(num, 58)
        encoded.append(BASE58_ALPHABET[rem])
    encoded.reverse()
    leading_zeros = 0
    for b in data:
        if b == 0:
            leading_zeros += 1
        else:
            break
    return ("1" * leading_zeros) + "".join(encoded)


def ss58_encode(public_key: bytes, ss58_format: int = BITTENSOR_SS58_FORMAT) -> str:
    """Encode a 32-byte AccountId32 into SS58 format (Bittensor prefix 42 -> '5...')."""
    if len(public_key) != 32:
        raise ValueError(f"Expected 32-byte public key, got {len(public_key)}")
    if ss58_format < 64:
        prefix = bytes([ss58_format])
    else:
        first = ((ss58_format & 0b0000_0000_1111_1100) >> 2) | 0b0100_0000
        second = (ss58_format >> 8) | ((ss58_format & 0b0000_0000_0000_0011) << 6)
        prefix = bytes([first, second])
    payload = prefix + public_key
    checksum = hashlib.blake2b(SS58_PREFIX + payload, digest_size=64).digest()[:2]
    return base58_encode(payload + checksum)


class ScaleReader:
    """Zero-dependency streaming cursor over SCALE-encoded bytes."""

    def __init__(self, data: bytes | bytearray | list[int]) -> None:
        self.data = bytes(data) if not isinstance(data, (bytes, bytearray)) else bytes(data)
        self.offset = 0

    @property
    def remaining(self) -> int:
        return len(self.data) - self.offset

    def read_bytes(self, n: int) -> bytes:
        if self.offset + n > len(self.data):
            raise EOFError(
                f"SCALE underflow at offset {self.offset}: need {n} bytes, have {self.remaining}"
            )
        chunk = self.data[self.offset : self.offset + n]
        self.offset += n
        return chunk

    def read_u8(self) -> int:
        return self.read_bytes(1)[0]

    def read_bool(self) -> bool:
        val = self.read_u8()
        if val not in (0, 1):
            raise ValueError(f"Invalid SCALE bool byte {val:#x} at offset {self.offset - 1}")
        return val == 1

    def read_u16(self) -> int:
        return struct.unpack("<H", self.read_bytes(2))[0]

    def read_u32(self) -> int:
        return struct.unpack("<I", self.read_bytes(4))[0]

    def read_u64(self) -> int:
        return struct.unpack("<Q", self.read_bytes(8))[0]

    def read_u128(self) -> int:
        return int.from_bytes(self.read_bytes(16), "little", signed=False)

    def read_i64(self) -> int:
        return struct.unpack("<q", self.read_bytes(8))[0]

    def read_i128(self) -> int:
        return int.from_bytes(self.read_bytes(16), "little", signed=True)

    def read_i32f32(self) -> float:
        return self.read_i64() / float(1 << 32)

    def read_i96f32(self) -> float:
        return self.read_i128() / float(1 << 32)

    def read_compact(self) -> int:
        first = self.read_u8()
        mode = first & 0b11
        if mode == 0:
            return first >> 2
        if mode == 1:
            second = self.read_u8()
            return ((second << 8) | first) >> 2
        if mode == 2:
            rest = self.read_bytes(3)
            val = int.from_bytes(bytes([first]) + rest, "little")
            return val >> 2
        # Big-integer mode: upper 6 bits + 4 = byte count
        n_bytes = (first >> 2) + 4
        return int.from_bytes(self.read_bytes(n_bytes), "little")

    def read_account_id(self) -> str:
        return ss58_encode(self.read_bytes(32))

    def read_vec_u8(self) -> bytes:
        length = self.read_compact()
        return self.read_bytes(length)

    def read_utf8_bytes(self) -> str:
        return self.read_vec_u8().decode("utf-8", errors="replace").strip("\x00")

    def read_vec_compact_u8_str(self) -> str:
        length = self.read_compact()
        raw = bytes(self.read_compact() & 0xFF for _ in range(length))
        return raw.decode("utf-8", errors="replace").strip("\x00")

    def read_option_flag(self) -> bool:
        flag = self.read_u8()
        if flag == 0:
            return False
        if flag == 1:
            return True
        raise ValueError(f"Invalid Option tag {flag:#x} at offset {self.offset - 1}")


def decode_ip(ip_int: int, ip_type: int) -> str:
    """Format Subtensor u128 IP + ip_type (4 or 6) into human-readable IP string."""
    if ip_int == 0:
        return "0.0.0.0"
    try:
        if ip_type == 4:
            return str(ipaddress.IPv4Address(ip_int & 0xFFFFFFFF))
        if ip_type == 6:
            return str(ipaddress.IPv6Address(ip_int))
    except ValueError:
        pass
    return str(ip_int)


def decode_subnet_hyperparams(
    raw: bytes | list[int], netuid: int, v2: bool = True
) -> SubnetHyperparams | None:
    """Decode Option<SubnetHyperparams> or Option<SubnetHyperparamsV2>."""
    r = ScaleReader(raw)
    if not r.read_option_flag():
        return None
    hp = SubnetHyperparams(
        netuid=netuid,
        rho=r.read_compact(),
        kappa=r.read_compact(),
        immunity_period=r.read_compact(),
        min_allowed_weights=r.read_compact(),
        max_weights_limit=r.read_compact(),
        tempo=r.read_compact(),
        min_difficulty=r.read_compact(),
        max_difficulty=r.read_compact(),
        weights_version=r.read_compact(),
        weights_rate_limit=r.read_compact(),
        adjustment_interval=r.read_compact(),
        activity_cutoff=r.read_compact(),
        registration_allowed=r.read_bool(),
        target_regs_per_interval=r.read_compact(),
        min_burn_rao=r.read_compact(),
        max_burn_rao=r.read_compact(),
        bonds_moving_avg=r.read_compact(),
        max_regs_per_block=r.read_compact(),
        serving_rate_limit=r.read_compact(),
        max_validators=r.read_compact(),
        adjustment_alpha=r.read_compact(),
        difficulty=r.read_compact(),
        commit_reveal_period=r.read_compact(),
        commit_reveal_weights_enabled=r.read_bool(),
        alpha_high=r.read_compact(),
        alpha_low=r.read_compact(),
        liquid_alpha_enabled=r.read_bool(),
    )
    if v2 and r.remaining >= 12:
        hp.alpha_sigmoid_steepness = round(r.read_i32f32(), 4)
        hp.yuma_version = r.read_compact()
        hp.subnet_is_active = r.read_bool()
        hp.transfers_enabled = r.read_bool()
        hp.bonds_reset_enabled = r.read_bool()
        if r.remaining >= 1:
            hp.user_liquidity_enabled = r.read_bool()
    return hp


def _read_dynamic_info_body(r: ScaleReader) -> DynamicSubnet:
    netuid = r.read_compact()
    owner_hotkey = r.read_account_id()
    owner_coldkey = r.read_account_id()
    subnet_name = r.read_vec_compact_u8_str()
    token_symbol = r.read_vec_compact_u8_str()
    tempo = r.read_compact()
    last_step = r.read_compact()
    blocks_since_last_step = r.read_compact()
    emission_rao = r.read_compact()
    alpha_in_rao = r.read_compact()
    alpha_out_rao = r.read_compact()
    tao_in_rao = r.read_compact()
    alpha_out_emission_rao = r.read_compact()
    alpha_in_emission_rao = r.read_compact()
    tao_in_emission_rao = r.read_compact()
    pending_alpha_emission_rao = r.read_compact()
    pending_root_emission_rao = r.read_compact()
    subnet_volume_rao = r.read_compact()
    network_registered_at = r.read_compact()

    github_repo = ""
    subnet_url = ""
    description = ""
    id_name = ""
    if r.read_option_flag():
        # SubnetIdentityV3: 8 Vec<u8> fields
        id_name = r.read_utf8_bytes()
        github_repo = r.read_utf8_bytes()
        _contact = r.read_utf8_bytes()
        subnet_url = r.read_utf8_bytes()
        _discord = r.read_utf8_bytes()
        description = r.read_utf8_bytes()
        _logo_url = r.read_utf8_bytes()
        _additional = r.read_utf8_bytes()

    moving_price = r.read_i96f32()
    display_name = id_name or subnet_name or f"Subnet {netuid}"
    return DynamicSubnet(
        netuid=netuid,
        name=display_name,
        symbol=token_symbol or f"SN{netuid}",
        owner_hotkey=owner_hotkey,
        owner_coldkey=owner_coldkey,
        tempo=tempo,
        last_step=last_step,
        blocks_since_last_step=blocks_since_last_step,
        emission_rao=emission_rao,
        alpha_in_rao=alpha_in_rao,
        alpha_out_rao=alpha_out_rao,
        tao_in_rao=tao_in_rao,
        alpha_out_emission_rao=alpha_out_emission_rao,
        alpha_in_emission_rao=alpha_in_emission_rao,
        tao_in_emission_rao=tao_in_emission_rao,
        pending_alpha_emission_rao=pending_alpha_emission_rao,
        pending_root_emission_rao=pending_root_emission_rao,
        subnet_volume_rao=subnet_volume_rao,
        network_registered_at=network_registered_at,
        moving_price=round(moving_price, 6),
        github_repo=github_repo,
        subnet_url=subnet_url,
        description=description,
    )


def decode_dynamic_info(raw: bytes | list[int]) -> DynamicSubnet | None:
    """Decode Option<DynamicInfo>."""
    r = ScaleReader(raw)
    if not r.read_option_flag():
        return None
    return _read_dynamic_info_body(r)


def decode_all_dynamic_info(raw: bytes | list[int]) -> list[DynamicSubnet]:
    """Decode Vec<Option<DynamicInfo>> returned by subnetInfo_getAllDynamicInfo."""
    r = ScaleReader(raw)
    count = r.read_compact()
    subnets: list[DynamicSubnet] = []
    for _ in range(count):
        if r.read_option_flag():
            subnets.append(_read_dynamic_info_body(r))
    subnets.sort(key=lambda s: s.netuid)
    return subnets


def _read_axon_info(r: ScaleReader) -> tuple[str, int, int]:
    _block = r.read_u64()
    version = r.read_u32()
    ip_int = r.read_u128()
    port = r.read_u16()
    ip_type = r.read_u8()
    _protocol = r.read_u8()
    _p1 = r.read_u8()
    _p2 = r.read_u8()
    return decode_ip(ip_int, ip_type), port, version


def _read_prometheus_info(r: ScaleReader) -> None:
    _block = r.read_u64()
    _version = r.read_u32()
    _ip = r.read_u128()
    _port = r.read_u16()
    _ip_type = r.read_u8()


def _read_neuron_body(r: ScaleReader, lite: bool = False) -> NeuronMetrics:
    hotkey = r.read_account_id()
    coldkey = r.read_account_id()
    uid = r.read_compact()
    netuid = r.read_compact()
    active = r.read_bool()
    axon_ip, axon_port, axon_version = _read_axon_info(r)
    _read_prometheus_info(r)

    stake_len = r.read_compact()
    total_stake_rao = 0
    for _ in range(stake_len):
        _staker = r.read_bytes(32)
        total_stake_rao += r.read_compact()

    rank = r.read_compact() / U16_MAX
    emission_rao = r.read_compact()
    incentive = r.read_compact() / U16_MAX
    consensus = r.read_compact() / U16_MAX
    trust = r.read_compact() / U16_MAX
    validator_trust = r.read_compact() / U16_MAX
    dividends = r.read_compact() / U16_MAX
    last_update = r.read_compact()
    validator_permit = r.read_bool()

    weights: list[tuple[int, int]] = []
    bonds: list[tuple[int, int]] = []
    if not lite:
        w_len = r.read_compact()
        for _ in range(w_len):
            weights.append((r.read_compact(), r.read_compact()))
        b_len = r.read_compact()
        for _ in range(b_len):
            bonds.append((r.read_compact(), r.read_compact()))

    pruning_score = r.read_compact()
    return NeuronMetrics(
        uid=uid,
        netuid=netuid,
        hotkey=hotkey,
        coldkey=coldkey,
        active=active,
        validator_permit=validator_permit,
        stake_rao=total_stake_rao,
        rank=rank,
        emission_rao=emission_rao,
        incentive=incentive,
        consensus=consensus,
        trust=trust,
        validator_trust=validator_trust,
        dividends=dividends,
        last_update=last_update,
        pruning_score=pruning_score,
        axon_ip=axon_ip,
        axon_port=axon_port,
        axon_version=axon_version,
        weights=weights,
        bonds=bonds,
    )


def decode_neurons(raw: bytes | list[int], lite: bool = False) -> list[NeuronMetrics]:
    """Decode Vec<NeuronInfo> or Vec<NeuronInfoLite>."""
    r = ScaleReader(raw)
    count = r.read_compact()
    neurons = [_read_neuron_body(r, lite=lite) for _ in range(count)]
    neurons.sort(key=lambda n: n.uid)
    return neurons


def decode_block_extrinsic(
    hex_str: str,
    block_number: int,
    block_hash: str,
    extrinsic_index: int,
) -> BlockExtrinsic:
    """Best-effort Substrate v4/v5 extrinsic parser for Subtensor live block inspection."""
    raw = bytes.fromhex(hex_str[2:] if hex_str.startswith("0x") else hex_str)
    r = ScaleReader(raw)
    try:
        _ext_len = r.read_compact()
        version_byte = r.read_u8()
        is_signed = bool(version_byte & 0x80)
        version = version_byte & 0x7F
        signer: str | None = None

        if is_signed:
            # MultiAddress
            addr_tag = r.read_u8()
            if addr_tag == 0:  # Id(AccountId32)
                signer = r.read_account_id()
            elif addr_tag == 1:  # Index(Compact<u32>)
                signer = f"Index:{r.read_compact()}"
            elif addr_tag == 2:  # Raw(Vec<u8>)
                signer = "0x" + r.read_vec_u8().hex()
            elif addr_tag == 3:  # Address32
                signer = ss58_encode(r.read_bytes(32))
            elif addr_tag == 4:  # Address20
                signer = "0x" + r.read_bytes(20).hex()

            # MultiSignature
            sig_tag = r.read_u8()
            if sig_tag in (0, 1):  # Ed25519 / Sr25519 = 64 bytes
                r.read_bytes(64)
            elif sig_tag == 2:  # Ecdsa = 65 bytes
                r.read_bytes(65)

            # SignedExtensions: Era + Compact<Nonce> + Compact<Tip> + CheckMetadataHash (1-byte Mode enum)
            # Per RFC-0078 & Subtensor v602 metadata (Type 732/733), CheckMetadataHash::Mode is ALWAYS 1 byte
            # on the wire (0 = Disabled, 1 = Enabled); the 32-byte metadata hash lives only in AdditionalSigned.
            era_first = r.read_u8()
            if era_first != 0:
                r.read_u8()  # mortal era is 2 bytes
            _nonce = r.read_compact()
            _tip = r.read_compact()
            if r.remaining >= 3:
                meta_mode = r.data[r.offset]
                if meta_mode in (0, 1) and r.data[r.offset + 1] in PALLET_NAMES:
                    r.read_u8()
        elif version == 5:
            # General/bare extrinsic v5: extension_version byte
            pass

        pallet_index = r.read_u8()
        call_index = r.read_u8()
        pallet_name = PALLET_NAMES.get(pallet_index, f"Pallet#{pallet_index}")
        call_name = (
            SUBTENSOR_CALLS.get(call_index, f"call_{call_index}")
            if pallet_index == 7
            else f"call_{call_index}"
        )

        netuid: int | None = None
        details: dict[str, Any] = {}
        if pallet_index == 7:
            details, netuid = _parse_subtensor_call_args(call_name, r)

        return BlockExtrinsic(
            block_number=block_number,
            block_hash=block_hash,
            extrinsic_index=extrinsic_index,
            signed=is_signed,
            signer=signer,
            pallet_index=pallet_index,
            pallet_name=pallet_name,
            call_index=call_index,
            call_name=call_name,
            netuid=netuid,
            byte_length=len(raw),
            details=details,
        )
    except Exception as exc:
        return BlockExtrinsic(
            block_number=block_number,
            block_hash=block_hash,
            extrinsic_index=extrinsic_index,
            signed=False,
            signer=None,
            pallet_index=-1,
            pallet_name="Unknown",
            call_index=-1,
            call_name="unparsed",
            netuid=None,
            byte_length=len(raw),
            details={"parse_note": str(exc)},
        )


def _parse_subtensor_call_args(
    call_name: str, r: ScaleReader
) -> tuple[dict[str, Any], int | None]:
    """Decode key arguments of high-value SubtensorModule extrinsics (specVersion 602)."""
    details: dict[str, Any] = {}
    netuid: int | None = None
    try:
        if call_name == "set_weights" and r.remaining >= 4:
            netuid = r.read_u16()
            dest_len = r.read_compact()
            dests = [r.read_u16() for _ in range(min(dest_len, 512))]
            if dest_len > 512:
                r.read_bytes((dest_len - 512) * 2)
            val_len = r.read_compact()
            vals = [r.read_u16() for _ in range(min(val_len, 512))]
            if val_len > 512:
                r.read_bytes((val_len - 512) * 2)
            version_key = r.read_u64() if r.remaining >= 8 else None
            details = {
                "uid_count": dest_len,
                "sample_uids": dests[:8],
                "sample_weights": vals[:8],
                "version_key": version_key,
            }
        elif call_name == "set_mechanism_weights" and r.remaining >= 5:
            netuid = r.read_u16()
            mecid = r.read_u8()
            dest_len = r.read_compact()
            dests = [r.read_u16() for _ in range(min(dest_len, 512))]
            if dest_len > 512:
                r.read_bytes((dest_len - 512) * 2)
            val_len = r.read_compact()
            vals = [r.read_u16() for _ in range(min(val_len, 512))]
            if val_len > 512:
                r.read_bytes((val_len - 512) * 2)
            version_key = r.read_u64() if r.remaining >= 8 else None
            details = {
                "mecid": mecid,
                "uid_count": dest_len,
                "sample_uids": dests[:8],
                "sample_weights": vals[:8],
                "version_key": version_key,
            }
        elif call_name == "commit_weights" and r.remaining >= 34:
            netuid = r.read_u16()
            commit_hash = "0x" + r.read_bytes(32).hex()
            details = {"commit_hash": commit_hash}
        elif call_name == "commit_mechanism_weights" and r.remaining >= 35:
            netuid = r.read_u16()
            mecid = r.read_u8()
            commit_hash = "0x" + r.read_bytes(32).hex()
            details = {"mecid": mecid, "commit_hash": commit_hash}
        elif call_name == "reveal_weights" and r.remaining >= 4:
            netuid = r.read_u16()
            uid_len = r.read_compact()
            details = {"uid_count": uid_len}
        elif call_name == "reveal_mechanism_weights" and r.remaining >= 5:
            netuid = r.read_u16()
            mecid = r.read_u8()
            uid_len = r.read_compact()
            details = {"mecid": mecid, "uid_count": uid_len}
        elif call_name in (
            "commit_crv3_mechanism_weights",
            "commit_timelocked_mechanism_weights",
        ) and r.remaining >= 4:
            netuid = r.read_u16()
            mecid = r.read_u8()
            cipher_len = r.read_compact()
            details = {"mecid": mecid, "ciphertext_bytes": cipher_len}
            if r.remaining >= cipher_len + 8:
                r.read_bytes(cipher_len)
                details["reveal_round"] = r.read_u64()
                if call_name == "commit_timelocked_mechanism_weights" and r.remaining >= 2:
                    details["cr_version"] = r.read_u16()
        elif call_name == "commit_timelocked_weights" and r.remaining >= 4:
            netuid = r.read_u16()
            cipher_len = r.read_compact()
            details = {"ciphertext_bytes": cipher_len}
            if r.remaining >= cipher_len + 8:
                r.read_bytes(cipher_len)
                details["reveal_round"] = r.read_u64()
                if r.remaining >= 2:
                    details["cr_version"] = r.read_u16()
        elif call_name in ("serve_axon", "serve_axon_tls") and r.remaining >= 27:
            netuid = r.read_u16()
            version = r.read_u32()
            ip_int = r.read_u128()
            port = r.read_u16()
            ip_type = r.read_u8()
            details = {
                "axon_version": version,
                "ip": decode_ip(ip_int, ip_type),
                "port": port,
            }
        elif call_name in ("add_stake", "add_stake_limit", "add_stake_burn") and r.remaining >= 34:
            hotkey = r.read_account_id()
            netuid = r.read_u16()
            amount_rao = r.read_u64() if r.remaining >= 8 else 0
            details = {
                "hotkey": hotkey,
                "amount_tao": round(amount_rao / 1_000_000_000.0, 4),
            }
        elif call_name in ("remove_stake", "remove_stake_limit") and r.remaining >= 34:
            # On Dynamic TAO (v602), remove_stake unstakes AlphaBalance (Subnet Alpha Rao), not TAO!
            hotkey = r.read_account_id()
            netuid = r.read_u16()
            amount_alpha_rao = r.read_u64() if r.remaining >= 8 else 0
            details = {
                "hotkey": hotkey,
                "amount_alpha": round(amount_alpha_rao / 1_000_000_000.0, 4),
            }
        elif call_name == "remove_stake_full_limit" and r.remaining >= 34:
            hotkey = r.read_account_id()
            netuid = r.read_u16()
            details = {"hotkey": hotkey}
        elif call_name == "burned_register" and r.remaining >= 34:
            netuid = r.read_u16()
            hotkey = r.read_account_id()
            details = {"hotkey": hotkey}
        elif call_name == "register_limit" and r.remaining >= 42:
            netuid = r.read_u16()
            hotkey = r.read_account_id()
            limit_rao = r.read_u64()
            details = {
                "hotkey": hotkey,
                "limit_price_tao": round(limit_rao / 1_000_000_000.0, 4),
            }
        elif call_name in ("register", "pow_register") and r.remaining >= 50:
            # Call [6] register: (netuid: u16, block_number: u64, nonce: u64, work: Vec<u8>, hotkey: AccountId32, coldkey: AccountId32)
            netuid = r.read_u16()
            pow_block = r.read_u64()
            nonce = r.read_u64()
            _work = r.read_vec_u8()
            hotkey = r.read_account_id()
            details = {"hotkey": hotkey, "pow_block": pow_block, "nonce": nonce}
        elif call_name == "set_children" and r.remaining >= 35:
            hotkey = r.read_account_id()
            netuid = r.read_u16()
            children_count = r.read_compact()
            details = {"hotkey": hotkey, "children_count": children_count}
        elif call_name == "claim_root_with_hotkey" and r.remaining >= 32:
            hotkey = r.read_account_id()
            details = {"hotkey": hotkey}
        elif call_name == "feed_tao_usd_price" and r.remaining >= 8:
            raw_price = r.read_u64()
            details = {"price_raw": raw_price, "price_usd": round(raw_price / 1_000_000_000.0, 4)}
    except Exception:
        pass
    return details, netuid
