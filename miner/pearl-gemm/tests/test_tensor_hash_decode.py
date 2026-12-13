"""Caller-owned counters for the single-launch cert-v4 decode commitment."""

from dataclasses import replace

import cutlass
import cutlass.cute as cute
import pearl_blake3
import pearl_mining
import pytest
import torch
from blake3 import blake3
from cutlass._mlir.dialects import nvvm
from miner_base.commitment import commit_planes
from miner_base.protocol import (
    LABEL_JACKPOT,
    LABEL_NOISE_LINE,
    LABEL_SEED_A,
    HashId,
    default_mining_config,
)
from miner_base.protocol import a_keys as ref_a_keys

from pearl_gemm import (
    TensorHashConfig,
    tensor_hash_decode_commit_eligible,
    tensor_hash_decode_commit_leaf,
    tensor_hash_plus_stats,
    tensor_hash_scratchpad_bytes,
    tensor_hash_workspace_bytes,
)
from pearl_gemm._utils._arch import arch_of
from pearl_gemm._utils._compile import single_flight_compile
from pearl_gemm.protocol_constants import R
from pearl_gemm.tensor_hash_plus_stats import _decode_host, _decode_kernel
from pearl_gemm.tensor_hash_plus_stats._decode_kernel import LeafPlan
from pearl_gemm.tensor_hash_plus_stats._decode_route import route_ctas

# Plain BLAKE3 over shared memory: the single-launch decode commitment runs
# on every family the host lists.
pytestmark = pytest.mark.skipif(
    arch_of() not in _decode_host._SUPPORTED_ARCHS,
    reason="single-launch decode commitment has no kernel for this family",
)

# Partial final subtrees, the last quad-mapped and first duo-mapped payloads,
# and a block forest that closes with a singleton scales block.
_BOUNDARY_SHAPES = ((64, 1536), (64, 2560), (64, 7168), (64, 7680), (64, 8704), (64, 15872))
# Shapes past the 128-byte decode range: 256-byte leaves on duos, then
# 512-byte leaves one per thread (MoE gate/up and o_proj widths).
# (192, 5632) and (576, 4608) leave a partial final subtree.
_PLAN_SHAPES = (
    (128, 12288),
    (256, 6144),
    (192, 5632),
    (256, 16384),
    (512, 6144),
    (576, 4608),
    (1024, 16384),
)
_OUTPUTS = ("root_codes", "root_scales", "a_keys", "stats")
_CONFIG = TensorHashConfig(chunk_size=128, thread_load_size=128)


@pytest.fixture
def decode_launches(monkeypatch):
    """Count specialized launches so fallback parity cannot pass as decode coverage."""
    launches = []
    real_launch = _decode_host.decode_commit_launch

    def spy(*args, **kwargs):
        launches.append(args[0].shape)
        real_launch(*args, **kwargs)

    monkeypatch.setattr(_decode_host, "decode_commit_launch", spy)
    return launches


def _device_bytes(data):
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).cuda()


def _bytes(tensor):
    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def _input(m, k, seed):
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(-127, 128, (m, k), dtype=torch.int8, generator=generator)
    scales = torch.rand((m, k // 8), dtype=torch.bfloat16, generator=generator)
    return codes, scales


def _buffers(m, k, seed, config=_CONFIG, *, with_stats=True):
    """The keyword arguments of one ``tensor_hash_plus_stats`` call: its two
    transcript inputs, derived from ``seed`` (which only generates test
    material and is not a protocol seed), and its caller-owned outputs."""
    return {
        # Inputs. keyA: the header-derived key of A's Merkle trees and of the
        # transcript; seedB: the B side's noise seed, which seedA binds.
        "key": _device_bytes(blake3(f"decode-key-{seed}".encode()).digest()),
        "seed_b": _device_bytes(blake3(f"decode-seed-b-{seed}".encode()).digest()),
        # Outputs. The keyed Merkle roots of the codes plane and of the scales
        # plane, plus the workspace holding both trees' internal levels.
        "root_codes": torch.empty(32, dtype=torch.uint8, device="cuda"),
        "root_scales": torch.empty(32, dtype=torch.uint8, device="cuda"),
        "roots": torch.empty(
            tensor_hash_workspace_bytes(m, k, config), dtype=torch.uint8, device="cuda"
        ),
        # A's three keys: seedA = H(HA || seedB || keyA || pA) with HA the two
        # roots' keyed digest, then its noise-line and jackpot subkeys.
        "a_keys": torch.empty(96, dtype=torch.uint8, device="cuda"),
        # Per-512-element-block (sum, sum of squares) for the row scales.
        "stats": (
            torch.empty(2 * (m * k // 512), dtype=torch.float32, device="cuda")
            if with_stats
            else None
        ),
        # pA: the committed A-side parameters (shape, leaf size, tile pattern)
        # entering the seedA transcript as opaque bytes. Nonzero bytes exercise
        # all three constexpr words of the kernel's pA input.
        "p_a": m.to_bytes(4, "little") + bytes(range(1, 6)),
        "config": config,
    }


def _moe(buffers, seed):
    """Turn a dense call into an MoE one: the 11-byte ``pA`` and ``HR || HO``."""
    buffers["p_a"] += bytes((HashId.BLAKE3_CHUNK_128.value,) * 2)
    buffers["routing_commitments"] = _device_bytes(
        blake3(f"decode-routing-{seed}".encode()).digest(length=64)
    )
    return buffers


def _expected(codes, scales, buffers):
    key, seed_b = _bytes(buffers["key"]), _bytes(buffers["seed_b"])
    routing = buffers.get("routing_commitments")
    routing = b"" if routing is None else _bytes(routing)
    roots = [
        pearl_blake3.MerkleTree(
            data=_bytes(plane), key=key, chunk_len=buffers["config"].chunk_size
        ).root
        for plane in (codes, scales)
    ]
    hash_a = blake3(b"".join(roots), key=key).digest()
    seed_a = blake3(
        hash_a + routing + seed_b + key + buffers["p_a"], key=blake3(LABEL_SEED_A).digest()
    ).digest()
    a_keys = seed_a + b"".join(
        blake3(label, key=seed_a).digest() for label in (LABEL_NOISE_LINE, LABEL_JACKPOT)
    )
    return dict(zip(_OUTPUTS[:3], [*roots, a_keys], strict=True))


def _assert_outputs(actual, expected):
    for name, value in expected.items():
        if isinstance(value, bytes):
            assert _bytes(actual[name]) == value, name
        else:
            assert torch.equal(actual[name].cpu(), value.cpu()), name


# Decode-plan parity cases: (m, k, moe). The 128-byte plan's interior shapes
# add no coverage over its boundary shapes; every larger plan runs dense and
# each leaf size once under MoE.
_PARITY_CASES = (
    [(64, 2048, False), (256, 2048, False), (128, 6144, False), (64, 16384, False)]
    + [(m, k, False) for m, k in _BOUNDARY_SHAPES]
    + [(64, 2048, True), (64, 7168, True), (64, 16384, True)]
    + [(m, k, False) for m, k in _PLAN_SHAPES]
    + [(256, 6144, True), (512, 6144, True)]
)


@pytest.mark.parametrize("m,k,moe", _PARITY_CASES)
def test_decode_commit_matches_cpu_v4_and_generic(m, k, moe, decode_launches):
    """Every leaf plan, dense and MoE (``HR || HO`` spliced into seedA): both
    roots, all three A keys and stats match the protocol commitment at the
    plan's leaf and the generic kernel at the same leaf, across asymmetric
    final subtrees."""
    leaf = tensor_hash_decode_commit_leaf(m, k)
    config = TensorHashConfig(chunk_size=leaf, thread_load_size=128)
    codes_cpu, scales_cpu = _input(m, k, seed=m + k + moe)
    codes, scales = codes_cpu.cuda(), scales_cpu.cuda()
    generic = _buffers(m, k, seed=29, config=config)
    specialized = _buffers(m, k, seed=29, config=config)
    if moe:
        generic, specialized = _moe(generic, seed=29), _moe(specialized, seed=29)
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    expected = _expected(codes_cpu, scales_cpu, specialized)
    tensor_hash_plus_stats(codes, scales, **generic)
    assert decode_launches == []
    tensor_hash_plus_stats(codes, scales, **specialized, counter=counter)
    assert decode_launches == [(m, k)]
    _assert_outputs(specialized, expected)
    _assert_outputs(specialized, {name: generic[name] for name in _OUTPUTS})
    assert counter.item() == 0


@pytest.mark.parametrize("experts", [0, 4], ids=["dense", "moe"])
def test_decode_commit_matches_reference_chain_with_encoded_p_a(experts, decode_launches):
    """The reference encoder's ``pA`` (and, under MoE, the routing roots)
    reach the transcript intact."""
    m, k = 64, 2048
    codes_cpu, scales_cpu = _input(m, k, seed=53 + experts)
    buffers = _buffers(m, k, seed=59 + experts)
    config = default_mining_config(k, R, a_chunk_size=_CONFIG.chunk_size)
    routing = b""
    if experts:
        buffers = _moe(buffers, seed=59 + experts)
        config = replace(config, experts=experts)
        routing = _bytes(buffers["routing_commitments"])
    buffers["p_a"] = config.p_a(m)
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    tensor_hash_plus_stats(codes_cpu.cuda(), scales_cpu.cuda(), **buffers, counter=counter)
    assert decode_launches == [(m, k)]
    key, seed_b = _bytes(buffers["key"]), _bytes(buffers["seed_b"])
    comm = commit_planes([codes_cpu, scales_cpu], key, HashId.BLAKE3_CHUNK_128)
    assert _bytes(buffers["root_codes"]) == comm.parts[0].tree.root
    assert _bytes(buffers["root_scales"]) == comm.parts[1].tree.root
    expected = ref_a_keys(comm.digest, seed_b, key, buffers["p_a"], *([routing] if experts else []))
    assert _bytes(buffers["a_keys"]) == expected.to_bytes()


def test_leaf_plans_fit_shared_memory(monkeypatch):
    """Every size-rule bound fits this device's shared memory, and a plan
    forced past its capacity is ineligible (generic pipeline) rather than a
    failing launch."""
    k = 2048  # every bound is a whole number of 64-row blocks at this K
    for bound, _ in _decode_host._LEAF_PLANS:
        assert tensor_hash_decode_commit_eligible(bound // k, k), bound
    m, k = 3072, 16384  # 48 Mi elements: 7680 CTA roots at 128-byte quads, ~240 KB
    monkeypatch.setattr(_decode_host, "leaf_plan", lambda m, k: LeafPlan(128))
    assert _decode_host.shape_is_eligible(m, k)
    assert not tensor_hash_decode_commit_eligible(m, k)


def test_public_eligibility_rejects_oversized_and_cpu_inputs():
    assert not tensor_hash_decode_commit_eligible(4096, 16384)
    assert tensor_hash_decode_commit_leaf(4096, 16384) is None
    assert not tensor_hash_decode_commit_eligible(64, 2048, device="cpu")
    assert tensor_hash_decode_commit_leaf(64, 2048, device="cpu") is None


@pytest.mark.parametrize(
    "m,k,config,with_stats",
    [
        (64, 1024, _CONFIG, True),  # Only one scales subtree.
        (32, 6144, _CONFIG, True),  # Outside the decode row granularity.
        (128, 12288, _CONFIG, True),  # 128-byte leaves where the decode leaf is 256.
        (64, 2048, TensorHashConfig(), True),
        (64, 2048, _CONFIG, False),
    ],
)
def test_decode_counter_is_preserved_by_generic_fallback(m, k, config, with_stats, decode_launches):
    codes_cpu, scales_cpu = _input(m, k, seed=19)
    codes, scales = codes_cpu.cuda(), scales_cpu.cuda()
    generic = _buffers(m, k, seed=23, config=config, with_stats=with_stats)
    with_counter = _buffers(m, k, seed=23, config=config, with_stats=with_stats)
    counter = torch.full((1,), 37, dtype=torch.int32, device="cuda")
    tensor_hash_plus_stats(codes, scales, **generic)
    tensor_hash_plus_stats(codes, scales, **with_counter, counter=counter)
    assert decode_launches == []
    _assert_outputs(with_counter, _expected(codes_cpu, scales_cpu, generic))
    _assert_outputs(
        with_counter, {name: generic[name] for name in _OUTPUTS if generic[name] is not None}
    )
    assert counter.item() == 37


def _generic_workspace_bytes(m, k, config):
    return tensor_hash_scratchpad_bytes(m * k, config) + tensor_hash_scratchpad_bytes(
        m * k // 4, config
    )


@pytest.mark.parametrize("m,k", [(64, 2048), (64, 16384)], ids=["quad", "duo"])
def test_decode_workspace_boundary(m, k, decode_launches):
    """Each path requires exactly its own roots layout and writes nowhere else."""
    codes_cpu, scales_cpu = _input(m, k, seed=61)
    codes, scales = codes_cpu.cuda(), scales_cpu.cuda()
    decode_bytes = sum(_decode_host.workspace_split(m, k))
    generic_bytes = _generic_workspace_bytes(m, k, _CONFIG)
    assert generic_bytes < decode_bytes == tensor_hash_workspace_bytes(m, k, _CONFIG)
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")

    generic = _buffers(m, k, seed=67)
    generic["roots"] = torch.empty(generic_bytes, dtype=torch.uint8, device="cuda")
    tensor_hash_plus_stats(codes, scales, **generic)
    _assert_outputs(generic, _expected(codes_cpu, scales_cpu, generic))
    with pytest.raises(ValueError, match="roots"):
        tensor_hash_plus_stats(codes, scales, **generic, counter=counter)
    assert decode_launches == []

    guard = 64
    padded = torch.full((decode_bytes + 2 * guard,), 0xA5, dtype=torch.uint8, device="cuda")
    specialized = _buffers(m, k, seed=67)
    specialized["roots"] = padded[guard : guard + decode_bytes]
    with pytest.raises(ValueError, match="roots"):
        tensor_hash_plus_stats(
            codes, scales, **{**specialized, "roots": specialized["roots"][:-1]}, counter=counter
        )
    assert decode_launches == []
    tensor_hash_plus_stats(codes, scales, **specialized, counter=counter)
    assert decode_launches == [(m, k)]
    _assert_outputs(specialized, _expected(codes_cpu, scales_cpu, specialized))
    _assert_outputs(specialized, {name: generic[name] for name in _OUTPUTS})
    assert torch.all(padded[:guard] == 0xA5) and torch.all(padded[-guard:] == 0xA5)
    assert counter.item() == 0


@pytest.mark.parametrize("config", [_CONFIG, TensorHashConfig()], ids=["decode", "fallback"])
@pytest.mark.parametrize("invalid", ["dtype", "shape", "device", "key_alias", "stats_alias"])
def test_decode_counter_validation(config, invalid):
    m, k = 64, 2048
    codes, scales = (plane.cuda() for plane in _input(m, k, seed=29))
    buffers = _buffers(m, k, seed=31, config=config)
    counters = {
        "dtype": lambda: torch.zeros(1, dtype=torch.int64, device="cuda"),
        "shape": lambda: torch.zeros(2, dtype=torch.int32, device="cuda"),
        "device": lambda: torch.zeros(1, dtype=torch.int32),
        "key_alias": lambda: buffers["key"].view(torch.int32)[:1],
        "stats_alias": lambda: buffers["stats"][:1].view(torch.int32),
    }
    with pytest.raises((ValueError, TypeError), match="counter"):
        tensor_hash_plus_stats(codes, scales, **buffers, counter=counters[invalid]())


def test_decode_graph_replay_changes_inputs_on_two_streams(decode_launches):
    """Ordered replays reuse counters; concurrent quad and duo graphs own disjoint state."""
    states = []
    repeats = 4
    shapes = ((64, 2048), (64, 7680))
    for index, (m, k) in enumerate(shapes):
        buffers = _buffers(m, k, seed=41 + index)
        counter = torch.zeros(1, dtype=torch.int32, device="cuda")
        codes, scales = (plane.cuda() for plane in _input(m, k, seed=43 + index))
        versions = []
        for repeat in range(repeats):
            cpu_planes = _input(m, k, seed=101 + repeat + index * repeats)
            material = _buffers(m, k, seed=211 + repeat + index * repeats)
            expected = _expected(*cpu_planes, material)
            device_planes = tuple(plane.cuda() for plane in cpu_planes)
            tensor_hash_plus_stats(*device_planes, **material)
            expected["stats"] = material["stats"].cpu()
            versions.append((device_planes, material, expected))
        tensor_hash_plus_stats(codes, scales, **buffers, counter=counter)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(3):
                tensor_hash_plus_stats(codes, scales, **buffers, counter=counter)
        states.append((codes, scales, buffers, counter, stream, graph, versions))
    assert decode_launches == [shape for shape in shapes for _ in range(4)]

    captured = []
    for repeat in range(repeats):
        for codes, scales, buffers, counter, stream, graph, versions in states:
            planes, material, expected = versions[repeat]
            with torch.cuda.stream(stream):
                codes.copy_(planes[0])
                scales.copy_(planes[1])
                buffers["key"].copy_(material["key"])
                buffers["seed_b"].copy_(material["seed_b"])
                graph.replay()
                outputs = {name: buffers[name].clone() for name in _OUTPUTS}
                captured.append((outputs, counter.clone(), expected))
    torch.cuda.synchronize()
    for actual, counter, expected in captured:
        _assert_outputs(actual, expected)
        assert counter.item() == 0


def _finalizer_probe(finalizer, routing_ctas):
    arrive = _decode_kernel._arrive_and_finalize
    delay_plane = finalizer == "plane"

    @cute.jit
    def probe(
        mKey,
        mSeedB,
        mRoots,
        mRootCodes,
        mRootScales,
        mAKeys,
        mCounter,
        mRouting,
        mRouteWs,
        sLeaves,
        sClose,
        tidx,
        codes_ctas: cutlass.Constexpr,
        scales_ctas: cutlass.Constexpr,
        publishers: cutlass.Constexpr,
        p_a: cutlass.Constexpr,
    ):
        bidx, _, _ = cute.arch.block_idx()
        is_plane = bidx >= routing_ctas
        # Bound the delay; the recorded election, rather than timing, proves coverage.
        if cutlass.const_expr(mRouteWs is not None):  # noqa: SIM102
            if tidx == 0 and is_plane == delay_plane:
                for _ in range(16):
                    nvvm.nanosleep(cutlass.Int32(1_000_000).ir_value())
        arrive(
            mKey,
            mSeedB,
            mRoots,
            mRootCodes,
            mRootScales,
            mAKeys,
            mCounter,
            mRouting,
            mRouteWs,
            sLeaves,
            sClose,
            tidx,
            codes_ctas,
            scales_ctas,
            publishers,
            p_a,
        )
        if cutlass.const_expr(mRouteWs is not None):  # noqa: SIM102
            if tidx == 0 and sClose[0] != 0:
                # Word 2 is alignment padding, untouched by the production kernel.
                mRouteWs[2] = cutlass.Int32(2) - is_plane.to(cutlass.Int32)

    return probe


@pytest.mark.parametrize("finalizer", ["plane", "route"])
@pytest.mark.parametrize("leaves", [1, 200])
def test_decode_route_finalizer_orders(monkeypatch, finalizer, leaves):
    """Observe both finalizer roles with parity and workspace reuse on each launch."""
    m, k = 64, 2048
    leaf = tensor_hash_decode_commit_leaf(m, k)
    capacity = leaves * (leaf // 4) + 7
    monkeypatch.setattr(
        _decode_kernel,
        "_arrive_and_finalize",
        _finalizer_probe(finalizer, route_ctas(capacity, leaf)),
    )
    # Keep instrumented executors alive, but never put them in the production cache.
    monkeypatch.setattr(
        _decode_host,
        "_compile_decode",
        single_flight_compile(_decode_host._compile_decode.__wrapped__),
    )
    _assert_decode_route_matches_prefix_hash(m, k, leaves, finalizer=finalizer)


@pytest.mark.parametrize("m,k", [(64, 2048), (1024, 6144)])
@pytest.mark.parametrize("leaves", [1, 128, 200, 1025])
def test_decode_route_matches_prefix_hash(m, k, leaves):
    _assert_decode_route_matches_prefix_hash(m, k, leaves)


def _assert_decode_route_matches_prefix_hash(m, k, leaves, *, finalizer=None):
    """With ``route`` the decode launch writes ``HR || HO`` equal to
    ``tensor_hash_prefix`` of each blob, and roots, ``a_keys`` and stats equal
    the launch given those digests."""
    from pearl_gemm.tensor_hash_plus_stats import (
        tensor_hash_decode_route_workspace_words,
        tensor_hash_prefix,
        tensor_hash_prefix_scratchpad_bytes,
    )

    leaf = tensor_hash_decode_commit_leaf(m, k)
    config = TensorHashConfig(chunk_size=leaf)
    words_per_leaf = leaf // 4
    capacity = leaves * words_per_leaf + 7
    gen = torch.Generator(device="cuda").manual_seed(leaves * 3 + m)
    blobs = torch.randint(
        -(2**31), 2**31 - 1, (2, capacity), dtype=torch.int32, device="cuda", generator=gen
    )
    # Rflat ends mid-leaf (the zero-padded tail); O is a short prefix.
    words = torch.tensor(
        [leaves * words_per_leaf - 3 if leaves > 1 else 5, 257 % capacity],
        dtype=torch.int32,
        device="cuda",
    )
    codes_cpu, scales_cpu = _input(m, k, seed=m + k + 11)
    codes, scales = codes_cpu.cuda(), scales_cpu.cuda()

    reference = _moe(_buffers(m, k, seed=7, config=config), seed=7)
    scratch = torch.empty(
        tensor_hash_prefix_scratchpad_bytes(capacity, leaf), dtype=torch.uint8, device="cuda"
    )
    digests = reference["routing_commitments"].view(2, 32)
    for blob in range(2):
        tensor_hash_prefix(
            blobs[blob],
            words[blob : blob + 1],
            reference["key"],
            digests[blob],
            scratch,
            chunk_size=leaf,
        )
    tensor_hash_plus_stats(
        codes, scales, **reference, counter=torch.zeros(1, dtype=torch.int32, device="cuda")
    )

    fused = _moe(_buffers(m, k, seed=7, config=config), seed=7)
    fused["routing_commitments"].zero_()
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    workspace = torch.zeros(
        tensor_hash_decode_route_workspace_words(capacity, leaf), dtype=torch.int32, device="cuda"
    )
    for _ in range(2):  # the second launch reuses the workspace the first left zeroed
        if finalizer is not None:
            workspace[2] = 0
        tensor_hash_plus_stats(
            codes, scales, **fused, counter=counter, route=(blobs, words, workspace)
        )
        torch.cuda.synchronize()
        if finalizer is not None:
            assert workspace[2].item() == {"plane": 1, "route": 2}[finalizer]
            workspace[2] = 0
        assert torch.count_nonzero(workspace[:4]).item() == 0, (
            "counters reset and padding unchanged"
        )
        assert counter.item() == 0
        assert torch.equal(fused["routing_commitments"], reference["routing_commitments"])
        for name in ("root_codes", "root_scales", "a_keys", "stats"):
            assert torch.equal(fused[name], reference[name]), name


def test_decode_route_needs_the_decode_path():
    m, k = 64, 2048
    leaf = tensor_hash_decode_commit_leaf(m, k)
    buffers = _moe(_buffers(m, k, seed=3, config=TensorHashConfig(chunk_size=leaf)), seed=3)
    codes, scales = (t.cuda() for t in _input(m, k, seed=3))
    route = (
        torch.zeros(2, 64, dtype=torch.int32, device="cuda"),
        torch.zeros(2, dtype=torch.int32, device="cuda"),
        torch.zeros(1, dtype=torch.int32, device="cuda"),
    )
    with pytest.raises(ValueError, match="route needs"):
        tensor_hash_plus_stats(codes, scales, **buffers, route=route)  # no counter


@pytest.mark.parametrize("leaves", [(1 << 16) - 1, 1 << 16])
def test_route_leaf_capacity_bound(leaves):
    """Reject routing capacities that overflow the decode tree's level slots."""
    from pearl_gemm.tensor_hash_plus_stats import tensor_hash_decode_route_workspace_words

    m, k = 64, 2048
    leaf = tensor_hash_decode_commit_leaf(m, k)
    capacity = leaves * leaf // 4
    buffers = _moe(_buffers(m, k, seed=3, config=TensorHashConfig(chunk_size=leaf)), seed=3)
    codes, scales = (t.cuda() for t in _input(m, k, seed=3))
    route = (
        torch.zeros(2, capacity, dtype=torch.int32, device="cuda"),
        torch.zeros(2, dtype=torch.int32, device="cuda"),
        torch.zeros(
            tensor_hash_decode_route_workspace_words(capacity, leaf),
            dtype=torch.int32,
            device="cuda",
        ),
    )
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    if leaves >= 1 << 16:
        with pytest.raises(ValueError, match="fewer than 65536 leaves"):
            tensor_hash_plus_stats(codes, scales, **buffers, counter=counter, route=route)
    else:
        tensor_hash_plus_stats(codes, scales, **buffers, counter=counter, route=route)
        torch.cuda.synchronize()
        assert counter.item() == 0


def test_decode_commit_512_leaf_opens_into_a_verified_proof(decode_launches):
    """A 2048 x 16384 activation (the o_proj prefill-capture shape) commits on
    the decode kernel at its 512-byte leaf; the protocol commitment at that
    leaf has the kernel's roots and A keys, and a proof opening it passes
    ``verify_plain_proof``."""
    from miner_base.block_submission import OpenedBlockInfo, create_proof
    from miner_base.prequant import PrequantMatrix
    from miner_base.protocol import commitment_keys, tall_tile_mining_config

    m, k, n = 2048, 16384, 256
    assert tensor_hash_decode_commit_leaf(m, k) == 512
    ancestor = pearl_mining.BlockHeader(
        pearl_mining.IncompleteBlockHeader(
            version=1,
            prev_block=b"\x11" * 32,
            merkle_root=b"\x33" * 32,
            timestamp=1_699_999_000,
            nbits=0x173FFFFF,
        ),
        b"\x44" * 32,
    )
    header = pearl_mining.IncompleteBlockHeader(
        version=1,
        prev_block=bytes(ancestor.block_hash()),
        merkle_root=b"\x22" * 32,
        timestamp=1_700_000_000,
        nbits=0x207FFFFF,  # every lottery tile wins
    )
    ancestor_bytes = bytes(ancestor.to_bytes())
    key_a, _ = commitment_keys(bytes(header.to_bytes()), ancestor_bytes)
    g = torch.Generator().manual_seed(512)
    a = PrequantMatrix.encode((torch.randn(m, k, generator=g) * 0.05).to(torch.bfloat16))
    b = PrequantMatrix.encode(torch.zeros(n, k, dtype=torch.bfloat16))
    config = tall_tile_mining_config(k, R, a_chunk_size=512)

    buffers = _buffers(
        m, k, seed=512, config=TensorHashConfig(chunk_size=512, thread_load_size=128)
    )
    buffers["key"] = _device_bytes(key_a)
    buffers["p_a"] = config.p_a(m)
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    tensor_hash_plus_stats(a.int_values.cuda(), a.scales.cuda(), **buffers, counter=counter)
    assert decode_launches == [(m, k)]
    comm = commit_planes([a.int_values, a.scales], key_a, HashId.BLAKE3_CHUNK_512)
    assert _bytes(buffers["root_codes"]) == comm.parts[0].tree.root
    assert _bytes(buffers["root_scales"]) == comm.parts[1].tree.root
    seed_b = _bytes(buffers["seed_b"])
    expected = ref_a_keys(comm.digest, seed_b, key_a, buffers["p_a"]).to_bytes()
    assert _bytes(buffers["a_keys"]) == expected

    opened = OpenedBlockInfo(
        a_row_indices=tuple(range(16 * 37, 16 * 38)),
        b_column_indices=tuple(range(32)),
        a_codes=a.int_values,
        a_scales=a.scales,
        b_codes=b.int_values,
        b_scales=b.scales,
        mining_config=config,
    )
    proof = create_proof(opened, header, ancestor_bytes)
    assert proof.a.hash_id == HashId.BLAKE3_CHUNK_512.value
    accepted, message = pearl_mining.verify_plain_proof_for_cert_version(
        pearl_mining.CERT_VERSION_PLAIN_FP8, header, proof
    )
    assert accepted, message
