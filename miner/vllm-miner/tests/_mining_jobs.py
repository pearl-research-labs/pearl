"""Mining jobs the GPU tests prepare B for, all extending one parent header."""

import pearl_mining
from pearl_gateway.blockchain_utils.zk_certificate import CertificateVersion
from pearl_gateway.comm.dataclasses import MiningJob
from pearl_mining import IncompleteBlockHeader as BlockHeader

MAX_TARGET = (1 << 256) - 1

# The parent every test job extends; miners key B by its complete header.
_PARENT = pearl_mining.BlockHeader.from_bytes(
    BlockHeader(
        version=1,
        prev_block=b"\x10" * 32,
        merkle_root=b"\x33" * 32,
        timestamp=1_699_999_000,
        nbits=0x1D3FFFFF,
    ).to_bytes()
    + b"\x44" * 32
)


def _job_for(nbits: int, target: int) -> MiningJob:
    header = BlockHeader(
        version=1,
        prev_block=bytes(_PARENT.block_hash()),
        merkle_root=b"\x22" * 32,
        timestamp=1_700_000_000,
        nbits=nbits,
    )
    return MiningJob(
        incomplete_header_bytes=bytes(header.to_bytes()),
        target=target,
        cert_version=CertificateVersion.PLAIN_FP8,
        ancestor_headers=[bytes(_PARENT.to_bytes())],
    )


def mining_job(target: int = 1) -> MiningJob:
    # target=1: winning is effectively impossible, keeping runs deterministic.
    return _job_for(0x1D3FFFFF, target)


def always_win_job() -> MiningJob:
    """A job whose every lottery tile wins and whose header nbits admit the
    resulting jackpot, so its proofs verify and submit."""
    return _job_for(0x207FFFFF, MAX_TARGET)
