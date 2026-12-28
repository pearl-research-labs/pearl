from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MinerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="miner_")

    no_gateway: bool = False
    # Offline (no_gateway) runs only: move the job to a new parent block every this many
    # seconds, so benchmarks see job changes as on a live chain. 0 keeps one job.
    offline_job_rotate_s: float = Field(default=0.0, ge=0.0)
    no_mining: bool = False
    skip_block_submission: bool = False
    # Bound proof construction plus gateway RPC work accepted from GPU owners.
    submission_inflight_limit: int = Field(default=8, ge=1)
    register_quantization: bool = True
    # Benchmark mode, not protocol-valid: the first mining job stays the job for the life
    # of the process (later gateway jobs and stale-job retirements are ignored), so B is
    # prepared once at load and its host planes need not be kept.
    pin_mining_job: bool = False
    # B is prepared only on the CPU: every mined layer publishes its first B at load and
    # frees its GPU planes (as under pin_mining_job) but keeps host planes, and the CPU B
    # service prepares the B of every later job. A layer whose next B is not ready when its
    # ancestor expires stops mining until it is (there are no GPU planes to prepare it from).
    cpu_b_only: bool = False
    # Keep each mined layer's host planes in unnamed files in this directory (local disk,
    # not tmpfs) instead of anonymous memory. They stay in the page cache while memory is
    # free and are read back from disk otherwise, so they do not compete with pinned host
    # memory such as a KV cache tier. Empty keeps them in memory.
    host_planes_dir: str | None = None
