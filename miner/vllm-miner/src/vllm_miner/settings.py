"""Process runtime settings (PEARL_* and MINER_*)."""

import re
from collections.abc import Iterable
from functools import cache
from typing import Annotated, Literal, cast

from miner_base.settings import MinerSettings
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def parse_cpu_list(value: str) -> tuple[int, ...]:
    """Parse a Linux cpulist ('0-3,8,10-11') into ordered CPU indices."""
    cpus: list[int] = []
    for part in filter(None, (part.strip() for part in value.split(","))):
        matched = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if matched is None:
            raise ValueError(f"malformed cpulist entry {part!r} in {value!r}")
        first = int(matched[1])
        last = int(matched[2] or first)
        if last < first:
            raise ValueError(f"reversed cpulist range {part!r} in {value!r}")
        cpus.extend(range(first, last + 1))
    return tuple(cpus)


class RuntimeSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="pearl_")

    ignored_layers: Annotated[tuple[str, ...], NoDecode] = ()
    winner_check_inflight_limit: int = Field(default=8, ge=1)
    oom_cooldown_s: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    recon_chunk_rows: int = Field(default=4096, ge=1)
    cpu_b_prepare_threads: int = Field(default=8, ge=1)
    cpu_b_prepare_cpus: Annotated[tuple[int, ...] | Literal["auto"], NoDecode] = ()
    cpu_b_replace_lead: int = Field(default=1, ge=1, le=3)

    @field_validator("ignored_layers", mode="before")
    @classmethod
    def _parse_ignored_layers(cls, value: object) -> object:
        if isinstance(value, str):
            value = tuple(part.strip() for part in value.split(",") if part.strip())
        entries = tuple(str(v) for v in cast(Iterable[object], value))
        for entry in entries:
            if entry.startswith("re:"):
                try:
                    re.compile(entry[3:])
                except re.error as exc:
                    raise ValueError(f"invalid ignored-layers regex {entry!r}: {exc}") from exc
        return entries

    @field_validator("cpu_b_prepare_cpus", mode="before")
    @classmethod
    def _parse_cpu_list(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        if value.strip().lower() == "auto":
            return "auto"
        return parse_cpu_list(value)


_settings: RuntimeSettings | None = None
_miner_settings: MinerSettings | None = None


def runtime_settings() -> RuntimeSettings:
    global _settings
    if _settings is None:
        _settings = RuntimeSettings()
    return _settings


def miner_settings() -> MinerSettings:
    global _miner_settings
    if _miner_settings is None:
        _miner_settings = MinerSettings()
    return _miner_settings


def set_miner_settings(settings: MinerSettings) -> None:
    global _miner_settings
    _miner_settings = settings


def load_time_cpu_b(settings: MinerSettings | None = None) -> bool:
    """MINER_PIN_MINING_JOB or MINER_CPU_B_ONLY with mining on: each layer's B is prepared on
    the CPU and published at load, and its GPU planes are freed."""
    if settings is None:
        settings = miner_settings()
    return (settings.pin_mining_job or settings.cpu_b_only) and not settings.no_mining


def pinned_regeneration() -> bool:
    """MINER_PIN_MINING_JOB with mining on: each layer's B is prepared once at load and its
    host planes give way to regeneration from the checkpoint."""
    settings = miner_settings()
    return settings.pin_mining_job and not settings.no_mining


@cache
def _compiled(entry: str) -> re.Pattern[str]:
    return re.compile(entry[3:])


def is_layer_ignored(prefix: str, ignored_layers: tuple[str, ...]) -> bool:
    for entry in ignored_layers:
        if entry.startswith("re:"):
            if _compiled(entry).match(prefix):
                return True
        elif entry == prefix:
            return True
    return False
