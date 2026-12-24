"""Environment configuration: POOL_* for the pool side (shared with the gateway),
PROXY_* for the fleet side."""

from miner_utils.stratum import PoolConfig
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProxyPoolConfig(PoolConfig):
    # One wallet the pool pays for the whole fleet.
    mining_address: str


class ProxyConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PROXY_")

    bind_host: str = "0.0.0.0"
    bind_port: int = 3333
    # Unset accepts any gateway password.
    password: str = ""
    # Drop a gateway after this many malformed messages. 0 disables.
    max_invalid_submits: int = Field(default=50, ge=0)
    # Quarantine a gateway address once the pool has refused this many more of
    # its shares than it accepted, so one bad rig cannot get the fleet's shared
    # pool connection banned. Counted per address: gateways behind one NAT
    # address share the budget. 0 disables.
    max_pool_rejects: int = Field(default=20, ge=0)
    # How long a quarantined address is refused.
    quarantine_seconds: float = Field(default=600, ge=0)
    # 0 disables the /metrics endpoint.
    metrics_port: int = 8340
    # Loopback by default: /metrics is unauthenticated and names every worker.
    metrics_bind_host: str = "127.0.0.1"
    auth_timeout_seconds: float = Field(default=15, gt=0)
