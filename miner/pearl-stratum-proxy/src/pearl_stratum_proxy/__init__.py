"""pearl-stratum-proxy: relay a fleet of gateways to a pool over one Stratum connection.

Gateways connect here as if this were the pool. Every gateway gets the pool's
extranonce1; that is safe because Pearl's PoW has no nonce (each attempt draws
fresh random matrices). Shares go upstream under the fleet's POOL_MINING_ADDRESS with
the gateway's extranonce2 unchanged. The pool connection is held only while a
gateway is attached.
"""
