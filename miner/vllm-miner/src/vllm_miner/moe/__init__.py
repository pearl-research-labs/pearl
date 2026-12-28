"""Mixture-of-experts layers: routing, serving from the published B', mining
prefill on the routed rows, and mining decode on a synthetic pad block appended
to each expert's rows (the real decode rows are served, not mined)."""
