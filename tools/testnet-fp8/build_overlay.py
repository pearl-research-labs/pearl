#!/usr/bin/env python3
"""Write a Go build overlay for a one-block, offline Pearl testnet canary."""

import argparse
import json
from pathlib import Path


CONFIGURE = """
// configureFP8Bootstrap runs only in the locally built bootstrap canary.
func configureFP8Bootstrap() error {
	rawParent := os.Getenv("PEARL_FP8_BOOTSTRAP_PARENT")
	parent, err := chainhash.NewHashFromStr(rawParent)
	if len(rawParent) != chainhash.MaxHashStringSize || err != nil || *parent == (chainhash.Hash{}) {
		return fmt.Errorf("set PEARL_FP8_BOOTSTRAP_PARENT to the full, verified predecessor hash")
	}
	if !(cfg.TestNet || cfg.TestNet2) {
		return fmt.Errorf("FP8 bootstrap requires testnet or testnet2")
	}
	expectedParent := "e2819ebe9dfa8da0f43f63171da31fd3b00b0807282fbaba0743e8ef4816be74"
	if cfg.TestNet2 {
		expectedParent = "141308b03b9e1778d95441789dcc40619efa83e97438d92d2894cb0d20960be9"
	}
	if parent.String() != expectedParent {
		return fmt.Errorf("FP8 bootstrap predecessor does not match the verified hash for this testnet")
	}
	if !cfg.DisableListen || !cfg.DisableDNSSeed || !cfg.BlocksOnly ||
		len(cfg.ConnectPeers) != 1 || cfg.ConnectPeers[0] != "127.0.0.1:1" ||
		len(cfg.AddPeers) != 0 || cfg.Proxy != "" || cfg.OnionProxy != "" || cfg.Generate {
		return fmt.Errorf("FP8 bootstrap requires --nolisten --nodnsseed --blocksonly --connect=127.0.0.1:1 and no proxy or CPU miner")
	}
	if cfg.DisableRPC || len(cfg.RPCListeners) != 1 || cfg.RPCUser == "" || cfg.RPCPass == "" {
		return fmt.Errorf("FP8 bootstrap requires one authenticated RPC listener on 127.0.0.1")
	}
	host, _, err := net.SplitHostPort(cfg.RPCListeners[0])
	if err != nil || host != "127.0.0.1" {
		return fmt.Errorf("FP8 bootstrap RPC must listen on 127.0.0.1")
	}

	fp8BootstrapParent = *parent
	return nil
}
"""

CHECK_PARENT = """
	// A locally built bootstrap binary may only serve work at the pinned
	// first V4 height. It does not change chain currentness or consensus.
	forkHeight := s.cfg.ChainParams.Fp8ForkHeight
	best := s.cfg.Chain.BestSnapshot()
	if forkHeight < 1 || best.Height != forkHeight-1 || best.Hash != fp8BootstrapParent {
		return nil, &btcjson.RPCError{
			Code: btcjson.ErrRPCClientInInitialDownload,
			Message: fmt.Sprintf("FP8 bootstrap requires parent %s at height %d, got %s at height %d",
				fp8BootstrapParent, forkHeight-1, best.Hash, best.Height),
		}
	}
	if request != nil && request.LongPollID != "" {
		return nil, &btcjson.RPCError{
			Code: btcjson.ErrRPCInvalidParameter,
			Message: "FP8 bootstrap only supports ordinary template polling",
		}
	}

"""

CHECK_TEMPLATE = """
	result, err := state.blockTemplateResult(useCoinbaseValue, nil)
	if err != nil {
		return nil, err
	}
	if result.Height != int64(forkHeight) || result.PreviousHash != fp8BootstrapParent.String() ||
		result.RequiredCertVersion != uint32(wire.CertificateVersionV4) ||
		result.Bits != strconv.FormatUint(uint64(s.cfg.ChainParams.PowLimitBits), 16) {
		return nil, &btcjson.RPCError{
			Code: btcjson.ErrRPCInternal.Code,
			Message: "FP8 bootstrap template must extend the pinned parent at the first V4 height and use the stale-tip minimum difficulty",
		}
	}
	return result, nil
"""

CHECK_CANDIDATE = """
	best := s.cfg.Chain.BestSnapshot()
	forkHeight := s.cfg.ChainParams.Fp8ForkHeight
	header := block.MsgBlock().BlockHeader()
	cert := block.MsgBlock().BlockCertificate()
	if forkHeight < 1 || best.Height != forkHeight-1 || best.Hash != fp8BootstrapParent ||
		header.PrevBlock != fp8BootstrapParent || cert == nil || cert.Version() != wire.CertificateVersionV4 ||
		header.Bits != s.cfg.ChainParams.PowLimitBits || header.Timestamp.Before(s.cfg.TimeSource.AdjustedTime().Add(-24 * time.Hour)) {
		return "rejected: FP8 bootstrap requires a fresh V4 block extending the pinned parent at minimum difficulty", nil
	}

"""


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"unexpected pearld source around {old.splitlines()[0]!r}")
    return source.replace(old, new, 1)


def replace_handler_section(source, handler_name, transform):
    start = source.index(f"func {handler_name}(")
    end = source.index("\n}\n", start)
    return source[:start] + transform(source[start:end]) + source[end:]


def patch_rpc(source):
    source = replace_once(
        source,
        "// API version constants",
        "var fp8BootstrapParent chainhash.Hash\n\n// API version constants",
    )

    def pin_templates(handler):
        start = handler.index("\t// Return an error if there are no peers connected")
        end = handler.index("\t// Protect concurrent access", start)
        handler = handler[:start] + CHECK_PARENT.lstrip("\n") + handler[end:]
        return replace_once(
            handler,
            "\treturn state.blockTemplateResult(useCoinbaseValue, nil)",
            CHECK_TEMPLATE.strip("\n"),
        )

    def pin_submissions(handler):
        marker = "\t// Process this block using the same rules"
        handler = replace_once(handler, marker, CHECK_CANDIDATE.lstrip("\n") + marker)
        marker = '\trpcsLog.Infof("Accepted block %s via submitblock", block.Hash())'
        return replace_once(
            handler,
            marker,
            "\tif s.cfg.Chain.BestSnapshot().Hash != *block.Hash() {\n"
            '\t\treturn "rejected: submitted block did not become the bootstrap tip", nil\n'
            "\t}\n\n" + marker,
        )

    def disable_peer_rpc(handler):
        start = handler.index("{\n", handler.index(") (interface{}, error)"))
        return (
            handler[: start + 2]
            + '\treturn nil, &btcjson.RPCError{Code: btcjson.ErrRPCMisc, Message: "peer changes are disabled on the offline FP8 bootstrap node"}'
        )

    source = replace_handler_section(source, "handleGetBlockTemplateRequest", pin_templates)
    source = replace_handler_section(source, "handleSubmitBlock", pin_submissions)
    for handler_name in ("handleAddNode", "handleNode"):
        source = replace_handler_section(source, handler_name, disable_peer_rpc)
    return source


def build_overlay(repo, output):
    main = repo / "node/btcd.go"
    rpc = repo / "node/rpcserver.go"
    main_text = main.read_text(encoding="utf-8")
    main_text = replace_once(
        main_text,
        '\t"github.com/pearl-research-labs/pearl/node/blockchain/indexers"\n',
        '\t"github.com/pearl-research-labs/pearl/node/blockchain/indexers"\n'
        '\t"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"\n',
    )
    main_text = replace_once(
        main_text,
        "\tcfg = tcfg\n",
        "\tcfg = tcfg\n\tif err := configureFP8Bootstrap(); err != nil {\n\t\tfmt.Fprintln(os.Stderr, err)\n\t\treturn err\n\t}\n",
    )
    replacements = {
        main: main_text + CONFIGURE,
        rpc: patch_rpc(rpc.read_text(encoding="utf-8")),
    }

    output.mkdir(mode=0o700)
    mapping = {}
    for original, text in replacements.items():
        replacement = output / original.name
        replacement.write_text(text, encoding="utf-8")
        mapping[str(original)] = str(replacement)
    overlay = output / "overlay.json"
    overlay.write_text(json.dumps({"Replace": mapping}, indent=2) + "\n", encoding="utf-8")
    return overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="pearl checkout root")
    parser.add_argument("output", type=Path, help="new directory for the generated overlay")
    args = parser.parse_args()
    try:
        print(build_overlay(args.repo.resolve(), args.output.resolve()))
    except (OSError, ValueError) as error:
        parser.exit(1, f"FP8 bootstrap overlay: {error}\n")


if __name__ == "__main__":
    main()
