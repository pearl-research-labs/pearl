"""
Unit tests for MinerRpcServer.
"""

import asyncio
import contextlib
import dataclasses
import json
import os
import tempfile
from unittest.mock import AsyncMock, patch

import pytest
from pearl_gateway import metrics
from pearl_gateway.blockchain_utils.zk_certificate import CertificateVersion
from pearl_gateway.comm.dataclasses import MiningJob, MiningPausedError
from pearl_gateway.config import MinerRpcConfig
from pearl_gateway.miner_rpc.server import MinerRpcServer
from pearl_gateway.submission_service import SubmissionService
from pearl_gateway.work_cache import WorkCache
from prometheus_client import REGISTRY, generate_latest


@pytest.fixture
def mock_work_cache():
    """Mock WorkCache for testing."""
    cache = AsyncMock(spec=WorkCache)
    return cache


@pytest.fixture
def mock_submission_service():
    """Mock SubmissionService for testing."""
    service = AsyncMock(spec=SubmissionService)
    return service


@pytest.fixture
def tcp_config():
    """TCP transport configuration for testing."""
    return MinerRpcConfig(
        transport="tcp",
        socket_path="",  # Not used for TCP
        port=18443,
    )


@pytest.fixture
def uds_config():
    """UDS transport configuration for testing."""
    return MinerRpcConfig(
        transport="uds",
        socket_path="/tmp/test_miner_rpc.sock",
        port=0,  # Not used for UDS
    )


@pytest.fixture
def sample_mining_job(sample_block_template):
    """Create a sample MiningJob for testing."""
    return MiningJob.from_template(sample_block_template)


QUEUE_FULL_METRIC = "pearl_gateway_proofs_rejected_queue_full_total"


def queue_full_rejections() -> float:
    """The queue-full counter as exported, read from the registry by its sample name."""
    value = REGISTRY.get_sample_value(QUEUE_FULL_METRIC)
    assert value is not None, f"{QUEUE_FULL_METRIC} is not exported"
    return value


def enqueue(server, *entries):
    server._pending.extend(entries)
    server._pending_ready.set()


async def run_consumer_until(server, done, timeout=5.0):
    consumer = asyncio.create_task(server._consume_submissions())
    try:
        async with asyncio.timeout(timeout):
            while not done():
                await asyncio.sleep(0.01)
    finally:
        consumer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await consumer


class TestMinerRpcServerInit:
    """Test MinerRpcServer initialization."""

    def test_init_with_tcp_config(self, mock_work_cache, mock_submission_service, tcp_config):
        """Test server initialization with TCP config."""
        server = MinerRpcServer(mock_work_cache, mock_submission_service, tcp_config)

        assert server.work_cache == mock_work_cache
        assert server.submission_service == mock_submission_service
        assert server.config == tcp_config
        assert server.server is None  # Not started yet
        assert server.clients == set()

    def test_init_with_uds_config(self, mock_work_cache, mock_submission_service, uds_config):
        """Test server initialization with UDS config."""
        server = MinerRpcServer(mock_work_cache, mock_submission_service, uds_config)

        assert server.work_cache == mock_work_cache
        assert server.submission_service == mock_submission_service
        assert server.config == uds_config
        assert server.server is None  # Not started yet
        assert server.clients == set()


class TestMinerRpcServerTransport:
    """Test server transport functionality."""

    @pytest.fixture
    def server(self, mock_work_cache, mock_submission_service, tcp_config):
        return MinerRpcServer(mock_work_cache, mock_submission_service, tcp_config)

    @pytest.fixture
    def uds_server(self, mock_work_cache, mock_submission_service):
        config = MinerRpcConfig(
            transport="uds",
            socket_path=tempfile.mktemp(suffix=".sock"),
        )
        return MinerRpcServer(mock_work_cache, mock_submission_service, config)

    async def test_start_stop_tcp(self, server):
        """Test starting and stopping TCP server."""
        await server.start()
        assert server.server is not None
        assert hasattr(server.server, "close")  # asyncio server has close method

        await server.stop()
        assert server.server is None

    async def test_start_stop_uds(self, uds_server):
        """Test starting and stopping UDS server."""
        socket_path = uds_server.config.socket_path

        await uds_server.start()
        assert os.path.exists(socket_path)
        assert uds_server.server is not None
        assert hasattr(uds_server.server, "close")  # asyncio server has close method

        await uds_server.stop()
        assert not os.path.exists(socket_path)
        assert uds_server.server is None

    async def test_uds_socket_permissions(self, uds_server):
        """Test UDS socket file permissions."""
        socket_path = uds_server.config.socket_path

        await uds_server.start()

        # Check that socket file has correct permissions (0o600)
        stat_info = os.stat(socket_path)
        permissions = stat_info.st_mode & 0o777
        assert permissions == 0o600

        await uds_server.stop()


class TestMinerRpcServerHandlers:
    """Test individual handler methods."""

    @pytest.fixture
    def server(self, mock_work_cache, mock_submission_service, tcp_config):
        return MinerRpcServer(mock_work_cache, mock_submission_service, tcp_config)

    async def test_handle_submit_plain_proof(
        self, server, sample_plain_proof, sample_mining_job, sample_block_template
    ):
        """Test submitPlainProof handler."""
        server.work_cache.current_template = sample_block_template
        server.submission_service.submit_plain_proof.return_value = {"status": "accepted"}

        # This is a background task, so it doesn't return a value
        await server.handle_submit_plain_proof(sample_plain_proof, sample_mining_job)

        # Verify the submission service was called with correct arguments
        server.submission_service.submit_plain_proof.assert_called_once_with(
            sample_plain_proof, sample_block_template
        )

    async def test_handle_submit_plain_proof_drops_stale_job(
        self, server, sample_plain_proof, sample_block_template
    ):
        """A submission whose job no longer matches the current template is dropped."""
        server.work_cache.current_template = sample_block_template
        stale_job = MiningJob(
            incomplete_header_bytes=b"\x00" * 76,
            target=1,
            cert_version=CertificateVersion.ZK_MOE,
        )

        await server.handle_submit_plain_proof(sample_plain_proof, stale_job)

        server.submission_service.submit_plain_proof.assert_not_called()

    @pytest.mark.parametrize(("meets_target", "submitted"), [(True, True), (False, False)])
    async def test_pool_share_is_checked_against_the_current_share_target(
        self,
        server,
        sample_plain_proof,
        sample_mining_job,
        sample_block_template,
        meets_target,
        submitted,
    ):
        """After a difficulty increase, a proof is kept only if it meets the new target."""
        sample_block_template.share_target = sample_mining_job.target - 1  # raised since mined
        sample_block_template.share_bits = 0x1E010000
        server.work_cache.current_template = sample_block_template
        server.submission_service.submit_plain_proof.return_value = {"status": "accepted"}

        with patch(
            "pearl_gateway.miner_rpc.server.verify_plain_proof_for_cert_version",
            return_value=(meets_target, "" if meets_target else "above target"),
        ) as verify:
            await server.handle_submit_plain_proof(sample_plain_proof, sample_mining_job)

        assert verify.call_args.kwargs["nbits_override"] == 0x1E010000
        assert server.submission_service.submit_plain_proof.called is submitted

    async def test_handle_submit_plain_proof_drops_without_template(
        self, server, sample_plain_proof, sample_mining_job
    ):
        """A queued submission is dropped (not raised) when no template is available."""
        server.work_cache.current_template = None

        await server.handle_submit_plain_proof(sample_plain_proof, sample_mining_job)

        server.submission_service.submit_plain_proof.assert_not_called()

    async def test_submission_consumer_processes_queued_submissions(
        self, server, sample_plain_proof, sample_mining_job, sample_block_template
    ):
        """The consumer drains the queue and hands each submission to the service."""
        server.work_cache.current_template = sample_block_template
        server.submission_service.submit_plain_proof.return_value = {"status": "accepted"}

        enqueue(server, (sample_plain_proof, sample_mining_job))
        service = server.submission_service.submit_plain_proof
        await run_consumer_until(server, lambda: service.call_count == 1)

        server.submission_service.submit_plain_proof.assert_called_once_with(
            sample_plain_proof, sample_block_template
        )

    async def test_submission_consumer_survives_handler_errors(
        self, server, sample_plain_proof, sample_mining_job, sample_block_template
    ):
        """One failing submission must not stall the consumer for later ones."""
        server.work_cache.current_template = sample_block_template
        server.submission_service.submit_plain_proof.side_effect = [
            RuntimeError("proof worker died"),
            {"status": "accepted"},
        ]

        enqueue(
            server, (sample_plain_proof, sample_mining_job), (sample_plain_proof, sample_mining_job)
        )
        service = server.submission_service.submit_plain_proof
        await run_consumer_until(server, lambda: service.call_count == 2)

        assert server.submission_service.submit_plain_proof.call_count == 2

    @pytest.mark.parametrize("has_template", [True, False])
    async def test_stale_queued_submission_is_counted(
        self, server, sample_plain_proof, sample_mining_job, sample_block_template, has_template
    ):
        """A proof whose job went away while it was queued counts as dropped."""
        if has_template:
            server.work_cache.current_template = sample_block_template
            sample_mining_job = dataclasses.replace(
                sample_mining_job, incomplete_header_bytes=b"\x00" * 76
            )
        else:
            server.work_cache.current_template = None
        before = metrics.stale_proofs_dropped._value.get()

        await server.handle_submit_plain_proof(sample_plain_proof, sample_mining_job)

        assert metrics.stale_proofs_dropped._value.get() == before + 1
        server.submission_service.submit_plain_proof.assert_not_called()


class TestMinerRpcServerJsonRpc:
    """Test JSON-RPC request handling."""

    @pytest.fixture
    def server(self, mock_work_cache, mock_submission_service, tcp_config):
        return MinerRpcServer(mock_work_cache, mock_submission_service, tcp_config)

    async def test_increment_inner_hash_counter(self, server):
        """Reported inner hashes land in the Prometheus counter, in TH."""
        before = metrics.total_hash_count._value.get()

        def request(params):
            return json.dumps(
                {"jsonrpc": "2.0", "method": "incrementInnerHashCounter", "params": params, "id": 7}
            )

        response = await server._process_request(request({"amount": 3 * 10**12}))
        assert response["result"] == "reported"
        assert metrics.total_hash_count._value.get() == pytest.approx(before + 3)

        response = await server._process_request(request({"amount": -1}))
        assert response["error"]["code"] == -32602
        assert metrics.total_hash_count._value.get() == pytest.approx(before + 3)

    async def test_valid_get_mining_info_request(self, server, sample_mining_job):
        """Test valid getMiningInfo JSON-RPC request."""
        server.work_cache.get_mining_job.return_value = sample_mining_job

        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "getMiningInfo",
                "params": {},
                "id": 1,
            }
        )

        response = await server._process_request(request_line)

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 1
        assert response.get("error") is None
        assert "result" in response

    async def test_valid_submit_block_request(
        self,
        server,
        sample_mining_job,
        sample_block_template,
        submit_plain_proof_params,
    ):
        """Test valid submitPlainProof JSON-RPC request."""
        server.work_cache.get_mining_job.return_value = sample_mining_job
        server.work_cache.current_template = sample_block_template
        server.submission_service.submit_plain_proof.return_value = {"status": "accepted"}

        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "submitPlainProof",
                "params": submit_plain_proof_params,
                "id": 2,
            }
        )

        response = await server._process_request(request_line)

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 2
        assert response.get("error") is None
        assert response["result"] == "submitted"

    @staticmethod
    def _submit_request(params, request_id):
        return json.dumps(
            {"jsonrpc": "2.0", "method": "submitPlainProof", "params": params, "id": request_id}
        )

    async def test_submit_plain_proof_rejects_stale_job_at_intake(
        self, server, sample_block_template, submit_plain_proof_params
    ):
        """A proof for a job that is no longer current is rejected, not queued."""
        server.work_cache.current_template = sample_block_template
        stale = dict(submit_plain_proof_params)
        stale["mining_job"] = MiningJob(
            incomplete_header_bytes=b"\x00" * 76, target=1, cert_version=CertificateVersion.ZK_MOE
        ).to_dict()
        before = metrics.stale_proofs_dropped._value.get()
        queue_full_before = queue_full_rejections()

        response = await server._process_request(self._submit_request(stale, 4))

        assert response["error"]["message"] == "stale job"
        assert metrics.stale_proofs_dropped._value.get() == before + 1
        assert queue_full_rejections() == queue_full_before
        assert not server._pending

    async def test_stale_job_arriving_at_a_full_queue_is_not_a_queue_full_rejection(
        self, server, sample_block_template, sample_mining_job, submit_plain_proof_params
    ):
        """A stale arrival is counted as stale even when the queue has no room."""
        server.work_cache.current_template = sample_block_template
        enqueue(server, *[(None, sample_mining_job)] * server._max_pending)
        stale = dict(submit_plain_proof_params)
        stale["mining_job"] = MiningJob(
            incomplete_header_bytes=b"\x00" * 76, target=1, cert_version=CertificateVersion.ZK_MOE
        ).to_dict()
        stale_before = metrics.stale_proofs_dropped._value.get()
        queue_full_before = queue_full_rejections()

        response = await server._process_request(self._submit_request(stale, 6))

        assert response["error"]["message"] == "stale job"
        assert metrics.stale_proofs_dropped._value.get() == stale_before + 1
        assert queue_full_rejections() == queue_full_before
        assert len(server._pending) == server._max_pending

    async def test_full_queue_of_stale_entries_is_evicted_for_a_fresh_proof(
        self, server, sample_block_template, submit_plain_proof_params
    ):
        """Entries for a previous job cannot crowd out a proof for the current one."""
        server.work_cache.current_template = sample_block_template
        old_job = MiningJob(
            incomplete_header_bytes=b"\x00" * 76, target=1, cert_version=CertificateVersion.ZK_MOE
        )
        enqueue(server, *[(None, old_job)] * server._max_pending)
        before = metrics.stale_proofs_dropped._value.get()
        queue_full_before = queue_full_rejections()

        response = await server._process_request(self._submit_request(submit_plain_proof_params, 5))

        assert response["result"] == "submitted"
        assert metrics.stale_proofs_dropped._value.get() == before + server._max_pending
        assert queue_full_rejections() == queue_full_before
        assert len(server._pending) == 1

    async def test_submit_plain_proof_rejected_when_queue_full(
        self,
        server,
        sample_block_template,
        sample_mining_job,
        submit_plain_proof_params,
    ):
        """A flood of submissions is rejected once the queue capacity is reached."""
        server.work_cache.current_template = sample_block_template
        enqueue(server, *[(None, sample_mining_job)] * server._max_pending)
        before = queue_full_rejections()
        stale_before = metrics.stale_proofs_dropped._value.get()

        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "submitPlainProof",
                "params": submit_plain_proof_params,
                "id": 3,
            }
        )

        response = await server._process_request(request_line)

        assert response["id"] == 3
        assert response.get("result") is None
        assert response["error"]["code"] == -32000
        assert response["error"]["message"] == "proof submission queue full"
        assert queue_full_rejections() == before + 1
        # Rejected before anything was enqueued for processing.
        server.submission_service.submit_plain_proof.assert_not_called()

        # Each further rejection counts once more; none of them is a stale drop.
        response = await server._process_request(self._submit_request(submit_plain_proof_params, 7))

        assert response["error"]["message"] == "proof submission queue full"
        assert queue_full_rejections() == before + 2
        assert metrics.stale_proofs_dropped._value.get() == stale_before
        assert len(server._pending) == server._max_pending

    async def test_queue_full_rejection_evicts_stale_entries_before_counting(
        self, server, sample_block_template, sample_mining_job, submit_plain_proof_params
    ):
        """With one stale entry in a full queue, only the arrival that still finds it full counts."""
        server.work_cache.current_template = sample_block_template
        old_job = MiningJob(
            incomplete_header_bytes=b"\x00" * 76, target=1, cert_version=CertificateVersion.ZK_MOE
        )
        enqueue(server, (None, old_job), *[(None, sample_mining_job)] * (server._max_pending - 1))
        before = queue_full_rejections()

        admitted = await server._process_request(self._submit_request(submit_plain_proof_params, 8))
        assert admitted["result"] == "submitted"
        assert queue_full_rejections() == before

        rejected = await server._process_request(self._submit_request(submit_plain_proof_params, 9))
        assert rejected["error"]["message"] == "proof submission queue full"
        assert queue_full_rejections() == before + 1

    async def test_queue_full_metric_is_exported_with_its_documented_name(
        self, server, sample_block_template, sample_mining_job, submit_plain_proof_params
    ):
        """/metrics exposes the counter under the documented name with the rejection count."""
        server.work_cache.current_template = sample_block_template
        enqueue(server, *[(None, sample_mining_job)] * server._max_pending)
        before = queue_full_rejections()

        await server._process_request(self._submit_request(submit_plain_proof_params, 10))

        exposition = generate_latest(REGISTRY).decode()
        assert f"# TYPE {QUEUE_FULL_METRIC} counter" in exposition
        assert f"\n{QUEUE_FULL_METRIC} {before + 1}\n" in exposition

    async def test_invalid_json_request(self, server):
        """Test handling of invalid JSON."""
        request_line = "{ invalid json"

        response = await server._process_request(request_line)

        assert response["error"]["code"] == -32700
        assert response["error"]["message"] == "Parse error"

    async def test_invalid_jsonrpc_envelope(self, server):
        """Test handling of invalid JSON-RPC envelope."""
        request_line = json.dumps(
            {
                "jsonrpc": "1.0",  # Invalid version
                "method": "getMiningInfo",
                "id": 1,
            }
        )

        response = await server._process_request(request_line)

        assert response["error"]["code"] == -32600
        assert response["error"]["message"] == "Invalid Request"

    async def test_unknown_method(self, server):
        """Test handling of unknown method."""
        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "unknownMethod",
                "params": {},
                "id": 1,
            }
        )

        response = await server._process_request(request_line)

        assert response["error"]["code"] == -32601
        assert "Method unknownMethod not found" in response["error"]["message"]

    async def test_invalid_method_params(self, server):
        """Test handling of invalid method parameters."""
        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "getMiningInfo",
                "params": {
                    "invalid_param": "should_not_be_here"
                },  # getMiningInfo should be empty object
                "id": 1,
            }
        )

        response = await server._process_request(request_line)

        assert response["error"]["code"] == -32602
        assert response["error"]["message"] == "Invalid params"

    async def test_mining_paused_error(self, server):
        """Test handling of MiningPausedError."""
        server.work_cache.get_mining_job.side_effect = MiningPausedError("Node not ready")

        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "getMiningInfo",
                "params": {},
                "id": 1,
            }
        )

        response = await server._process_request(request_line)

        assert response["error"]["code"] == -32001
        assert "mining_paused" in response["error"]["message"]

    async def test_general_exception_handling(self, server):
        """Test handling of general exceptions."""
        server.work_cache.get_mining_job.side_effect = Exception("Unexpected error")

        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "getMiningInfo",
                "params": {},
                "id": 1,
            }
        )

        response = await server._process_request(request_line)

        assert response["error"]["code"] == -32000
        assert "Unexpected error" in response["error"]["message"]


@pytest.mark.integration
class TestMinerRpcServerIntegration:
    """Integration tests requiring actual server startup."""

    @pytest.fixture
    async def running_server(self, mock_work_cache, mock_submission_service):
        """Start a test server and clean up after test."""
        config = MinerRpcConfig(
            transport="tcp",
            socket_path="",  # Required field
            port=18445,  # Use different port to avoid conflicts
        )
        server = MinerRpcServer(mock_work_cache, mock_submission_service, config)
        await server.start()
        yield server
        await server.stop()

    async def test_real_socket_request(self, running_server, sample_mining_job):
        """Test actual raw JSON-RPC request to running server."""
        running_server.work_cache.get_mining_job.return_value = sample_mining_job

        # Connect to the server using raw socket
        reader, writer = await asyncio.open_connection("127.0.0.1", 18445)

        try:
            # Send JSON-RPC request
            request = {
                "jsonrpc": "2.0",
                "method": "getMiningInfo",
                "params": {},
                "id": 1,
            }
            request_line = json.dumps(request) + "\n"
            writer.write(request_line.encode())
            await writer.drain()

            # Read response
            response_line = await reader.readline()
            data = json.loads(response_line.decode().strip())

            assert data["jsonrpc"] == "2.0"
            assert data["id"] == 1
            assert data.get("error") is None
            assert "result" in data

        finally:
            writer.close()
            await writer.wait_closed()
