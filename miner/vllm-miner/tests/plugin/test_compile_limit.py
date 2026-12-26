"""MAX_JOBS keeps first-start kernel compiles within the memory the process may use."""

import os

import pytest
from vllm_miner.plugin import register

pytestmark = pytest.mark.no_runtime

GIB = 2**30


def _machine(monkeypatch, *, cpus, ram_gib, cgroup_gib):
    import vllm.utils.cpu_resource_utils as resources

    sysconf = {"SC_PAGE_SIZE": GIB, "SC_PHYS_PAGES": ram_gib}
    monkeypatch.setattr(os, "sysconf", sysconf.__getitem__)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(cpus)))
    limit = None if cgroup_gib is None else cgroup_gib * GIB
    monkeypatch.setattr(resources, "get_cgroup_memory_limit", lambda: limit)


@pytest.mark.parametrize(
    "cpus, ram_gib, cgroup_gib, jobs",
    [
        (160, 2048, 512, "56"),  # the container limit, not the machine, bounds it
        (160, 512, None, "56"),
        (32, 64, 512, "7"),  # a container limit above the machine's memory
        (8, 512, None, "8"),  # never more than the CPUs
        (4, 8, None, "1"),  # at least one
    ],
)
def test_parallel_compiles_fit_the_memory(monkeypatch, cpus, ram_gib, cgroup_gib, jobs):
    # Set it first, so pytest removes the value that the call below writes.
    monkeypatch.setenv("MAX_JOBS", "")
    monkeypatch.delenv("MAX_JOBS")
    _machine(monkeypatch, cpus=cpus, ram_gib=ram_gib, cgroup_gib=cgroup_gib)

    register.limit_parallel_compiles()

    assert os.environ["MAX_JOBS"] == jobs


def test_user_set_max_jobs_wins(monkeypatch):
    monkeypatch.setenv("MAX_JOBS", "123")
    _machine(monkeypatch, cpus=8, ram_gib=16, cgroup_gib=None)

    register.limit_parallel_compiles()

    assert os.environ["MAX_JOBS"] == "123"
