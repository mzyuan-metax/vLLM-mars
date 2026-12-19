# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from importlib import metadata

import vllm_mars.collect_env as collect_env


def test_plugin_version_is_reported():
    assert collect_env.get_vllm_mars_version() == metadata.version("vllm-mars")


def test_hpcc_sdk_version_reads_hpcc_version_file(monkeypatch):
    observed = []

    def run_lambda(command):
        observed.append(command)
        return 0, "Version:3.10.1.11", ""

    monkeypatch.setenv("HPCC_PATH", "/opt/hpcc")
    assert collect_env.get_hpcc_sdk_version(run_lambda) == "3.10.1.11"
    assert observed == [["cat", "/opt/hpcc/Version.txt"]]


def test_gpu_topology_uses_mx_smi_on_linux(monkeypatch):
    observed = []

    def run_lambda(command):
        observed.append(command)
        return 0, "HPCC topology", ""

    monkeypatch.setattr(collect_env, "get_platform", lambda: "linux")
    assert collect_env.get_gpu_topo(run_lambda) == "HPCC topology"
    assert observed == ["ht-smi topo -m"]


def test_environment_report_captures_hpcc_and_filters_secrets(monkeypatch):
    monkeypatch.setenv("HPCC_PATH", "/opt/hpcc")
    monkeypatch.setenv("VLLM_MARS_ENABLE_FA_SPLIT_FORWARD", "0")
    monkeypatch.setenv("HPCC_API_TOKEN", "do-not-print")
    monkeypatch.setenv("UNRELATED_ENV", "ignored")
    report = collect_env.get_env_vars()
    assert "HPCC_PATH=/opt/hpcc" in report
    assert "VLLM_MARS_ENABLE_FA_SPLIT_FORWARD=0" in report
    assert "HPCC_API_TOKEN" not in report
    assert "UNRELATED_ENV" not in report
