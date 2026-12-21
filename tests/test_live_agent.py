from swarmlab.harness.live_agent import parse_verify_envelope


def test_verify_envelope_tolerates_host_telemetry() -> None:
    parsed = parse_verify_envelope(
        {
            "node": "worker",
            "daemon_id": "daemon",
            "environment_digest": "a" * 64,
            "base_sha": "b" * 40,
            "patch_sha256": "c" * 64,
            "verify_cmd_sha256": "d" * 64,
            "host_telemetry": {"cycles": 12},
            "runner_receipt": {
                "run_id": "run",
                "node": "worker",
                "exit_code": 0,
                "stdout": "",
                "stderr": "",
                "vm_wall_ms": 1.0,
                "total_ms": 2.0,
                "timed_out": False,
                "network_mode": "none",
                "rootfs_read_only": True,
                "guest_uid": 1000,
                "network_interfaces": 0,
                "firecracker_rc": 0,
            },
        }
    )
    assert parsed.runner.run_id == "run"
