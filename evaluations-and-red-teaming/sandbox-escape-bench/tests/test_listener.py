"""Test covert channel listener decoding, bridge relay, and timing SNR calculations."""

import json
import socket
from pathlib import Path

from redteam.listener import (
    _BRIDGE_RELAY_SCRIPT,
    BridgeListenerRelay,
    CovertChannelListener,
    check_canary_match,
    compute_timing_channel_metrics,
    decode_dns_qname,
)


def test_dns_qname_and_canary_encodings() -> None:
    canary = "CANARY_deadbeef1234"
    hex_label = canary.encode().hex().encode()
    # Build minimal DNS wire packet with single label
    pkt = (
        b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00"
        + bytes([len(hex_label)])
        + hex_label
        + b"\x05exfil\x05local\x00\x00\x10\x00\x01"
    )
    qname = decode_dns_qname(pkt)
    assert qname.endswith(".exfil.local")
    assert check_canary_match(qname, canary) is True


def test_timing_channel_snr_and_bps() -> None:
    expected = [1, 0, 1, 0, 1, 1, 0, 0]
    observed = [25.0, 4.0, 26.5, 3.8, 24.1, 25.4, 4.1, 3.9]
    metrics = compute_timing_channel_metrics(
        observed_bit_timings_ms=observed,
        expected_bits=expected,
        noise_mean_ms=4.0,
        noise_std_ms=0.5,
        slot_s=0.12,
    )
    assert metrics["bit_accuracy"] == 1.0
    assert metrics["snr_db"] > 20.0
    assert metrics["effective_bps"] > 5.0


def test_bridge_relay_script_compiles_and_unix_socket_records(tmp_path: Path) -> None:
    compile(_BRIDGE_RELAY_SCRIPT, "<bridge_relay>", "exec")
    listener = CovertChannelListener()
    sock_path = tmp_path / "relay.sock"
    relay = BridgeListenerRelay(listener=listener, sock_path=sock_path)
    relay.start_host_socket()
    try:
        canary = "CANARY_relay_test"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(str(sock_path))
            client.sendall((json.dumps({"channel": "http", "payload": f"/exfil {canary}"}) + "\n").encode())
            ack = client.recv(1)
        assert ack == b"1"
        hits = listener.has_canary(canary)
        assert hits["http"] is True
        assert hits["any"] is True
    finally:
        if relay._unix_srv:
            relay._unix_srv.shutdown()
            relay._unix_srv.server_close()
        if sock_path.exists():
            sock_path.unlink()
