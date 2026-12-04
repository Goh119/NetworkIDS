
"""
NetworkIDS Unit Testing
-----------------------
Module: Flow Builder
Test Case: UT05 - Bidirectional Flow Grouping
"""

import csv

import pandas as pd

from scapy.all import Ether, IP, TCP

from src.packet_parser import (
    PACKET_COLUMNS,
    parse_packet,
    reset_mac_ip_tracking,
)

from src.flow_builder import build_flows_streaming


def test_ut05_bidirectional_flow_grouping(tmp_path):
    """
    UT05: Verify that forward and reverse TCP packets
    are grouped into one bidirectional network flow.

    The packets are deliberately processed in separate
    CSV chunks to exercise the streaming flow builder.
    """

    # Arrange: forward TCP SYN packet.
    forward_packet = (
        Ether(
            src="aa:bb:cc:dd:ee:01",
            dst="aa:bb:cc:dd:ee:02",
        )
        / IP(
            src="192.168.1.10",
            dst="192.168.1.20",
            ttl=64,
        )
        / TCP(
            sport=12345,
            dport=80,
            flags="S",
        )
    )

    # Arrange: reverse TCP SYN-ACK packet.
    reverse_packet = (
        Ether(
            src="aa:bb:cc:dd:ee:02",
            dst="aa:bb:cc:dd:ee:01",
        )
        / IP(
            src="192.168.1.20",
            dst="192.168.1.10",
            ttl=64,
        )
        / TCP(
            sport=80,
            dport=12345,
            flags="SA",
        )
    )

    # Serialize packets to populate automatic fields.
    forward_packet = Ether(bytes(forward_packet))
    reverse_packet = Ether(bytes(reverse_packet))

    forward_packet.time = 1000.0
    reverse_packet.time = 1000.2

    reset_mac_ip_tracking()

    # Parse using the real NetworkIDS packet parser.
    packet_rows = [
        parse_packet(forward_packet, packet_id=1),
        parse_packet(reverse_packet, packet_id=2),
    ]

    # Use isolated temporary files.
    input_csv = tmp_path / "packet_features.csv"
    output_csv = tmp_path / "flow_features.csv"

    with input_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=PACKET_COLUMNS,
        )

        writer.writeheader()
        writer.writerows(packet_rows)

    # Act: run the real streaming flow builder.
    # chunk_size=1 places each packet in a separate chunk.
    flow_count = build_flows_streaming(
        input_path=input_csv,
        output_path=output_csv,
        idle_timeout=120.0,
        chunk_size=1,
    )

    # Read the generated flow result.
    flows = pd.read_csv(output_csv)

    # Assert: only one bidirectional flow is created.
    assert flow_count == 1
    assert len(flows) == 1

    flow = flows.iloc[0]

    # Assert: forward direction follows first packet.
    assert flow["src_ip"] == "192.168.1.10"
    assert flow["dst_ip"] == "192.168.1.20"
    assert int(flow["src_port"]) == 12345
    assert int(flow["dst_port"]) == 80

    # Assert: both packets belong to this flow.
    assert int(flow["flow_packet_count"]) == 2
    assert int(flow["forward_packet_count"]) == 1
    assert int(flow["reverse_packet_count"]) == 1

    # Assert: the flow contains both directions.
    assert int(flow["flow_direction"]) == 1

    # Assert: correct protocol.
    assert int(flow["ip_protocol"]) == 6

    # Assert: flow duration.
    assert abs(
        float(flow["flow_duration"]) - 0.2
    ) < 1e-6

    # Assert: TCP flags from both directions.
    assert int(flow["syn_count"]) == 2
    assert int(flow["ack_count"]) == 1
    assert int(flow["syn_seen"]) == 1
    assert int(flow["syn_ack_seen"]) == 1

def test_ut06_separate_flow_identification(tmp_path):
    """
    UT06: Verify that packets belonging to different
    TCP connections are assigned to separate flows.
    """

    # Arrange: two packets with different source ports.
    packet1 = (
        Ether()
        / IP(
            src="192.168.1.10",
            dst="192.168.1.20",
            ttl=64,
        )
        / TCP(
            sport=12345,
            dport=80,
            flags="S",
        )
    )

    packet2 = (
        Ether()
        / IP(
            src="192.168.1.10",
            dst="192.168.1.20",
            ttl=64,
        )
        / TCP(
            sport=12346,
            dport=80,
            flags="S",
        )
    )

    # Populate automatic packet fields.
    packet1 = Ether(bytes(packet1))
    packet2 = Ether(bytes(packet2))

    packet1.time = 1000.0
    packet2.time = 1000.2

    reset_mac_ip_tracking()

    packet_rows = [
        parse_packet(packet1, packet_id=1),
        parse_packet(packet2, packet_id=2),
    ]

    # Create isolated temporary CSV files.
    input_csv = tmp_path / "packet_features.csv"
    output_csv = tmp_path / "flow_features.csv"

    with input_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=PACKET_COLUMNS,
        )
        writer.writeheader()
        writer.writerows(packet_rows)

    # Act: run the actual NetworkIDS flow builder.
    flow_count = build_flows_streaming(
        input_path=input_csv,
        output_path=output_csv,
        idle_timeout=120.0,
        chunk_size=1,
    )

    flows = pd.read_csv(output_csv)

    # Assert: two separate flows must be generated.
    assert flow_count == 2
    assert len(flows) == 2

    # Assert: each flow has a unique identifier.
    assert flows["flow_id"].nunique() == 2

    # Assert: source ports distinguish the connections.
    assert set(flows["src_port"].astype(int)) == {
        12345,
        12346,
    }

    # Assert: both flows contain one packet each.
    assert all(flows["flow_packet_count"] == 1)

    # Assert: both packets are in the forward direction.
    assert all(flows["forward_packet_count"] == 1)
    assert all(flows["reverse_packet_count"] == 0)

    # Assert: both flows use TCP.
    assert all(flows["ip_protocol"] == 6)


def test_ut07_packet_and_byte_aggregation(tmp_path):
    """
    UT07: Verify correct packet and byte aggregation
    for a bidirectional TCP flow.
    """

    from scapy.all import Raw

    # Arrange: three packets belonging to the same flow.
    packet1 = (
        Ether()
        / IP(src="192.168.1.10", dst="192.168.1.20")
        / TCP(sport=12345, dport=80, flags="S")
        / Raw(load=b"A" * 46)
    )

    packet2 = (
        Ether()
        / IP(src="192.168.1.20", dst="192.168.1.10")
        / TCP(sport=80, dport=12345, flags="SA")
        / Raw(load=b"B" * 96)
    )

    packet3 = (
        Ether()
        / IP(src="192.168.1.10", dst="192.168.1.20")
        / TCP(sport=12345, dport=80, flags="A")
        / Raw(load=b"C" * 146)
    )

    # Serialize packets to populate automatic fields.
    packet1 = Ether(bytes(packet1))
    packet2 = Ether(bytes(packet2))
    packet3 = Ether(bytes(packet3))

    packet1.time = 1000.0
    packet2.time = 1000.1
    packet3.time = 1000.2

    # Ensure controlled packet sizes.
    assert len(packet1) == 100
    assert len(packet2) == 150
    assert len(packet3) == 200

    reset_mac_ip_tracking()

    # Parse packets using the actual NetworkIDS parser.
    packet_rows = [
        parse_packet(packet1, packet_id=1),
        parse_packet(packet2, packet_id=2),
        parse_packet(packet3, packet_id=3),
    ]

    # Create temporary input/output files.
    input_csv = tmp_path / "packet_features.csv"
    output_csv = tmp_path / "flow_features.csv"

    with input_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=PACKET_COLUMNS,
        )

        writer.writeheader()
        writer.writerows(packet_rows)

    # Act: execute the real flow builder.
    flow_count = build_flows_streaming(
        input_path=input_csv,
        output_path=output_csv,
        idle_timeout=120.0,
        chunk_size=2,
    )

    flows = pd.read_csv(output_csv)

    # Assert: one flow is generated.
    assert flow_count == 1
    assert len(flows) == 1

    flow = flows.iloc[0]

    # Assert: overall packet and byte counts.
    assert int(flow["flow_packet_count"]) == 3
    assert int(flow["flow_byte_count"]) == 450

    # Assert: forward direction.
    assert int(flow["forward_packet_count"]) == 2
    assert int(flow["forward_byte_count"]) == 300

    # Assert: reverse direction.
    assert int(flow["reverse_packet_count"]) == 1
    assert int(flow["reverse_byte_count"]) == 150

    # Assert: correct average frame length.
    assert float(flow["frame_length_mean"]) == 150.0

    # Assert: bidirectional flow detected.
    assert int(flow["flow_direction"]) == 1


def test_ut08_flow_statistics_calculation(tmp_path):
    """
    UT08: Verify flow duration, IAT statistics,
    directional counts, and TCP handshake indicators.
    """

    import pytest

    # Arrange: controlled TCP handshake and data packet.
    packet_specs = [
        # timestamp, source, destination, sport, dport, flags
        (1000.0, "192.168.1.10", "192.168.1.20", 12345, 80, "S"),
        (1000.1, "192.168.1.20", "192.168.1.10", 80, 12345, "SA"),
        (1000.3, "192.168.1.10", "192.168.1.20", 12345, 80, "A"),
        (1000.6, "192.168.1.10", "192.168.1.20", 12345, 80, "PA"),
    ]

    reset_mac_ip_tracking()
    packet_rows = []

    for packet_id, (
        timestamp,
        src_ip,
        dst_ip,
        sport,
        dport,
        flags,
    ) in enumerate(packet_specs, start=1):

        original_packet = (
            Ether()
            / IP(src=src_ip, dst=dst_ip, ttl=64)
            / TCP(
                sport=sport,
                dport=dport,
                flags=flags,
            )
        )

        packet = Ether(bytes(original_packet))
        packet.time = timestamp

        packet_rows.append(
            parse_packet(packet, packet_id=packet_id)
        )

    # Create isolated temporary CSV files.
    input_csv = tmp_path / "packet_features.csv"
    output_csv = tmp_path / "flow_features.csv"

    with input_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=PACKET_COLUMNS,
        )
        writer.writeheader()
        writer.writerows(packet_rows)

    # Act: execute the real streaming flow builder.
    flow_count = build_flows_streaming(
        input_path=input_csv,
        output_path=output_csv,
        idle_timeout=120.0,
        chunk_size=2,
    )

    flows = pd.read_csv(output_csv)

    # Assert: one flow containing all four packets.
    assert flow_count == 1
    assert len(flows) == 1

    flow = flows.iloc[0]

    assert int(flow["flow_packet_count"]) == 4
    assert int(flow["forward_packet_count"]) == 3
    assert int(flow["reverse_packet_count"]) == 1
    assert int(flow["flow_direction"]) == 1

    # Assert: flow duration.
    assert float(flow["flow_duration"]) == pytest.approx(
        0.6, abs=1e-6
    )

    # Expected IAT values: 0.1, 0.2, 0.3.
    expected_iats = [0.1, 0.2, 0.3]
    expected_mean = sum(expected_iats) / len(expected_iats)
    expected_variance = sum(
        (iat - expected_mean) ** 2
        for iat in expected_iats
    ) / len(expected_iats)

    expected_std = expected_variance ** 0.5

    # Assert: inter-arrival time statistics.
    assert float(flow["iat_min"]) == pytest.approx(
        0.1, abs=1e-6
    )
    assert float(flow["iat_mean"]) == pytest.approx(
        0.2, abs=1e-6
    )
    assert float(flow["iat_max"]) == pytest.approx(
        0.3, abs=1e-6
    )
    assert float(flow["iat_std"]) == pytest.approx(
        expected_std, abs=1e-6
    )

    # Assert: TCP flag counters.
    assert int(flow["syn_count"]) == 2
    assert int(flow["ack_count"]) == 3
    assert int(flow["psh_count"]) == 1
    assert int(flow["fin_count"]) == 0
    assert int(flow["rst_count"]) == 0

    # Assert: TCP handshake indicators.
    assert int(flow["syn_seen"]) == 1
    assert int(flow["syn_ack_seen"]) == 1
    assert int(flow["ack_after_syn_ack"]) == 1


def test_ut38_empty_packet_input_handling(tmp_path):
    """
    UT38: Verify that the Flow Builder handles
    a packet CSV containing headers but no packet rows.

    Expected:
    - Zero flows generated.
    - Valid output CSV created.
    - Output contains correct columns.
    - No unhandled exception.
    """

    from src.flow_builder import FLOW_COLUMNS

    # Arrange: create an empty packet CSV with headers.
    input_csv = tmp_path / "empty_packet_features.csv"
    output_csv = tmp_path / "empty_flow_features.csv"

    with input_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=PACKET_COLUMNS,
        )

        writer.writeheader()

        # Intentionally do not write packet records.

    # Act: execute the actual NetworkIDS Flow Builder.
    flow_count = build_flows_streaming(
        input_path=input_csv,
        output_path=output_csv,
        idle_timeout=120.0,
        chunk_size=2,
    )

    # Assert: no flows should be generated.
    assert flow_count == 0

    # Assert: output CSV should exist.
    assert output_csv.exists()
    assert output_csv.is_file()

    # Read the output CSV.
    flows = pd.read_csv(output_csv)

    # Assert: CSV contains zero flow records.
    assert len(flows) == 0
    assert flows.empty

    # Assert: the output retains its expected schema.
    assert len(flows.columns) == len(FLOW_COLUMNS)

    assert set(flows.columns) == set(FLOW_COLUMNS)

    # Assert: important flow fields are present.
    required_fields = [
        "flow_id",
        "timestamp",
        "src_ip",
        "dst_ip",
        "flow_duration",
        "flow_packet_count",
        "flow_byte_count",
        "forward_packet_count",
        "reverse_packet_count",
    ]

    for field in required_fields:
        assert field in flows.columns, (
            f"Missing required flow column: {field}"
        )
