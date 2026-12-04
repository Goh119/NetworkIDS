
"""
NetworkIDS Unit Testing
-----------------------
Module: Packet Parser
Test Case: UT01 - IPv4/TCP Header Extraction
"""

from scapy.all import Ether, IP, TCP

from src.packet_parser import (
    parse_packet,
    reset_mac_ip_tracking,
)


def test_ut01_ipv4_tcp_header_extraction():
    """
    UT01: Verify correct extraction of L2-L4
    header fields from a controlled IPv4/TCP packet.
    """

    # Arrange: create a packet with known header values.
    original_packet = (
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
            window=4096,
        )
    )

    # Serialize and rebuild the packet so that
    # automatic IP/TCP fields are populated.
    packet = Ether(bytes(original_packet))
    packet.time = 1000.0

    # Clear previous capture-local MAC-IP observations.
    reset_mac_ip_tracking()

    # Act: call the actual NetworkIDS parser.
    result = parse_packet(
        pkt=packet,
        packet_id=1,
    )

    # Assert: packet metadata.
    assert result["packet_id"] == 1
    assert result["timestamp"] == 1000.0
    assert result["frame_length"] == len(packet)

    # Assert: Layer 2 fields.
    assert result["src_mac"] == "aa:bb:cc:dd:ee:01"
    assert result["dst_mac"] == "aa:bb:cc:dd:ee:02"
    assert result["eth_type"] == 0x0800

    # Assert: Layer 3 IPv4 fields.
    assert result["ip_version"] == 4
    assert result["src_ip"] == "192.168.1.10"
    assert result["dst_ip"] == "192.168.1.20"
    assert result["ttl"] == 64
    assert result["ip_protocol"] == 6
    assert result["ip_header_length"] == 20
    assert result["ip_total_length"] == len(bytes(packet[IP]))

    # Assert: Layer 4 TCP fields.
    assert result["l4_protocol"] == "TCP"
    assert result["src_port"] == 12345
    assert result["dst_port"] == 80
    assert result["tcp_window"] == 4096
    assert result["tcp_header_length"] == 20

    # Assert: TCP flags.
    assert result["tcp_syn"] == 1
    assert result["tcp_ack"] == 0
    assert result["tcp_fin"] == 0
    assert result["tcp_rst"] == 0
    assert result["tcp_psh"] == 0
    assert result["tcp_urg"] == 0

    # Assert: capture-local MAC-IP consistency.
    assert result["src_ip_mac_consistent"] == 1
    assert result["src_ip_mac_seen_mac_count"] == 1
    assert result["src_mac_ip_spoof_suspect"] == 0

def test_ut02_ipv4_udp_header_extraction():
    """
    UT02: Verify correct extraction of L2-L4
    header fields from a controlled IPv4/UDP packet.
    """

    from scapy.all import UDP

    # Arrange
    original_packet = (
        Ether(
            src="aa:bb:cc:dd:ee:03",
            dst="aa:bb:cc:dd:ee:04",
        )
        / IP(
            src="192.168.1.30",
            dst="8.8.8.8",
            ttl=128,
        )
        / UDP(
            sport=54321,
            dport=53,
        )
    )

    packet = Ether(bytes(original_packet))
    packet.time = 2000.0

    reset_mac_ip_tracking()

    # Act
    result = parse_packet(
        pkt=packet,
        packet_id=2,
    )

    # Assert: Metadata
    assert result["packet_id"] == 2
    assert result["timestamp"] == 2000.0
    assert result["frame_length"] == len(packet)

    # Assert: Layer 2
    assert result["src_mac"] == "aa:bb:cc:dd:ee:03"
    assert result["dst_mac"] == "aa:bb:cc:dd:ee:04"
    assert result["eth_type"] == 0x0800

    # Assert: Layer 3
    assert result["ip_version"] == 4
    assert result["src_ip"] == "192.168.1.30"
    assert result["dst_ip"] == "8.8.8.8"
    assert result["ttl"] == 128
    assert result["ip_protocol"] == 17
    assert result["ip_header_length"] == 20

    # Assert: Layer 4
    assert result["l4_protocol"] == "UDP"
    assert result["src_port"] == 54321
    assert result["dst_port"] == 53

    # Assert: TCP-only fields must remain None
    assert result["tcp_window"] is None
    assert result["tcp_header_length"] is None

    assert result["tcp_syn"] is None
    assert result["tcp_ack"] is None
    assert result["tcp_fin"] is None
    assert result["tcp_rst"] is None
    assert result["tcp_psh"] is None
    assert result["tcp_urg"] is None

    # Assert: MAC-IP consistency
    assert result["src_ip_mac_consistent"] == 1
    assert result["src_mac_ip_spoof_suspect"] == 0

def test_ut03_non_tcp_udp_packet_handling():
    """
    UT03: Verify correct handling of IPv4 packets
    without TCP or UDP headers.
    """

    from scapy.all import ICMP

    # Arrange: create an IPv4/ICMP packet.
    original_packet = (
        Ether(
            src="aa:bb:cc:dd:ee:05",
            dst="aa:bb:cc:dd:ee:06",
        )
        / IP(
            src="192.168.1.50",
            dst="192.168.1.1",
            ttl=64,
        )
        / ICMP(
            type=8,
            code=0,
        )
    )

    # Serialize to populate automatic header fields.
    packet = Ether(bytes(original_packet))
    packet.time = 3000.0

    reset_mac_ip_tracking()

    # Act: use the actual NetworkIDS parser.
    result = parse_packet(
        pkt=packet,
        packet_id=3,
    )

    # Assert: packet metadata.
    assert result["packet_id"] == 3
    assert result["timestamp"] == 3000.0

    # Assert: IPv4 information.
    assert result["ip_version"] == 4
    assert result["src_ip"] == "192.168.1.50"
    assert result["dst_ip"] == "192.168.1.1"
    assert result["ttl"] == 64
    assert result["ip_protocol"] == 1

    # Assert: ICMP is correctly identified.
    assert result["l4_protocol"] == "ICMP"

    # Assert: ICMP has no TCP/UDP ports.
    assert result["src_port"] is None
    assert result["dst_port"] is None

    # Assert: TCP-only fields are not populated.
    assert result["tcp_window"] is None
    assert result["tcp_header_length"] is None

    assert result["tcp_syn"] is None
    assert result["tcp_ack"] is None
    assert result["tcp_fin"] is None
    assert result["tcp_rst"] is None
    assert result["tcp_psh"] is None
    assert result["tcp_urg"] is None

    # Assert: TCP/UDP checksum validation
    # is not applicable to ICMP.
    assert result["l4_checksum_valid"] is None

    # Assert: MAC-IP tracking.
    assert result["src_ip_mac_consistent"] == 1

def test_ut04_packet_feature_record_generation():
    """
    UT04: Verify that the generated packet feature
    record matches the expected PACKET_COLUMNS schema
    and preserves None for non-applicable fields.
    """

    from scapy.all import ICMP
    from src.packet_parser import PACKET_COLUMNS

    # Arrange: create a controlled IPv4/ICMP packet.
    original_packet = (
        Ether(
            src="aa:bb:cc:dd:ee:07",
            dst="aa:bb:cc:dd:ee:08",
        )
        / IP(
            src="10.0.0.10",
            dst="10.0.0.20",
            ttl=64,
        )
        / ICMP(
            type=8,
            code=0,
        )
    )

    packet = Ether(bytes(original_packet))
    packet.time = 4000.0

    reset_mac_ip_tracking()

    # Act: generate the packet feature record.
    result = parse_packet(
        pkt=packet,
        packet_id=4,
    )

    # Assert: the output is a dictionary.
    assert isinstance(result, dict)

    # Assert: all defined packet columns are present,
    # with no extra or missing columns.
    assert list(result.keys()) == PACKET_COLUMNS

    # Assert: metadata is correctly recorded.
    assert result["packet_id"] == 4
    assert result["timestamp"] == 4000.0
    assert result["frame_length"] == len(packet)

    # Assert: expected header values.
    assert result["src_mac"] == "aa:bb:cc:dd:ee:07"
    assert result["dst_mac"] == "aa:bb:cc:dd:ee:08"

    assert result["ip_version"] == 4
    assert result["src_ip"] == "10.0.0.10"
    assert result["dst_ip"] == "10.0.0.20"
    assert result["ttl"] == 64
    assert result["l4_protocol"] == "ICMP"

    # Assert: VLAN fields must remain None
    # because this packet has no VLAN tag.
    assert result["vlan_id"] is None
    assert result["vlan_priority"] is None

    # Assert: TCP/UDP ports are not applicable.
    assert result["src_port"] is None
    assert result["dst_port"] is None

    # Assert: TCP-only fields remain None.
    tcp_only_fields = [
        "tcp_window",
        "tcp_header_length",
        "tcp_syn",
        "tcp_ack",
        "tcp_fin",
        "tcp_rst",
        "tcp_psh",
        "tcp_urg",
    ]

    for field in tcp_only_fields:
        assert result[field] is None, (
            f"{field} should be None for ICMP."
        )

    # Assert: TCP/UDP checksum validation
    # is not applicable to an ICMP packet.
    assert result["l4_checksum_valid"] is None

    # Assert: MAC-IP information is generated.
    assert result["src_ip_mac_consistent"] == 1
    assert result["src_ip_mac_seen_mac_count"] == 1
    assert result["src_mac_ip_spoof_suspect"] == 0