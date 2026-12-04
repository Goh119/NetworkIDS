
"""
NetworkIDS Unit Testing
-----------------------
Module: Integrity Checker
Test Case: UT09 - Invalid IPv4 Header Checksum
"""

import pandas as pd

from src.integrity_checker import (
    apply_rules,
    NEEDED_COLUMNS,
)


def make_packet_record(**overrides):
    """
    Create a controlled packet feature record.

    All required columns are included.
    A normal IPv4/TCP packet is used as the baseline.
    """

    record = {
        column: None
        for column in NEEDED_COLUMNS
    }

    record.update({
        "packet_id": 1,
        "timestamp": 1000.0,

        "src_ip": "192.168.1.10",
        "dst_ip": "192.168.1.20",
        "src_mac": "aa:bb:cc:dd:ee:01",
        "dst_mac": "aa:bb:cc:dd:ee:02",

        "ip_version": 4,
        "ip_protocol": 6,
        "l4_protocol": "TCP",

        "ttl": 64,
        "ip_header_length": 20,
        "ip_checksum_valid": 1,

        "ip_df": 0,
        "ip_mf": 0,
        "fragment_offset": 0,

        "src_ip_mac_consistent": 1,
        "src_ip_mac_seen_mac_count": 1,
        "src_mac_ip_seen_ip_count": 1,
        "src_mac_ip_spoof_suspect": 0,

        "src_port": 12345,
        "dst_port": 80,
        "l4_checksum_valid": 1,

        "tcp_syn": 1,
        "tcp_ack": 0,
        "tcp_fin": 0,
        "tcp_rst": 0,
        "tcp_psh": 0,
        "tcp_urg": 0,
    })

    record.update(overrides)

    return record


def test_ut09_invalid_ipv4_checksum_detection():
    """
    UT09: Verify T1 detection when the packet
    feature record indicates an invalid IPv4
    header checksum.
    """

    # Arrange: an IPv4 packet with invalid checksum.
    packet_record = make_packet_record(
        ip_checksum_valid=0
    )

    packet_df = pd.DataFrame([packet_record])

    # Act: execute the actual integrity rules.
    result = apply_rules(packet_df)

    # Assert: one packet is processed.
    assert len(result) == 1

    packet = result.iloc[0]

    # Assert: T1 is triggered.
    assert packet["T1_invalid_ip_checksum"] == 1

    # Assert: no other Tampered rules are triggered.
    assert packet["T2_fragmentation_contradiction"] == 0
    assert packet["T3_invalid_ip_header_length"] == 0

    # Assert: Tampered rule count.
    assert packet["tampered_rule_count"] == 1

    # Assert: final integrity status.
    assert packet["integrity_state"] == "Tampered"

    # Assert: correct integrity reason.
    assert "Invalid IPv4 checksum" in (
        packet["integrity_reasons"]
    )

    # Assert: no additional indicator is triggered.
    assert packet["S7_invalid_l4_checksum"] == 0
    assert packet["integrity_indicators"] == "None"


def test_ut10_fragmentation_contradiction_detection():
    """
    UT10: Verify T2 detection for contradictory
    IPv4 fragmentation fields.

    Case 1: DF=1 and MF=1.
    Case 2: DF=1 and fragment_offset>0.
    """

    # Arrange: two controlled invalid packet records.
    packet_records = [
        make_packet_record(
            packet_id=1,
            ip_df=1,
            ip_mf=1,
            fragment_offset=0,
        ),
        make_packet_record(
            packet_id=2,
            ip_df=1,
            ip_mf=0,
            fragment_offset=5,
        ),
    ]

    packet_df = pd.DataFrame(packet_records)

    # Act: execute the actual Integrity Checker.
    result = apply_rules(packet_df)

    # Assert: both packet records are processed.
    assert len(result) == 2

    for _, packet in result.iterrows():

        # Assert: T2 rule must be triggered.
        assert packet["T2_fragmentation_contradiction"] == 1

        # Assert: other Tampered rules are not triggered.
        assert packet["T1_invalid_ip_checksum"] == 0
        assert packet["T3_invalid_ip_header_length"] == 0

        # Assert: exactly one Tampered rule is triggered.
        assert packet["tampered_rule_count"] == 1

        # Assert: final integrity status.
        assert packet["integrity_state"] == "Tampered"

        # Assert: reason matches the triggered rule.
        assert "Fragmentation contradiction" in (
            packet["integrity_reasons"]
        )


def test_ut11_invalid_ipv4_header_length_detection():
    """
    UT11: Verify T3 detection when the IPv4
    header length is outside the valid range
    of 20 to 60 bytes.
    """

    # Arrange: two invalid IPv4 header lengths.
    packet_records = [
        make_packet_record(
            packet_id=1,
            ip_header_length=16,
        ),
        make_packet_record(
            packet_id=2,
            ip_header_length=64,
        ),
    ]

    packet_df = pd.DataFrame(packet_records)

    # Act: execute the actual integrity rules.
    result = apply_rules(packet_df)

    # Assert: both packets are processed.
    assert len(result) == 2

    for _, packet in result.iterrows():

        # Assert: T3 is triggered.
        assert packet["T3_invalid_ip_header_length"] == 1

        # Assert: other Tampered rules are not triggered.
        assert packet["T1_invalid_ip_checksum"] == 0
        assert packet["T2_fragmentation_contradiction"] == 0

        # Assert: exactly one Tampered rule.
        assert packet["tampered_rule_count"] == 1

        # Assert: final integrity status.
        assert packet["integrity_state"] == "Tampered"

        # Assert: correct integrity reason.
        assert "Invalid IPv4 header length" in (
            packet["integrity_reasons"]
        )


def test_ut12_extremely_low_ipv4_ttl_detection():
    """
    UT12: Verify S1 detection for extremely low
    IPv4 TTL values (1-5), including boundaries
    and the multicast destination exception.
    """

    # Arrange: controlled IPv4 packet records.
    test_cases = [
        # packet_id, TTL, destination, S1, state
        (1, 1, "192.168.1.20", 1, "Suspicious"),
        (2, 5, "192.168.1.20", 1, "Suspicious"),
        (3, 6, "192.168.1.20", 0, "Intact"),
        (4, 0, "192.168.1.20", 0, "Intact"),
        (5, 3, "224.0.0.1", 0, "Intact"),
    ]

    packet_records = [
        make_packet_record(
            packet_id=packet_id,
            ttl=ttl,
            dst_ip=destination,
        )
        for packet_id, ttl, destination, _, _ in test_cases
    ]

    packet_df = pd.DataFrame(packet_records)

    # Act: execute actual Integrity Checker rules.
    result = apply_rules(packet_df)

    # Assert: all five records are processed.
    assert len(result) == 5

    for index, (
        packet_id,
        ttl,
        destination,
        expected_s1,
        expected_state,
    ) in enumerate(test_cases):

        packet = result.iloc[index]

        # Verify the original test record.
        assert packet["packet_id"] == packet_id
        assert packet["ttl"] == ttl
        assert packet["dst_ip"] == destination

        # Verify the S1 rule result.
        assert packet["S1_ttl_anomaly"] == expected_s1

        # Verify the overall integrity state.
        assert packet["integrity_state"] == expected_state

        # No Tampered rules should trigger.
        assert packet["tampered_rule_count"] == 0

        # Only S1 should trigger when suspicious.
        assert packet["suspicious_rule_count"] == expected_s1

        if expected_s1 == 1:
            assert "Extremely low IPv4 TTL" in (
                packet["integrity_reasons"]
            )
        else:
            assert packet["integrity_reasons"] == "None"


def test_ut13_mac_ip_inconsistency_detection():
    """
    UT13: Verify S2 MAC-IP inconsistency detection
    and unspecified-source exceptions.
    """

    from src.packet_parser import (
        reset_mac_ip_tracking,
        update_mac_ip_consistency,
    )

    # Arrange: start a fresh capture observation state.
    reset_mac_ip_tracking()

    # Packet 1: first MAC observed for source IP.
    first_observation = update_mac_ip_consistency(
        "aa:bb:cc:dd:ee:01",
        "192.168.1.10",
    )

    # Packet 2: same source IP, different source MAC.
    second_observation = update_mac_ip_consistency(
        "aa:bb:cc:dd:ee:99",
        "192.168.1.10",
    )

    # Verify the parser-generated MAC-IP evidence.
    assert first_observation["src_ip_mac_consistent"] == 1
    assert second_observation["src_ip_mac_consistent"] == 0
    assert second_observation["src_ip_mac_seen_mac_count"] == 2
    assert second_observation["src_mac_ip_spoof_suspect"] == 1

    # Build controlled packet records.
    packet_records = [
        make_packet_record(
            packet_id=1,
            src_mac="aa:bb:cc:dd:ee:01",
            **first_observation,
        ),
        make_packet_record(
            packet_id=2,
            src_mac="aa:bb:cc:dd:ee:99",
            **second_observation,
        ),

        # IPv4 unspecified source exception.
        make_packet_record(
            packet_id=3,
            src_ip="0.0.0.0",
            src_ip_mac_consistent=0,
            src_mac_ip_spoof_suspect=1,
        ),

        # IPv6 unspecified source exception.
        make_packet_record(
            packet_id=4,
            ip_version=6,
            ip_protocol=6,
            src_ip="::",
            dst_ip="2001:db8::20",
            ip_checksum_valid=None,
            ip_header_length=40,
            src_ip_mac_consistent=0,
            src_mac_ip_spoof_suspect=1,
        ),
    ]

    # Act: execute the real Integrity Checker.
    result = apply_rules(pd.DataFrame(packet_records))

    assert len(result) == 4

    # Packet 1: consistent MAC-IP observation.
    first = result.iloc[0]
    assert first["S2_mac_ip_inconsistency"] == 0
    assert first["integrity_state"] == "Intact"

    # Packet 2: inconsistent MAC-IP observation.
    second = result.iloc[1]
    assert second["S2_mac_ip_inconsistency"] == 1
    assert second["integrity_state"] == "Suspicious"
    assert second["suspicious_rule_count"] == 1
    assert "MAC-IP consistency violation" in (
        second["integrity_reasons"]
    )

    # Packet 3: 0.0.0.0 must be excluded.
    ipv4_unspecified = result.iloc[2]
    assert ipv4_unspecified["S2_mac_ip_inconsistency"] == 0
    assert ipv4_unspecified["integrity_state"] == "Intact"

    # Packet 4: :: must be excluded.
    ipv6_unspecified = result.iloc[3]
    assert ipv6_unspecified["S2_mac_ip_inconsistency"] == 0
    assert ipv6_unspecified["integrity_state"] == "Intact"

    # Clean up capture-local state.
    reset_mac_ip_tracking()


def test_ut14_syn_fin_detection():
    """
    UT14: Verify S3 detection when both TCP
    SYN and FIN flags are set simultaneously.
    """

    # Arrange: three controlled TCP packet records.
    packet_records = [
        # Case 1: SYN + FIN (invalid combination).
        make_packet_record(
            packet_id=1,
            tcp_syn=1,
            tcp_fin=1,
        ),

        # Case 2: SYN only (valid control).
        make_packet_record(
            packet_id=2,
            tcp_syn=1,
            tcp_fin=0,
        ),

        # Case 3: FIN + ACK (valid control).
        make_packet_record(
            packet_id=3,
            tcp_syn=0,
            tcp_fin=1,
            tcp_ack=1,
        ),
    ]

    # Act: apply the actual integrity rules.
    result = apply_rules(pd.DataFrame(packet_records))

    assert len(result) == 3

    # Case 1: SYN + FIN must trigger S3.
    syn_fin_packet = result.iloc[0]

    assert syn_fin_packet["S3_syn_fin"] == 1
    assert syn_fin_packet["integrity_state"] == "Suspicious"
    assert syn_fin_packet["suspicious_rule_count"] == 1
    assert syn_fin_packet["tampered_rule_count"] == 0

    assert "TCP SYN and FIN flags set together" in (
        syn_fin_packet["integrity_reasons"]
    )

    # Case 2: SYN only must not trigger S3.
    syn_only_packet = result.iloc[1]

    assert syn_only_packet["S3_syn_fin"] == 0
    assert syn_only_packet["integrity_state"] == "Intact"

    # Case 3: FIN + ACK must not trigger S3.
    fin_ack_packet = result.iloc[2]

    assert fin_ack_packet["S3_syn_fin"] == 0
    assert fin_ack_packet["integrity_state"] == "Intact"


def test_ut15_syn_rst_detection():
    """
    UT15: Verify S4 detection when TCP
    SYN and RST flags are set together.
    """

    # Arrange: three controlled TCP packet records.
    packet_records = [
        # Case 1: SYN + RST (suspicious).
        make_packet_record(
            packet_id=1,
            tcp_syn=1,
            tcp_rst=1,
        ),

        # Case 2: SYN only (normal control).
        make_packet_record(
            packet_id=2,
            tcp_syn=1,
            tcp_rst=0,
        ),

        # Case 3: RST + ACK (normal control).
        make_packet_record(
            packet_id=3,
            tcp_syn=0,
            tcp_rst=1,
            tcp_ack=1,
        ),
    ]

    # Act: execute the real Integrity Checker.
    result = apply_rules(pd.DataFrame(packet_records))

    # Assert: all three records are processed.
    assert len(result) == 3

    # Case 1: SYN + RST must trigger S4.
    syn_rst_packet = result.iloc[0]

    assert syn_rst_packet["S4_syn_rst"] == 1
    assert syn_rst_packet["integrity_state"] == "Suspicious"
    assert syn_rst_packet["suspicious_rule_count"] == 1
    assert syn_rst_packet["tampered_rule_count"] == 0

    assert "TCP SYN and RST flags set together" in (
        syn_rst_packet["integrity_reasons"]
    )

    # Case 2: SYN only must not trigger S4.
    syn_only_packet = result.iloc[1]

    assert syn_only_packet["S4_syn_rst"] == 0
    assert syn_only_packet["integrity_state"] == "Intact"

    # Case 3: RST + ACK must not trigger S4.
    rst_ack_packet = result.iloc[2]

    assert rst_ack_packet["S4_syn_rst"] == 0
    assert rst_ack_packet["integrity_state"] == "Intact"


def test_ut16_fin_rst_detection():
    """
    UT16: Verify S5 detection when TCP
    FIN and RST flags are set together.
    """

    # Arrange: three controlled TCP packet records.
    packet_records = [
        # Case 1: FIN + RST (suspicious).
        make_packet_record(
            packet_id=1,
            tcp_syn=0,
            tcp_ack=0,
            tcp_fin=1,
            tcp_rst=1,
        ),

        # Case 2: FIN + ACK (normal control).
        make_packet_record(
            packet_id=2,
            tcp_syn=0,
            tcp_ack=1,
            tcp_fin=1,
            tcp_rst=0,
        ),

        # Case 3: RST + ACK (normal control).
        make_packet_record(
            packet_id=3,
            tcp_syn=0,
            tcp_ack=1,
            tcp_fin=0,
            tcp_rst=1,
        ),
    ]

    # Act: execute the actual Integrity Checker.
    result = apply_rules(pd.DataFrame(packet_records))

    # Assert: three records processed.
    assert len(result) == 3

    # Case 1: FIN + RST triggers S5.
    fin_rst_packet = result.iloc[0]

    assert fin_rst_packet["S5_fin_rst"] == 1
    assert fin_rst_packet["integrity_state"] == "Suspicious"
    assert fin_rst_packet["suspicious_rule_count"] == 1
    assert fin_rst_packet["tampered_rule_count"] == 0

    assert "TCP FIN and RST flags set together" in (
        fin_rst_packet["integrity_reasons"]
    )

    # Case 2: FIN + ACK does not trigger S5.
    fin_ack_packet = result.iloc[1]

    assert fin_ack_packet["S5_fin_rst"] == 0
    assert fin_ack_packet["integrity_state"] == "Intact"

    # Case 3: RST + ACK does not trigger S5.
    rst_ack_packet = result.iloc[2]

    assert rst_ack_packet["S5_fin_rst"] == 0
    assert rst_ack_packet["integrity_state"] == "Intact"


def test_ut17_tcp_null_flag_detection():
    """
    UT17: Verify S6 detection when all six monitored
    TCP flags are zero, including negative controls.
    """

    # Arrange: four controlled packet records.
    packet_records = [
        # Case A: TCP NULL flags.
        make_packet_record(
            packet_id=1,
            tcp_syn=0,
            tcp_ack=0,
            tcp_fin=0,
            tcp_rst=0,
            tcp_psh=0,
            tcp_urg=0,
        ),

        # Case B: TCP SYN only.
        make_packet_record(
            packet_id=2,
            tcp_syn=1,
            tcp_ack=0,
            tcp_fin=0,
            tcp_rst=0,
            tcp_psh=0,
            tcp_urg=0,
        ),

        # Case C: TCP ACK only.
        make_packet_record(
            packet_id=3,
            tcp_syn=0,
            tcp_ack=1,
            tcp_fin=0,
            tcp_rst=0,
            tcp_psh=0,
            tcp_urg=0,
        ),

        # Case D: UDP, not TCP.
        make_packet_record(
            packet_id=4,
            ip_protocol=17,
            l4_protocol="UDP",
            tcp_syn=0,
            tcp_ack=0,
            tcp_fin=0,
            tcp_rst=0,
            tcp_psh=0,
            tcp_urg=0,
        ),
    ]

    # Act: execute the real integrity rules.
    result = apply_rules(pd.DataFrame(packet_records))

    assert len(result) == 4

    # Case A: TCP NULL triggers S6.
    null_packet = result.iloc[0]

    assert null_packet["S6_null_tcp"] == 1
    assert null_packet["integrity_state"] == "Suspicious"
    assert null_packet["suspicious_rule_count"] == 1
    assert null_packet["tampered_rule_count"] == 0

    assert "TCP NULL flag pattern" in (
        null_packet["integrity_reasons"]
    )

    # Case B: SYN-only must remain Intact.
    syn_packet = result.iloc[1]

    assert syn_packet["S6_null_tcp"] == 0
    assert syn_packet["integrity_state"] == "Intact"

    # Case C: ACK-only must remain Intact.
    ack_packet = result.iloc[2]

    assert ack_packet["S6_null_tcp"] == 0
    assert ack_packet["integrity_state"] == "Intact"

    # Case D: UDP must not trigger the TCP NULL rule.
    udp_packet = result.iloc[3]

    assert udp_packet["S6_null_tcp"] == 0
    assert udp_packet["integrity_state"] == "Intact"


def test_ut18_invalid_l4_checksum_indicator():
    """
    UT18: Verify that S7 records an invalid TCP/UDP
    checksum as an additional indicator only.

    S7 must not independently change integrity_state.
    """

    # Arrange: four controlled packet records.
    packet_records = [
        # Case A: TCP with invalid L4 checksum.
        make_packet_record(
            packet_id=1,
            l4_checksum_valid=0,
        ),

        # Case B: UDP with invalid L4 checksum.
        make_packet_record(
            packet_id=2,
            ip_protocol=17,
            l4_protocol="UDP",
            l4_checksum_valid=0,
            tcp_syn=None,
            tcp_ack=None,
            tcp_fin=None,
            tcp_rst=None,
            tcp_psh=None,
            tcp_urg=None,
        ),

        # Case C: TCP with valid L4 checksum.
        make_packet_record(
            packet_id=3,
            l4_checksum_valid=1,
        ),

        # Case D: ICMP (S7 must not apply).
        make_packet_record(
            packet_id=4,
            ip_protocol=1,
            l4_protocol="ICMP",
            src_port=None,
            dst_port=None,
            l4_checksum_valid=0,
            tcp_syn=None,
            tcp_ack=None,
            tcp_fin=None,
            tcp_rst=None,
            tcp_psh=None,
            tcp_urg=None,
        ),
    ]

    # Act: execute the real Integrity Checker.
    result = apply_rules(pd.DataFrame(packet_records))

    assert len(result) == 4

    expected_s7 = [1, 1, 0, 0]

    for index, expected in enumerate(expected_s7):
        packet = result.iloc[index]

        # Verify S7 detection.
        assert packet["S7_invalid_l4_checksum"] == expected

        # No Tampered/Suspicious rules should trigger.
        assert packet["tampered_rule_count"] == 0
        assert packet["suspicious_rule_count"] == 0

        # S7 alone must not change the integrity state.
        assert packet["integrity_state"] == "Intact"
        assert packet["integrity_reasons"] == "None"

        # Check the additional indicator description.
        if expected == 1:
            assert packet["integrity_indicators"] == (
                "Invalid L4 checksum"
            )
        else:
            assert packet["integrity_indicators"] == "None"


def test_ut19_integrity_status_priority():
    """
    UT19: Verify Integrity State priority.

    Priority:
        Tampered > Suspicious > Intact

    S7 remains an additional indicator only.
    """

    # Arrange: four controlled multi-rule scenarios.
    packet_records = [
        # Case A: T1 + S1.
        make_packet_record(
            packet_id=1,
            ip_checksum_valid=0,
            ttl=3,
        ),

        # Case B: T2 + S3.
        make_packet_record(
            packet_id=2,
            ip_df=1,
            ip_mf=1,
            tcp_syn=1,
            tcp_fin=1,
        ),

        # Case C: S1 + S4, no Tampered rule.
        make_packet_record(
            packet_id=3,
            ttl=2,
            tcp_syn=1,
            tcp_rst=1,
        ),

        # Case D: T3 + S7.
        make_packet_record(
            packet_id=4,
            ip_header_length=16,
            l4_checksum_valid=0,
        ),
    ]

    # Act: apply real integrity rules.
    result = apply_rules(pd.DataFrame(packet_records))

    assert len(result) == 4

    # Case A: T1 + S1 -> Tampered.
    case_a = result.iloc[0]

    assert case_a["T1_invalid_ip_checksum"] == 1
    assert case_a["S1_ttl_anomaly"] == 1
    assert case_a["tampered_rule_count"] == 1
    assert case_a["suspicious_rule_count"] == 1
    assert case_a["integrity_state"] == "Tampered"

    # Case B: T2 + S3 -> Tampered.
    case_b = result.iloc[1]

    assert case_b["T2_fragmentation_contradiction"] == 1
    assert case_b["S3_syn_fin"] == 1
    assert case_b["tampered_rule_count"] == 1
    assert case_b["suspicious_rule_count"] == 1
    assert case_b["integrity_state"] == "Tampered"

    # Case C: S1 + S4 -> Suspicious.
    case_c = result.iloc[2]

    assert case_c["S1_ttl_anomaly"] == 1
    assert case_c["S4_syn_rst"] == 1
    assert case_c["tampered_rule_count"] == 0
    assert case_c["suspicious_rule_count"] == 2
    assert case_c["integrity_state"] == "Suspicious"

    # Case D: T3 + S7 -> Tampered.
    case_d = result.iloc[3]

    assert case_d["T3_invalid_ip_header_length"] == 1
    assert case_d["S7_invalid_l4_checksum"] == 1
    assert case_d["tampered_rule_count"] == 1
    assert case_d["suspicious_rule_count"] == 0
    assert case_d["integrity_state"] == "Tampered"
    assert case_d["integrity_indicators"] == (
        "Invalid L4 checksum"
    )


def test_ut20_intact_status_verification():
    """
    UT20: Verify that valid packet feature records
    without triggered integrity rules are classified
    as Intact.
    """

    from src.integrity_checker import ALL_RULES

    # Arrange: three normal packet records.
    packet_records = [
        # Case A: Normal IPv4/TCP SYN.
        make_packet_record(
            packet_id=1,
            ip_version=4,
            ip_protocol=6,
            l4_protocol="TCP",
            ttl=64,
            tcp_syn=1,
            tcp_ack=0,
        ),

        # Case B: Normal IPv4/UDP.
        make_packet_record(
            packet_id=2,
            ip_version=4,
            ip_protocol=17,
            l4_protocol="UDP",
            ttl=128,
            tcp_syn=None,
            tcp_ack=None,
            tcp_fin=None,
            tcp_rst=None,
            tcp_psh=None,
            tcp_urg=None,
        ),

        # Case C: Normal IPv6/TCP ACK.
        make_packet_record(
            packet_id=3,
            ip_version=6,
            ip_protocol=6,
            l4_protocol="TCP",
            src_ip="2001:db8::10",
            dst_ip="2001:db8::20",
            ttl=64,
            ip_header_length=40,
            ip_checksum_valid=None,
            ip_df=None,
            ip_mf=None,
            fragment_offset=None,
            tcp_syn=0,
            tcp_ack=1,
        ),
    ]

    # Act: apply actual integrity rules.
    result = apply_rules(pd.DataFrame(packet_records))

    # Assert: all three packets processed.
    assert len(result) == 3

    for _, packet in result.iterrows():

        # Assert: Intact status.
        assert packet["integrity_state"] == "Intact"

        # Assert: no Tampered or Suspicious rules.
        assert packet["tampered_rule_count"] == 0
        assert packet["suspicious_rule_count"] == 0

        # Assert: no integrity reasons or indicators.
        assert packet["integrity_reasons"] == "None"
        assert packet["integrity_indicators"] == "None"

        # Assert: every individual rule remains inactive.
        for rule in ALL_RULES:
            assert packet[rule] == 0, (
                f"Unexpected rule triggered: {rule}"
            )


def test_ut36_packet_to_flow_integrity_aggregation(
    tmp_path,
    monkeypatch,
):
    """
    UT36: Verify that packet integrity results are
    correctly matched and aggregated into a flow.

    Checks:
    - Forward and reverse packet matching.
    - Flow integrity status priority.
    - Packet and rule counts.
    - Unrelated and out-of-window packet exclusion.
    """

    import app as networkids_app
    from src.integrity_checker import ALL_RULES

    # Arrange: one TCP flow.
    flow_df = pd.DataFrame([
        {
            "flow_id": "FLOW_000000001",
            "timestamp": 1000.0,
            "flow_duration": 0.3,
            "src_ip": "192.168.1.10",
            "dst_ip": "192.168.1.20",
            "src_port": 12345,
            "dst_port": 80,
            "ip_protocol": 6,
        }
    ])

    # Helper: construct a packet integrity record.
    def make_integrity_packet(
        timestamp,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        state,
        triggered_rules=None,
    ):
        record = {
            "timestamp": timestamp,
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": src_port,
            "dst_port": dst_port,
            "ip_protocol": 6,
            "integrity_state": state,
        }

        # Initialise every rule as inactive.
        for rule in ALL_RULES:
            record[rule] = 0

        # Activate specified rules.
        for rule in triggered_rules or []:
            record[rule] = 1

        return record

    packet_records = [
        # Packet 1: matched, Intact, S7 indicator.
        make_integrity_packet(
            1000.0,
            "192.168.1.10",
            "192.168.1.20",
            12345,
            80,
            "Intact",
            ["S7_invalid_l4_checksum"],
        ),

        # Packet 2: matched reverse packet, Suspicious.
        make_integrity_packet(
            1000.1,
            "192.168.1.20",
            "192.168.1.10",
            80,
            12345,
            "Suspicious",
            ["S1_ttl_anomaly"],
        ),

        # Packet 3: matched, Tampered.
        make_integrity_packet(
            1000.2,
            "192.168.1.10",
            "192.168.1.20",
            12345,
            80,
            "Tampered",
            ["T1_invalid_ip_checksum"],
        ),

        # Packet 4: unrelated source port.
        make_integrity_packet(
            1000.15,
            "192.168.1.10",
            "192.168.1.20",
            54321,
            80,
            "Suspicious",
            ["S4_syn_rst"],
        ),

        # Packet 5: same endpoints but outside time window.
        make_integrity_packet(
            1002.0,
            "192.168.1.10",
            "192.168.1.20",
            12345,
            80,
            "Tampered",
            ["T2_fragmentation_contradiction"],
        ),
    ]

    # Create temporary packet integrity CSV.
    packet_csv = tmp_path / "packet_integrity.csv"
    pd.DataFrame(packet_records).to_csv(
        packet_csv,
        index=False,
    )

    # Redirect the function's output to a temporary file.
    output_csv = tmp_path / "flow_integrity.csv"

    monkeypatch.setattr(
        networkids_app,
        "RUNTIME_FLOW_INTEGRITY",
        output_csv,
    )

    # Act: run the actual NetworkIDS aggregation function.
    result = networkids_app.add_flow_integrity_states(
        flow_df,
        packet_csv,
    )

    # Assert: the original flow count is preserved.
    assert len(result) == 1

    flow = result.iloc[0]

    # Assert: only three eligible packets are matched.
    assert int(flow["integrity_packet_count"]) == 3

    # Assert: Tampered has the highest priority.
    assert flow["integrity_state"] == "Tampered"

    # Assert: matched rule counts.
    assert int(
        flow["integrity_rule_count_T1_invalid_ip_checksum"]
    ) == 1

    assert int(
        flow["integrity_rule_count_S1_ttl_anomaly"]
    ) == 1

    assert int(
        flow["integrity_rule_count_S7_invalid_l4_checksum"]
    ) == 1

    # Assert: unrelated packet is not included.
    assert int(
        flow["integrity_rule_count_S4_syn_rst"]
    ) == 0

    # Assert: out-of-window packet is excluded.
    assert int(
        flow["integrity_rule_count_T2_fragmentation_contradiction"]
    ) == 0

    # Assert: output CSV was generated.
    assert output_csv.exists()

    saved = pd.read_csv(output_csv)

    assert len(saved) == 1
    assert saved.iloc[0]["flow_id"] == "FLOW_000000001"
    assert saved.iloc[0]["integrity_state"] == "Tampered"
