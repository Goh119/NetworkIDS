
from io import BytesIO

from pypdf import PdfReader

from src.report_generator import build_security_report


def test_ut28_pdf_security_report_generation():
    """
    UT28: Verify actual PDF report generation.

    Checks:
    - Valid PDF structure
    - Readable PDF pages
    - Required report sections
    - Correct summary values
    - Integrity findings
    - Selected attack flow information
    """

    # Arrange: controlled existing analysis results.
    summary = {
        "source_name": "UT28_capture.pcap",
        "total_packets": 15,
        "total_flows": 5,
        "attack_flows": 2,
        "benign_flows": 3,
        "attack_rate": 40.0,
        "intact_packets": 12,
        "suspicious_packets": 2,
        "tampered_packets": 1,
        "l4_checksum_indicators": 1,
        "integrity_rule_counts": {
            "T1_invalid_ip_checksum": 1,
            "S1_ttl_anomaly": 2,
            "S7_invalid_l4_checksum": 1,
        },
    }

    overview = {
        "capture_start": 1730000000,
        "capture_end": 1730000060,
        "protocol_distribution": [
            {"name": "TCP", "value": 3},
            {"name": "UDP", "value": 2},
        ],
        "top_attack_sources": [
            {"name": "192.0.2.1", "value": 2},
        ],
        "top_attack_destinations": [
            {"name": "198.51.100.2", "value": 2},
        ],
        "top_attack_ports": [
            {"name": "443", "value": 2},
        ],
        "shap_importance": [
            {"name": "average TTL", "value": 0.12},
        ],
    }

    top_attacks = [
        {
            "flow_id": "FLOW_UT28",
            "src_ip": "192.0.2.1",
            "dst_ip": "198.51.100.2",
            "src_port": 50000,
            "dst_port": 443,
            "ip_protocol": 6,
            "attack_probability": 0.90,
            "integrity_state": "Tampered",
        },
    ]

    # Act: generate a real PDF in memory.
    output = BytesIO()

    build_security_report(
        output,
        summary,
        overview,
        top_attacks,
    )

    pdf_bytes = output.getvalue()

    # Assert: PDF contains data.
    assert len(pdf_bytes) > 1000

    # Assert: valid PDF signature.
    assert pdf_bytes.startswith(b"%PDF-")

    # Assert: PDF can be opened and parsed.
    reader = PdfReader(BytesIO(pdf_bytes))

    assert len(reader.pages) >= 4
    assert not reader.is_encrypted

    # Extract text from all pages.
    pdf_text = "\n".join(
        page.extract_text()
        for page in reader.pages
    )

    # Assert: required sections exist.
    required_sections = [
        "Network Traffic Security Analysis Report",
        "Executive Summary",
        "Traffic Classification and Explainability",
        "Packet Header Integrity Findings",
        "Selected Flows and Report Limitations",
    ]

    for section in required_sections:
        assert section in pdf_text, (
            f"Missing PDF section: {section}"
        )

    # Assert: summary data is correctly displayed.
    assert "UT28_capture.pcap" in pdf_text
    assert "40.00%" in pdf_text
    assert "Predicted Attack Flows" in pdf_text
    assert "Suspicious Packets" in pdf_text
    assert "Tampered Packets" in pdf_text

    # Assert: integrity rule findings are included.
    assert "T1" in pdf_text
    assert "Invalid IPv4 header checksum" in pdf_text

    assert "S1" in pdf_text
    assert "Unusually low TTL" in pdf_text

    assert "S7" in pdf_text
    assert "Invalid Layer 4 checksum" in pdf_text

    # Assert: selected flow information is included.
    assert "FLOW_UT28" in pdf_text
    assert "192.0.2.1" in pdf_text
    assert "198.51.100.2" in pdf_text
    assert "90.00%" in pdf_text

    # Assert: report limitations are included.
    assert "Scope and Limitations" in pdf_text
    assert "Methodology" in pdf_text
