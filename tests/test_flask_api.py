
from io import BytesIO

import app as networkids_app


def test_ut29_pcap_upload_input_validation(monkeypatch):
    """
    UT29: Verify Flask PCAP upload validation.

    Checks:
    - Missing file
    - Empty filename
    - Unsupported file extensions
    - No analysis started for invalid requests
    """

    # Arrange: isolate application status.
    test_status = dict(networkids_app.ANALYSIS_STATUS)
    test_status["analyzing"] = False
    test_status["ready"] = False
    test_status["error"] = None

    monkeypatch.setattr(
        networkids_app,
        "ANALYSIS_STATUS",
        test_status,
    )

    # Use Flask's built-in test client.
    networkids_app.app.config["TESTING"] = True

    client = networkids_app.app.test_client()

    # Case A: No file field.
    response = client.post(
        "/api/analyze/upload",
        data={},
    )

    assert response.status_code == 400

    result = response.get_json()

    assert result["success"] is False
    assert "No PCAP file was provided" in result["error"]

    # Case B: Empty filename.
    response = client.post(
        "/api/analyze/upload",
        data={
            "file": (BytesIO(b"test"), ""),
        },
    )

    assert response.status_code == 400

    result = response.get_json()

    assert result["success"] is False
    assert "No file was selected" in result["error"]

    # Case C: Unsupported TXT file.
    response = client.post(
        "/api/analyze/upload",
        data={
            "file": (BytesIO(b"test"), "capture.txt"),
        },
    )

    assert response.status_code == 400

    result = response.get_json()

    assert result["success"] is False
    assert "Unsupported file type" in result["error"]

    # Case D: Unsupported CSV file.
    response = client.post(
        "/api/analyze/upload",
        data={
            "file": (BytesIO(b"test"), "capture.csv"),
        },
    )

    assert response.status_code == 400

    result = response.get_json()

    assert result["success"] is False
    assert "Unsupported file type" in result["error"]

    # Assert: invalid requests never start analysis.
    assert test_status["analyzing"] is False
    assert test_status["ready"] is False


def test_ut30_analysis_status_api_validation(monkeypatch):
    """
    UT30: Verify GET /api/status.

    Checks:
    - Idle status
    - Active capture progress
    - Completed analysis status
    - Elapsed and remaining time calculations
    """

    # Arrange: isolate Flask application state.
    test_app_state = dict(networkids_app.APP_STATE)
    test_app_state["ready"] = False

    test_status = dict(networkids_app.ANALYSIS_STATUS)

    monkeypatch.setattr(
        networkids_app,
        "APP_STATE",
        test_app_state,
    )

    monkeypatch.setattr(
        networkids_app,
        "ANALYSIS_STATUS",
        test_status,
    )

    # Use a fixed clock for reproducible results.
    monkeypatch.setattr(
        networkids_app.time,
        "monotonic",
        lambda: 150.0,
    )

    monkeypatch.setitem(
        networkids_app.app.config,
        "TESTING",
        True,
    )

    client = networkids_app.app.test_client()

    # Case A: No analysis has started.
    test_status.update({
        "analyzing": False,
        "ready": False,
        "error": None,
        "stage": None,
        "stage_message": "No analysis in progress.",
        "started_at": None,
        "elapsed_final": 0.0,
        "capture_duration": None,
        "capture_started_at": None,
    })

    response = client.get("/api/status")

    assert response.status_code == 200

    result = response.get_json()

    assert result["success"] is True
    assert result["analyzing"] is False
    assert result["ready"] is False
    assert result["elapsed_seconds"] == 0.0
    assert result["capture_remaining_seconds"] is None

    # Case B: Live capture is running.
    # Started at 100 seconds; current clock = 150.
    # Capture started at 140, duration = 60.
    test_status.update({
        "analyzing": True,
        "ready": False,
        "error": None,
        "stage": "capture",
        "stage_message": "Capturing traffic...",
        "started_at": 100.0,
        "elapsed_final": 0.0,
        "capture_duration": 60,
        "capture_started_at": 140.0,
    })

    response = client.get("/api/status")

    assert response.status_code == 200

    result = response.get_json()

    assert result["success"] is True
    assert result["analyzing"] is True
    assert result["ready"] is False
    assert result["stage"] == "capture"

    # 150 - 100 = 50 seconds elapsed.
    assert result["elapsed_seconds"] == 50.0

    # 60 - (150 - 140) = 50 seconds remaining.
    assert result["capture_remaining_seconds"] == 50

    # Case C: Analysis has completed.
    test_app_state["ready"] = True

    test_status.update({
        "analyzing": False,
        "ready": True,
        "error": None,
        "stage": "prepare",
        "stage_message": "Analysis completed.",
        "started_at": 100.0,
        "elapsed_final": 45.5,
        "capture_duration": 60,
        "capture_started_at": 140.0,
    })

    response = client.get("/api/status")

    assert response.status_code == 200

    result = response.get_json()

    assert result["success"] is True
    assert result["analyzing"] is False
    assert result["ready"] is True
    assert result["elapsed_seconds"] == 45.5
    assert result["capture_remaining_seconds"] is None
    assert result["error"] is None

    # Sensitive internal timing fields should
    # not be included in the API response.
    assert "started_at" not in result
    assert "capture_started_at" not in result


def test_ut31_summary_api_validation(monkeypatch):
    """
    UT31: Verify GET /api/summary.

    Checks:
    - Returns 404 when no analysis is available.
    - Returns 200 after completed analysis.
    - Preserves the prepared summary data.
    """

    # Arrange: isolate application state.
    test_app_state = dict(networkids_app.APP_STATE)

    test_app_state["ready"] = False
    test_app_state["summary"] = None

    monkeypatch.setattr(
        networkids_app,
        "APP_STATE",
        test_app_state,
    )

    monkeypatch.setitem(
        networkids_app.app.config,
        "TESTING",
        True,
    )

    client = networkids_app.app.test_client()

    # Case A: No completed analysis.
    response = client.get("/api/summary")

    assert response.status_code == 404

    result = response.get_json()

    assert result["success"] is False
    assert result["error"] == (
        "No analysis is currently available."
    )

    # Case B: Completed analysis with prepared summary.
    expected_summary = {
        "source_name": "UT31_capture.pcap",
        "total_packets": 100,
        "total_flows": 10,
        "attack_flows": 3,
        "benign_flows": 7,
        "attack_rate": 30.0,
        "intact_packets": 90,
        "suspicious_packets": 8,
        "tampered_packets": 2,
        "l4_checksum_indicators": 1,
    }

    test_app_state["ready"] = True
    test_app_state["summary"] = expected_summary

    response = client.get("/api/summary")

    assert response.status_code == 200

    result = response.get_json()

    assert result["success"] is True

    # Assert: all summary fields are preserved.
    assert result["summary"] == expected_summary

    # Verify important dashboard KPI values.
    assert result["summary"]["total_packets"] == 100
    assert result["summary"]["total_flows"] == 10
    assert result["summary"]["attack_flows"] == 3
    assert result["summary"]["attack_rate"] == 30.0
    assert result["summary"]["tampered_packets"] == 2

    # Verify no unexpected extra top-level keys.
    assert set(result.keys()) == {
        "success",
        "summary",
    }


def test_ut32_flow_listing_filtering_pagination(monkeypatch):
    """
    UT32: Verify GET /api/flows.

    Checks:
    - No-analysis response
    - Timestamp ordering
    - Pagination
    - Prediction filtering
    - Protocol filtering
    - IP search
    """

    import pandas as pd

    # Arrange: three controlled flow records.
    flow_df = pd.DataFrame([
        {
            "flow_id": "FLOW_1",
            "timestamp": 1000.0,
            "src_ip": "10.0.0.1",
            "dst_ip": "10.0.0.2",
            "src_port": 11111,
            "dst_port": 80,
            "ip_protocol": 6,
            "prediction": "Benign",
            "attack_probability": 0.10,
            "integrity_state": "Intact",
        },
        {
            "flow_id": "FLOW_2",
            "timestamp": 1002.0,
            "src_ip": "10.0.0.3",
            "dst_ip": "10.0.0.4",
            "src_port": 22222,
            "dst_port": 443,
            "ip_protocol": 6,
            "prediction": "Attack",
            "attack_probability": 0.95,
            "integrity_state": "Suspicious",
        },
        {
            "flow_id": "FLOW_3",
            "timestamp": 1001.0,
            "src_ip": "10.0.0.5",
            "dst_ip": "10.0.0.6",
            "src_port": 33333,
            "dst_port": 53,
            "ip_protocol": 17,
            "prediction": "Attack",
            "attack_probability": 0.85,
            "integrity_state": "Intact",
        },
    ])

    # Isolate application state.
    test_state = dict(networkids_app.APP_STATE)
    test_state["ready"] = False
    test_state["flow_df"] = flow_df

    monkeypatch.setattr(
        networkids_app,
        "APP_STATE",
        test_state,
    )

    monkeypatch.setitem(
        networkids_app.app.config,
        "TESTING",
        True,
    )

    client = networkids_app.app.test_client()

    # Case A: No completed analysis.
    response = client.get("/api/flows")

    assert response.status_code == 404

    result = response.get_json()

    assert result["success"] is False
    assert result["error"] == (
        "No analysis is currently available."
    )

    # Enable completed analysis.
    test_state["ready"] = True

    # Case B: Pagination and timestamp ordering.
    response = client.get(
        "/api/flows?page=1&page_size=2"
    )

    assert response.status_code == 200

    result = response.get_json()

    assert result["success"] is True
    assert len(result["rows"]) == 2

    # Newest timestamp first.
    assert [
        row["flow_id"]
        for row in result["rows"]
    ] == ["FLOW_2", "FLOW_3"]

    pagination = result["pagination"]

    assert pagination["page"] == 1
    assert pagination["page_size"] == 2
    assert pagination["total_rows"] == 3
    assert pagination["total_pages"] == 2

    # Verify second page.
    response = client.get(
        "/api/flows?page=2&page_size=2"
    )

    result = response.get_json()

    assert response.status_code == 200
    assert len(result["rows"]) == 1
    assert result["rows"][0]["flow_id"] == "FLOW_1"

    # Case C: Filter Attack predictions.
    response = client.get(
        "/api/flows?prediction=Attack"
    )

    result = response.get_json()

    assert response.status_code == 200
    assert result["pagination"]["total_rows"] == 2

    assert {
        row["flow_id"]
        for row in result["rows"]
    } == {"FLOW_2", "FLOW_3"}

    assert all(
        row["prediction"] == "Attack"
        for row in result["rows"]
    )

    # Case D: Filter TCP flows.
    response = client.get(
        "/api/flows?protocol=TCP"
    )

    result = response.get_json()

    assert response.status_code == 200
    assert result["pagination"]["total_rows"] == 2

    assert {
        row["flow_id"]
        for row in result["rows"]
    } == {"FLOW_1", "FLOW_2"}

    assert all(
        row["protocol"] == "TCP"
        for row in result["rows"]
    )

    # Case E: Search by source IP address.
    response = client.get(
        "/api/flows?q=10.0.0.3"
    )

    result = response.get_json()

    assert response.status_code == 200
    assert result["pagination"]["total_rows"] == 1
    assert len(result["rows"]) == 1
    assert result["rows"][0]["flow_id"] == "FLOW_2"


def test_ut33_flow_details_api_validation(monkeypatch):
    """
    UT33: Verify GET /api/flow/<flow_id>.

    Checks:
    - No analysis available
    - Unknown flow ID
    - Valid flow details
    - Precomputed integrity explanation
    - S7 remains an additional indicator
    """

    import pandas as pd
    from src.integrity_checker import ALL_RULES

    # Arrange: one controlled flow record.
    flow_record = {
        "flow_id": "FLOW_UT33",
        "timestamp": 1000.0,
        "src_ip": "192.168.1.10",
        "dst_ip": "192.168.1.20",
        "src_port": 12345,
        "dst_port": 443,
        "ip_protocol": 6,
        "ip_version": 4,
        "prediction": "Attack",
        "attack_probability": 0.90,
        "integrity_state": "Tampered",
        "flow_packet_count": 3,
        "flow_byte_count": 450,
        "flow_duration": 0.3,
        "ttl_mean": 64.0,
        "integrity_packet_count": 3,
    }

    # Initialise all precomputed integrity rule counts.
    for rule in ALL_RULES:
        flow_record[f"integrity_rule_count_{rule}"] = 0

    # Add actual rule findings.
    flow_record[
        "integrity_rule_count_T1_invalid_ip_checksum"
    ] = 1

    flow_record[
        "integrity_rule_count_S1_ttl_anomaly"
    ] = 1

    flow_record[
        "integrity_rule_count_S7_invalid_l4_checksum"
    ] = 1

    flow_df = pd.DataFrame([flow_record])

    # Isolate application state.
    test_state = dict(networkids_app.APP_STATE)
    test_state["ready"] = False
    test_state["flow_df"] = flow_df

    monkeypatch.setattr(
        networkids_app,
        "APP_STATE",
        test_state,
    )

    monkeypatch.setitem(
        networkids_app.app.config,
        "TESTING",
        True,
    )

    client = networkids_app.app.test_client()

    # Case A: No completed analysis.
    response = client.get("/api/flow/FLOW_UT33")

    assert response.status_code == 404

    result = response.get_json()

    assert result["success"] is False
    assert result["error"] == (
        "No analysis is currently available."
    )

    # Enable completed analysis.
    test_state["ready"] = True

    # Case B: Flow ID does not exist.
    response = client.get("/api/flow/UNKNOWN_FLOW")

    assert response.status_code == 404

    result = response.get_json()

    assert result["success"] is False
    assert result["error"] == "Flow not found."

    # Case C: Valid flow ID.
    response = client.get("/api/flow/FLOW_UT33")

    assert response.status_code == 200

    result = response.get_json()

    assert result["success"] is True

    flow = result["flow"]

    # Verify flow identification and network details.
    assert flow["flow_id"] == "FLOW_UT33"
    assert flow["src_ip"] == "192.168.1.10"
    assert flow["dst_ip"] == "192.168.1.20"
    assert flow["src_port"] == 12345
    assert flow["dst_port"] == 443
    assert flow["protocol"] == "TCP"

    # Verify model prediction and statistics.
    assert flow["prediction"] == "Attack"
    assert flow["attack_probability"] == 0.90
    assert flow["packets"] == 3
    assert flow["bytes"] == 450

    # Case D: Precomputed integrity details.
    assert flow["integrity_state"] == "Tampered"

    explanation = flow["integrity_explanation"]

    assert explanation["integrity_state"] == "Tampered"
    assert explanation["total_packets"] == 3

    triggered_rules = explanation["triggered_rules"]
    additional_indicators = explanation[
        "additional_indicators"
    ]

    # T1 and S1 are actual integrity rules.
    triggered_by_id = {
        rule["rule_id"]: rule
        for rule in triggered_rules
    }

    assert set(triggered_by_id) == {"T1", "S1"}

    assert triggered_by_id["T1"]["category"] == "Tampered"
    assert triggered_by_id["T1"]["packet_count"] == 1

    assert triggered_by_id["S1"]["category"] == "Suspicious"
    assert triggered_by_id["S1"]["packet_count"] == 1

    # S7 is an indicator, not an integrity rule.
    assert len(additional_indicators) == 1

    indicator = additional_indicators[0]

    assert indicator["rule_id"] == "S7"
    assert indicator["category"] == "Indicator"
    assert indicator["packet_count"] == 1

    # S7 must not appear among triggered rules.
    assert "S7" not in triggered_by_id


def test_ut34_pdf_export_api_validation(monkeypatch):
    """
    UT34: Verify GET /api/report/pdf.

    Checks:
    - Reject export before analysis completion
    - Reject export during analysis
    - Reject incomplete report data
    - Return a real, readable PDF
    - Include prepared analysis results
    - Use the correct download filename
    """

    from io import BytesIO
    import pandas as pd
    from pypdf import PdfReader
    from src import config

    # Arrange: isolate application state.
    test_state = dict(networkids_app.APP_STATE)
    test_status = dict(networkids_app.ANALYSIS_STATUS)

    monkeypatch.setattr(
        networkids_app, "APP_STATE", test_state
    )
    monkeypatch.setattr(
        networkids_app, "ANALYSIS_STATUS", test_status
    )
    monkeypatch.setattr(
        networkids_app, "OVERVIEW_CACHE", None
    )
    monkeypatch.setitem(
        networkids_app.app.config, "TESTING", True
    )

    client = networkids_app.app.test_client()

    # Case A: Analysis is not ready.
    test_state["ready"] = False
    test_status["analyzing"] = False

    response = client.get("/api/report/pdf")

    assert response.status_code == 409
    assert response.get_json()["success"] is False

    # Case B: Analysis is still running.
    test_state["ready"] = True
    test_status["analyzing"] = True

    response = client.get("/api/report/pdf")

    assert response.status_code == 409
    assert response.get_json()["success"] is False

    # Case C: Report data is incomplete.
    test_status["analyzing"] = False
    test_state["summary"] = None
    test_state["flow_df"] = None

    response = client.get("/api/report/pdf")

    assert response.status_code == 503
    assert response.get_json()["success"] is False

    # Case D: Complete analysis data.
    test_state["summary"] = {
        "source_name": "UT34_capture.pcap",
        "total_flows": 3,
        "attack_flows": 2,
        "benign_flows": 1,
        "attack_rate": 66.67,
        "intact_packets": 8,
        "suspicious_packets": 1,
        "tampered_packets": 1,
        "l4_checksum_indicators": 0,
        "integrity_rule_counts": {
            "T1_invalid_ip_checksum": 1,
        },
    }

    overview = {
        "capture_start": 1730000000,
        "capture_end": 1730000060,
        "protocol_distribution": [
            {"name": "TCP", "value": 3},
        ],
        "top_attack_sources": [],
        "top_attack_destinations": [],
        "top_attack_ports": [],
        "shap_importance": [],
    }

    monkeypatch.setattr(
        networkids_app, "OVERVIEW_CACHE", overview
    )

    # Two Attack flows and one Benign flow.
    test_state["flow_df"] = pd.DataFrame([
        {
            "flow_id": "UT34_ATTACK_HIGH",
            "src_ip": "192.0.2.10",
            "dst_ip": "198.51.100.10",
            "src_port": 50001,
            "dst_port": 443,
            "ip_protocol": 6,
            "prediction_label": config.LABEL_ATTACK,
            "attack_probability": 0.95,
            "integrity_state": "Tampered",
        },
        {
            "flow_id": "UT34_ATTACK_LOW",
            "src_ip": "192.0.2.20",
            "dst_ip": "198.51.100.20",
            "src_port": 50002,
            "dst_port": 80,
            "ip_protocol": 6,
            "prediction_label": config.LABEL_ATTACK,
            "attack_probability": 0.75,
            "integrity_state": "Suspicious",
        },
        {
            "flow_id": "UT34_BENIGN",
            "src_ip": "192.0.2.30",
            "dst_ip": "198.51.100.30",
            "src_port": 50003,
            "dst_port": 53,
            "ip_protocol": 17,
            "prediction_label": config.LABEL_BENIGN,
            "attack_probability": 0.05,
            "integrity_state": "Intact",
        },
    ])

    # Act: call the actual Flask PDF export route.
    response = client.get("/api/report/pdf")

    # Assert: successful PDF download.
    assert response.status_code == 200

    assert response.mimetype == "application/pdf"

    content_disposition = response.headers.get(
        "Content-Disposition", ""
    )

    assert "attachment" in content_disposition

    assert (
        "NetworkIDS_UT34_capture_Security_Report.pdf"
        in content_disposition
    )

    # Assert: the response is a real PDF.
    pdf_bytes = response.data

    assert len(pdf_bytes) > 1000
    assert pdf_bytes.startswith(b"%PDF-")

    reader = PdfReader(BytesIO(pdf_bytes))

    assert not reader.is_encrypted
    assert len(reader.pages) >= 4

    pdf_text = "\n".join(
        page.extract_text()
        for page in reader.pages
    )

    # Verify source and summary.
    assert "UT34_capture.pcap" in pdf_text
    assert "66.67%" in pdf_text

    # Normalize line wrapping introduced by PDF layout.
    # Long Flow IDs may span multiple extracted text lines.
    normalized_pdf_text = "".join(pdf_text.split())

    # Verify only predicted Attack flows are listed.
    assert "UT34_ATTACK_HIGH" in normalized_pdf_text
    assert "UT34_ATTACK_LOW" in normalized_pdf_text
    assert "UT34_BENIGN" not in normalized_pdf_text

    # Verify descending Attack probability.
    assert (
        normalized_pdf_text.index("UT34_ATTACK_HIGH")
        < normalized_pdf_text.index("UT34_ATTACK_LOW")
    )

    assert "95.00%" in pdf_text
    assert "75.00%" in pdf_text

    # Verify report sections.
    assert "Executive Summary" in pdf_text
    assert "Packet Header Integrity Findings" in pdf_text
    assert "Selected Flows and Report Limitations" in pdf_text
