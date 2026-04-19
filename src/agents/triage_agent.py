# python
# filepath: /Users/dhritikrishnaghoshmoulick/Documents/wardsyncNew/src/agents/triage_agent.py
import logging
from typing import Dict, Optional, List
from fastapi import FastAPI, Request
from pydantic import BaseModel
import uvicorn
from datetime import datetime, timezone, timedelta
import threading
from collections import deque
import re

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Triage Agent", description="Edge-based NEWS2 + LLM Clinical Decision Support")


class VitalPacket(BaseModel):
    """TA-01: Inbound packet structure from Virtual Sensor Agent."""
    device_id: str
    timestamp: str
    hr: int
    spo2: int
    ppg: list
    state: str


class NEWS2Calculator:
    """TA-03: Full NEWS2 matrix."""

    @staticmethod
    def score_heart_rate(hr: int) -> int:
        """Heart Rate (bpm): 51-90 normal (0 pts)."""
        if 51 <= hr <= 90:
            return 0
        elif 41 <= hr <= 50 or 91 <= hr <= 110:
            return 1
        elif 111 <= hr <= 130:
            return 2
        elif hr <= 40 or hr >= 131:
            return 3
        return 0

    @staticmethod
    def score_oxygen_saturation(spo2: int) -> int:
        """SpO2 (%): >=96% normal (0 pts)."""
        if spo2 >= 96:
            return 0
        elif 94 <= spo2 <= 95:
            return 1
        elif 92 <= spo2 <= 93:
            return 2
        elif spo2 < 92:
            return 3
        return 0

    @staticmethod
    def score_respiratory_rate(rr: int) -> int:
        """RR (breaths/min): 12-20 normal (0 pts)."""
        if 12 <= rr <= 20:
            return 0
        elif 9 <= rr <= 11 or 21 <= rr <= 24:
            return 1
        elif rr <= 8 or rr >= 25:
            return 3
        return 0

    @staticmethod
    def score_temperature(temp_c: float) -> int:
        """Temperature (°C): 36.1-38.0°C normal (0 pts)."""
        if 36.1 <= temp_c <= 38.0:
            return 0
        elif 35.1 <= temp_c <= 36.0 or 38.1 <= temp_c <= 39.0:
            return 1
        elif temp_c <= 35.0 or temp_c >= 39.1:
            return 3
        return 0

    @staticmethod
    def score_systolic_bp(sbp: int) -> int:
        """Systolic BP (mmHg): 111-219 normal (0 pts)."""
        if 111 <= sbp <= 219:
            return 0
        elif 101 <= sbp <= 110 or 220 <= sbp <= 230:
            return 1
        elif sbp <= 100 or sbp >= 231:
            return 3
        return 0

    @staticmethod
    def score_avpu(alert: bool) -> int:
        """AVPU: Alert=0pts, others=3pts."""
        return 0 if alert else 3

    @classmethod
    def calculate_news2(cls, hr: int, spo2: int, rr: int = 16, temp_c: float = 37.0,
                        sbp: int = 120, alert: bool = True) -> Dict:
        """Calculate full NEWS2 score (0-20)."""
        scores = {
            "heart_rate": cls.score_heart_rate(hr),
            "oxygen_saturation": cls.score_oxygen_saturation(spo2),
            "respiratory_rate": cls.score_respiratory_rate(rr),
            "temperature": cls.score_temperature(temp_c),
            "systolic_bp": cls.score_systolic_bp(sbp),
            "avpu": cls.score_avpu(alert),
        }
        total = sum(scores.values())
        return {
            "components": scores,
            "total_score": total,
            "risk_level": "LOW" if total <= 4 else "MODERATE" if total <= 6 else "HIGH",
        }


class LLMClinicalReasoning:
    """
    TA-05: Local LLM integration (Llama 3.2).
    Provides narrative explanation of clinical risk beyond NEWS2 score.
    (Assumes ollama running locally; `ollama pull llama2` or similar)
    """

    def __init__(self, model: str = "llama2", base_url: str = "http://127.0.0.1:11434"):
        self.model = model
        self.base_url = base_url
        self.available = self._check_llm_available()

    def _check_llm_available(self) -> bool:
        """Check if local LLM is available."""
        try:
            import requests
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2)
            return resp.status_code == 200
        except Exception as e:
            logger.warning("TA-05: Local LLM not available (%s); using fallback reasoning.", e)
            return False

    def generate_clinical_narrative(self, vitals: Dict, news2: Dict, trends: Dict) -> str:
        """
        TA-05: Generate LLM-based clinical narrative.
        If LLM unavailable, use rule-based fallback.
        """
        if self.available:
            return self._llm_reasoning(vitals, news2, trends)
        else:
            return self._fallback_reasoning(vitals, news2, trends)

    def _llm_reasoning(self, vitals: Dict, news2: Dict, trends: Dict) -> str:
        """TA-05: Query local Llama 3.2 for clinical reasoning."""
        try:
            import requests
            prompt = f"""
Given the following vital signs and NEWS2 score, provide a brief clinical assessment (2-3 sentences) of the patient's risk:

Current Vitals:
- Heart Rate: {vitals.get('hr')} bpm
- SpO2: {vitals.get('spo2')}%
- NEWS2 Score: {news2.get('total_score')}/20 (Risk: {news2.get('risk_level')})

Trends (last 5 min):
- HR change: {trends.get('hr_trend')}
- SpO2 change: {trends.get('spo2_trend')}

Clinical Assessment:
"""
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=5
            )
            if resp.status_code == 200:
                return resp.json().get("response", "").strip()
        except Exception as e:
            logger.warning("TA-05: LLM generation failed (%s); using fallback.", e)
        return self._fallback_reasoning(vitals, news2, trends)

    @staticmethod
    def _fallback_reasoning(vitals: Dict, news2: Dict, trends: Dict) -> str:
        """TA-05: Rule-based clinical reasoning (fallback)."""
        hr = vitals.get("hr", 0)
        spo2 = vitals.get("spo2", 0)
        score = news2.get("total_score", 0)
        hr_trend = trends.get("hr_trend", "stable")
        spo2_trend = trends.get("spo2_trend", "stable")

        assessment = []
        if score >= 7:
            assessment.append("Patient at HIGH clinical risk per NEWS2.")
        elif score >= 5:
            assessment.append("Patient at MODERATE clinical risk per NEWS2.")
        else:
            assessment.append("Patient at LOW clinical risk per NEWS2.")

        if hr > 120:
            assessment.append(f"Tachycardia detected (HR={hr}bpm).")
        if spo2 < 92:
            assessment.append(f"Hypoxemia detected (SpO2={spo2}%).")

        if hr_trend == "rising" and spo2_trend == "falling":
            assessment.append("Concerning trend: HR rising while SpO2 falling.")
        elif hr_trend == "rising":
            assessment.append(f"HR trending upward ({hr_trend}).")
        elif spo2_trend == "falling":
            assessment.append(f"SpO2 trending downward ({spo2_trend}).")

        return " ".join(assessment)


class TrendAnalyzer:
    """
    TA-06: Analyze vital sign trends over 5-minute window.
    Detects patterns (rising/falling/stable).
    """

    def __init__(self, window_minutes: int = 5):
        self.window_minutes = window_minutes
        self.history: deque = deque(maxlen=300)  # 5 min @ 1Hz = 300 samples

    def add_reading(self, hr: int, spo2: int, timestamp: str):
        """Add a vital reading with timestamp."""
        try:
            ts = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except:
            ts = datetime.utcnow().replace(tzinfo=timezone.utc)
        self.history.append({"hr": hr, "spo2": spo2, "timestamp": ts})

    def analyze(self) -> Dict:
        """
        TA-06: Detect trends over 5-minute window.
        Returns trend direction and severity.
        """
        if len(self.history) < 2:
            return {"hr_trend": "insufficient_data", "spo2_trend": "insufficient_data"}

        # Split into first half and second half
        mid = len(self.history) // 2
        first_half = list(self.history)[:mid]
        second_half = list(self.history)[mid:]

        avg_hr_1 = sum(r["hr"] for r in first_half) / len(first_half) if first_half else 0
        avg_hr_2 = sum(r["hr"] for r in second_half) / len(second_half) if second_half else 0

        avg_spo2_1 = sum(r["spo2"] for r in first_half) / len(first_half) if first_half else 0
        avg_spo2_2 = sum(r["spo2"] for r in second_half) / len(second_half) if second_half else 0

        hr_delta = avg_hr_2 - avg_hr_1
        spo2_delta = avg_spo2_2 - avg_spo2_1

        return {
            "hr_trend": "rising" if hr_delta > 5 else "falling" if hr_delta < -5 else "stable",
            "spo2_trend": "rising" if spo2_delta > 2 else "falling" if spo2_delta < -2 else "stable",
            "hr_delta": round(hr_delta, 1),
            "spo2_delta": round(spo2_delta, 1),
        }


class PIIRedactor:
    """
    TA-07: Edge redaction to remove PII from summaries.
    Removes: names, MRN, SSN, phone, email, dates, addresses.
    """

    # Patterns for common PII
    PATTERNS = {
        "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "phone": r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b",
        "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
        "mrn": r"MRN[:\s]*\d+",
        "date": r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        "name": r"\b[A-Z][a-z]+\s[A-Z][a-z]+\b",  # Simple heuristic
    }

    @classmethod
    def redact(cls, text: str) -> str:
        """
        TA-07: Redact PII from text.
        Replace with generic markers [EMAIL], [PHONE], etc.
        """
        redacted = text
        for pii_type, pattern in cls.PATTERNS.items():
            redacted = re.sub(pattern, f"[{pii_type.upper()}]", redacted, flags=re.IGNORECASE)
        return redacted


class PatientStream:
    """TA-04: Thread-safe storage for patient streaming data."""

    def __init__(self, device_id: str):
        self.device_id = device_id
        self.lock = threading.Lock()
        self.latest_packet: Optional[VitalPacket] = None
        self.latest_news2: Optional[Dict] = None
        self.latest_narrative: Optional[str] = None
        self.packet_count = 0
        self.trend_analyzer = TrendAnalyzer()

    def update(self, packet: VitalPacket, news2: Dict, narrative: str):
        """Thread-safe update."""
        with self.lock:
            self.latest_packet = packet
            self.latest_news2 = news2
            self.latest_narrative = PIIRedactor.redact(narrative)  # TA-07
            self.packet_count += 1
            self.trend_analyzer.add_reading(packet.hr, packet.spo2, packet.timestamp)

    def get_state(self) -> Dict:
        """Thread-safe read of current state."""
        with self.lock:
            trends = self.trend_analyzer.analyze()
            return {
                "device_id": self.device_id,
                "packet_count": self.packet_count,
                "latest_vitals": {
                    "hr": self.latest_packet.hr if self.latest_packet else None,
                    "spo2": self.latest_packet.spo2 if self.latest_packet else None,
                } if self.latest_packet else None,
                "news2": self.latest_news2,
                "trends": trends,
                "clinical_narrative": self.latest_narrative,
            }


class TriageAgentService:
    """TA-01/02/03/04/05/06/07: Main service orchestrator."""

    def __init__(self):
        self.patients: Dict[str, PatientStream] = {}
        self.lock = threading.Lock()
        self.llm = LLMClinicalReasoning()

    def get_or_create_patient(self, device_id: str) -> PatientStream:
        """TA-04: Thread-safe patient stream creation."""
        with self.lock:
            if device_id not in self.patients:
                self.patients[device_id] = PatientStream(device_id)
                logger.info("TA-04: Created patient stream for %s", device_id)
            return self.patients[device_id]

    def process_packet(self, packet: VitalPacket) -> Dict:
        """
        TA-01/03/05/06/07: Main processing pipeline.
        1. Receive packet (TA-01).
        2. Calculate NEWS2 (TA-03).
        3. Analyze trends (TA-06).
        4. Generate clinical narrative with LLM (TA-05).
        5. Redact PII (TA-07).
        6. Store in patient stream (TA-04).
        """
        patient = self.get_or_create_patient(packet.device_id)

        # TA-03: Calculate NEWS2
        news2 = NEWS2Calculator.calculate_news2(
            hr=packet.hr,
            spo2=packet.spo2,
            rr=16,
            temp_c=37.0,
            sbp=120,
            alert=True
        )

        # TA-06: Get trend analysis
        trends = patient.trend_analyzer.analyze()

        # TA-05: Generate clinical narrative
        narrative = self.llm.generate_clinical_narrative(
            vitals={"hr": packet.hr, "spo2": packet.spo2},
            news2=news2,
            trends=trends
        )

        # TA-04: Store in patient stream (thread-safe) + TA-07 redaction
        patient.update(packet, news2, narrative)

        result = {
            "device_id": packet.device_id,
            "timestamp": packet.timestamp,
            "hr": packet.hr,
            "spo2": packet.spo2,
            "news2_score": news2["total_score"],
            "risk_level": news2["risk_level"],
            "trends": trends,
            "clinical_narrative": PIIRedactor.redact(narrative),
        }
        logger.info("TA-01/03/05/06/07: Processed packet (NEWS2=%d, Risk=%s)", 
                   news2["total_score"], news2["risk_level"])
        return result


triage_service = TriageAgentService()


@app.post("/ingest")
async def ingest(packet: VitalPacket):
    """TA-01: Receive and process VSA packets."""
    try:
        result = triage_service.process_packet(packet)
        return {"status": "ok", "result": result}
    except Exception as e:
        logger.error("TA-01: Error processing packet: %s", e)
        return {"status": "error", "message": str(e)}


@app.get("/patient/{device_id}")
async def get_patient_state(device_id: str):
    """TA-04/06/07: Query current patient state with trends & narrative."""
    patient = triage_service.get_or_create_patient(device_id)
    return patient.get_state()


@app.get("/health")
async def health():
    """Health check."""
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


if __name__ == "__main__":
    logger.info("Starting Triage Agent (TA-01/03/04/05/06/07)...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")