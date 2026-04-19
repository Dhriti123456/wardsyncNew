# python
# filepath: /Users/dhritikrishnaghoshmoulick/Documents/wardsyncNew/src/agents/sensor_agent.py
import argparse
import json
import logging
import math
import random
import threading
import time
from datetime import datetime, timezone

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class VirtualSensorAgent:
    """
    Virtual Sensor Agent (VSA) - simulates a MAX30102 pulse oximeter.
    Implements TR-01 (1Hz), TR-02 (JSON), TR-03 (requests POST), TR-04 (data ranges).
    """

    def __init__(self, triage_url: str, token: str = "<TOKEN>", retry_interval: float = 5.0):
        self.triage_url = triage_url.rstrip("/")
        self.headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
        self.retry_interval = retry_interval
        self._stop_event = threading.Event()
        self._latest_packet_lock = threading.Lock()
        self._latest_packet = None
        self.state = "stable"

        self._producer_thread = threading.Thread(target=self._produce_loop, name="VSA-Producer", daemon=True)
        self._poster_thread = threading.Thread(target=self._post_loop, name="VSA-Poster", daemon=True)

    def set_state(self, state: str):
        if state not in ("stable", "deteriorating", "critical"):
            raise ValueError("state must be one of: stable, deteriorating, critical")
        self.state = state
        logging.info("VSA state set to %s", state)

    def start(self):
        logging.info("Starting VirtualSensorAgent -> POST %s", self.triage_url)
        self._stop_event.clear()
        if not self._producer_thread.is_alive():
            self._producer_thread = threading.Thread(target=self._produce_loop, name="VSA-Producer", daemon=True)
            self._producer_thread.start()
        if not self._poster_thread.is_alive():
            self._poster_thread = threading.Thread(target=self._post_loop, name="VSA-Poster", daemon=True)
            self._poster_thread.start()

    def stop(self):
        logging.info("Stopping VirtualSensorAgent")
        self._stop_event.set()
        if self._producer_thread.is_alive():
            self._producer_thread.join(timeout=2)
        if self._poster_thread.is_alive():
            self._poster_thread.join(timeout=2)

    def _produce_loop(self):
        """
        TR-01: Generates a packet every 1 second (1Hz frequency).
        """
        while not self._stop_event.is_set():
            packet = self._generate_packet()
            with self._latest_packet_lock:
                self._latest_packet = packet
            logging.debug("Generated packet (TR-01 @1Hz): %s", packet)
            time.sleep(1.0)  # TR-01: 1Hz frequency

    def _post_loop(self):
        """
        TR-03: Attempts to POST the most recent packet using requests library.
        If the triage agent is offline, retries every retry_interval seconds without crashing.
        """
        while not self._stop_event.is_set():
            packet = None
            with self._latest_packet_lock:
                packet = self._latest_packet

            if packet is None:
                time.sleep(0.2)
                continue

            if not self._is_valid_packet(packet):
                logging.error("Invalid packet structure, skipping post: %s", packet)
                time.sleep(self.retry_interval)
                continue

            payload = self._packet_to_json(packet)

            try:
                url = f"{self.triage_url}/ingest"
                logging.debug("TR-03: Posting JSON payload to %s", url)
                # TR-03: Use requests library to POST
                resp = requests.post(url, headers=self.headers, data=payload.encode("utf-8"), timeout=5)
                resp.raise_for_status()
                logging.info("TR-03: Posted packet successfully (status=%s)", resp.status_code)
                time.sleep(0.1)
            except requests.RequestException as e:
                logging.warning("TR-03: Failed to post packet: %s -- retrying in %.1fs", e, self.retry_interval)
                sleep_until = time.time() + self.retry_interval
                while not self._stop_event.is_set() and time.time() < sleep_until:
                    time.sleep(0.2)

    def _generate_packet(self):
        """
        TR-02: Output in JSON-compatible dict format.
        TR-04: Ensure HR [30-150 BPM] and SpO2 [70-100%].
        """
        # Generate HR and SpO2 according to current state
        if self.state == "stable":
            hr = random.randint(51, 90)
            spo2 = random.randint(96, 100)
        elif self.state == "deteriorating":
            hr = random.randint(91, 110)
            spo2 = random.randint(94, 95)
        elif self.state == "critical":
            hr = random.randint(132, 150)
            spo2 = random.randint(70, 90)
        else:
            hr = random.randint(51, 90)
            spo2 = random.randint(96, 100)

        # TR-04: Clamp to required ranges
        hr = max(30, min(150, hr))
        spo2 = max(70, min(100, spo2))

        # Synthetic PPG data
        samples = 64
        ppg = []
        freq = hr / 60.0
        for i in range(samples):
            t = i / samples
            base = 512 + 400 * math.sin(2 * math.pi * freq * t)
            noise = random.uniform(-30, 30)
            sample = int(max(0, min(1023, base + noise)))
            ppg.append(sample)

        # TR-02: JSON-compatible packet structure
        packet = {
            "device_id": "vsa-sim-001",
            "timestamp": datetime.utcnow().replace(tzinfo=timezone.utc).isoformat(),
            "hr": int(hr),
            "spo2": int(spo2),
            "ppg": ppg,
            "state": self.state,
        }
        return packet

    def _is_valid_packet(self, packet) -> bool:
        """Basic structural validation to ensure TR-02 JSON compatibility."""
        if not isinstance(packet, dict):
            return False
        required = {
            "device_id": str,
            "timestamp": str,
            "hr": int,
            "spo2": int,
            "ppg": list,
            "state": str,
        }
        for key, t in required.items():
            if key not in packet:
                logging.debug("Packet missing key: %s", key)
                return False
            if t is int and not isinstance(packet[key], int):
                return False
            if t is str and not isinstance(packet[key], str):
                return False
            if key == "ppg" and not (isinstance(packet["ppg"], list) and all(isinstance(x, int) for x in packet["ppg"])):
                return False
        return True

    def _packet_to_json(self, packet) -> str:
        """
        TR-02: Serialize packet to JSON string.
        Includes ISO-8601 timestamp already in packet.
        """
        try:
            return json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
        except (TypeError, ValueError) as e:
            logging.error("Failed to serialize packet to JSON: %s", e)
            safe = {
                "device_id": str(packet.get("device_id", "")),
                "timestamp": str(packet.get("timestamp", "")),
                "hr": int(packet.get("hr", 0)),
                "spo2": int(packet.get("spo2", 0)),
                "ppg": [int(x) for x in packet.get("ppg", []) if isinstance(x, int)],
                "state": str(packet.get("state", "")),
            }
            return json.dumps(safe, separators=(",", ":"), ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="Run Virtual Sensor Agent (VSA) simulator")
    parser.add_argument("--url", "-u", default="http://127.0.0.1:8000", help="Base URL of the Triage Agent")
    parser.add_argument("--state", "-s", choices=["stable", "deteriorating", "critical"], default="stable", help="Patient state to simulate")
    parser.add_argument("--token", "-t", default="<TOKEN>", help="Dummy Bearer token for Authorization header")
    args = parser.parse_args()

    vsa = VirtualSensorAgent(triage_url=args.url, token=args.token)
    vsa.set_state(args.state)
    try:
        vsa.start()
        # Demonstrate TR-01 (1Hz), TR-02 (JSON), TR-04 (data ranges)
        while True:
            with vsa._latest_packet_lock:
                pkt = vsa._latest_packet
            if pkt is not None:
                print(json.dumps(pkt, separators=(",", ":"), ensure_ascii=False))
            time.sleep(1.0)
    except KeyboardInterrupt:
        logging.info("KeyboardInterrupt received, shutting down.")
    finally:


        
        vsa.stop()


if __name__ == "__main__":
    main()