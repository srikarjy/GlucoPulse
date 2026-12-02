"""
Asks GlucoPulse for a forecast with the official A2A client, as another organisation's agent would. It knows nothing
about GlucoPulse's internals: the Agent Card, a token and a patient id are all it has.

    HOSPITAL_AGENT_TOKEN=... python -m agents.hospital_sim.client gp-<pseudonym> --url http://127.0.0.1:8780

Runs in the A2A venv. It prints research output about synthetic patients: not for any clinical use.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import uuid

import httpx
from a2a.client import ClientConfig, ClientFactory
from a2a.types import a2a_pb2
from google.protobuf.json_format import MessageToDict, ParseDict


async def request_forecast(url: str, token: str, patient: str) -> dict:
    """{"state", "message", "bundle", "summary"}; bundle and summary are None unless the task completed."""
    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=90) as http:
        client = await ClientFactory(ClientConfig(httpx_client=http, streaming=False)).create_from_url(url)
        request = ParseDict({"message": {"messageId": str(uuid.uuid4()), "role": "ROLE_USER", "parts": [
            {"data": {"skill": "forecast", "patient": patient}}]}}, a2a_pb2.SendMessageRequest())
        task = [event async for event in client.send_message(request)][-1].task
    result = {"state": a2a_pb2.TaskState.Name(task.status.state),
              "message": " ".join(p.text for p in task.status.message.parts), "bundle": None, "summary": None}
    for part in (p for artifact in task.artifacts for p in artifact.parts):
        if part.HasField("data"):
            result["bundle"] = MessageToDict(part.data)
        elif part.HasField("text"):
            result["summary"] = part.text
    return result


def main(argv=None) -> None:  # pragma: no cover
    ap = argparse.ArgumentParser(description="Ask GlucoPulse for a glucose forecast.")
    ap.add_argument("patient", help="pseudonym this agent was granted")
    ap.add_argument("--url", default="http://127.0.0.1:8780")
    a = ap.parse_args(argv)
    token = os.getenv("HOSPITAL_AGENT_TOKEN")
    if not token:
        raise SystemExit("set HOSPITAL_AGENT_TOKEN")
    result = asyncio.run(request_forecast(a.url, token, a.patient))
    print(f"{result['state']}: {result['message']}")
    if not result["bundle"]:
        raise SystemExit(1)
    print(result["summary"])
    for entry in result["bundle"]["entry"]:
        resource = entry["resource"]
        if resource["resourceType"] == "Observation":
            low, high = (c["valueQuantity"]["value"] for c in resource["component"])
            print(f"  {resource['effectiveDateTime']}  {resource['valueQuantity']['value']:g} mg/dL "
                  f"(80% interval {low:g} to {high:g})")


if __name__ == "__main__":  # pragma: no cover
    main()
