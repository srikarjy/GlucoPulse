"""
The request gate (design sections 4.2, 4.8): a strict reading of the raw JSON, before the A2A library sees it.

The library drops unknown fields and accepts both `taskId` and `task_id`, so every object here is checked against an
allow-list of exact camelCase names. Anything not listed is refused.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from google.protobuf.timestamp_pb2 import Timestamp

from .grants import PATIENT_ID, SKILL_SCOPES

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602
INTERNAL, TASK_NOT_FOUND, NOT_CANCELABLE, PUSH_UNSUPPORTED = -32603, -32001, -32002, -32003
UNSUPPORTED, VERSION_UNSUPPORTED = -32004, -32009

# The only error texts a caller ever sees.
MESSAGES = {
    PARSE_ERROR: "Parse error",
    INVALID_REQUEST: "Invalid request",
    METHOD_NOT_FOUND: "Method not found",
    INVALID_PARAMS: "Invalid params",
    INTERNAL: "Internal error",
    TASK_NOT_FOUND: "Task not found",
    NOT_CANCELABLE: "Task cannot be canceled",
    PUSH_UNSUPPORTED: "Push notifications are not supported",
    UNSUPPORTED: "Operation not supported",
    VERSION_UNSUPPORTED: "Protocol version not supported; send A2A-Version: 1.0",
}
SKILL_REFUSED = "Skill not available"
PATIENT_REFUSED = "Patient not found or not available"

SEND_METHODS = ("SendMessage", "SendStreamingMessage")
PUSH_METHODS = tuple(f"{verb}TaskPushNotificationConfig{s}" for verb, s in
                     (("Create", ""), ("Get", ""), ("List", "s"), ("Delete", "")))
_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_STATES = frozenset(f"TASK_STATE_{s}" for s in
                    ("SUBMITTED", "WORKING", "COMPLETED", "FAILED", "CANCELED", "REJECTED"))


class Refused(Exception):
    def __init__(self, code: int, message: Optional[str] = None, request_id: Any = None, method: str = "",
                 skill: Optional[str] = None, patient: Optional[str] = None):
        super().__init__(code)
        self.code, self.message = code, message or MESSAGES[code]
        self.request_id, self.method, self.skill, self.patient = request_id, method, skill, patient


@dataclass(frozen=True)
class SkillCall:
    skill: str
    patient: str
    hours: Optional[int] = None


@dataclass(frozen=True)
class Call:
    request_id: Any
    method: str
    send: Optional[SkillCall] = None


def _require(ok: bool) -> None:
    if not ok:
        raise Refused(INVALID_PARAMS)


def _object(value: Any, required: set[str], optional: set[str] = frozenset()) -> dict:
    _require(isinstance(value, dict) and required <= set(value) <= required | set(optional))
    return value


def _id(value: Any) -> None:
    _require(isinstance(value, str) and bool(_ID.fullmatch(value)))


def _int(value: Any, low: int, high: int) -> int:
    # JSON numbers arrive as floats from protobuf-based clients: 24.0 is 24, 1.5 is not an integer.
    _require(type(value) in (int, float) and low <= value <= high and value == int(value))
    return int(value)


def _send(params: Any) -> SkillCall:
    params = _object(params, {"message"}, {"configuration"})
    message = _object(params["message"], {"messageId", "role", "parts"}, {"contextId"})
    _id(message["messageId"])
    if "contextId" in message:
        _id(message["contextId"])
    _require(message["role"] == "ROLE_USER")
    _require(isinstance(message["parts"], list) and len(message["parts"]) == 1)
    part = _object(message["parts"][0], {"data"}, {"mediaType"})
    _require(part.get("mediaType", "application/json") == "application/json")

    config = _object(params.get("configuration", {}), set(),
                     {"returnImmediately", "historyLength", "acceptedOutputModes"})
    if "returnImmediately" in config:
        _require(type(config["returnImmediately"]) is bool)
    if "historyLength" in config:
        _int(config["historyLength"], 0, 100)
    modes = config.get("acceptedOutputModes", [])
    _require(isinstance(modes, list) and len(modes) <= 5 and all(isinstance(m, str) and len(m) < 64 for m in modes))

    data = _object(part["data"], {"skill", "patient"}, {"hours"})
    skill, patient = data["skill"], data["patient"]
    _require(isinstance(skill, str) and skill in SKILL_SCOPES)
    _require(isinstance(patient, str) and bool(PATIENT_ID.fullmatch(patient)))
    _require(("hours" in data) == (skill == "glucose-report"))
    return SkillCall(skill, patient, _int(data["hours"], 1, 72) if "hours" in data else None)


def _timestamp(value: str) -> None:
    try:  # the parser the library uses; refused here so that the refusal is audited
        Timestamp().FromJsonString(value)
    except Exception:  # noqa: BLE001 - it raises several types on bad input
        raise Refused(INVALID_PARAMS) from None


def _task_params(method: str, params: Any) -> None:
    if method == "ListTasks":
        p = _object(params, set(), {"contextId", "status", "pageSize", "pageToken", "historyLength",
                                    "statusTimestampAfter", "includeArtifacts"})
        if "contextId" in p:
            _id(p["contextId"])
        _require("status" not in p or p["status"] in _STATES)
        if "pageSize" in p:
            _int(p["pageSize"], 1, 100)
        for name in ("pageToken", "statusTimestampAfter"):
            _require(name not in p or (isinstance(p[name], str) and len(p[name]) <= 512))
        if "statusTimestampAfter" in p:
            _timestamp(p["statusTimestampAfter"])
        _require("includeArtifacts" not in p or type(p["includeArtifacts"]) is bool)
    else:
        p = _object(params, {"id"}, {"historyLength"} if method == "GetTask" else set())
        _id(p["id"])
    if "historyLength" in p:
        _int(p["historyLength"], 0, 100)


def _no_duplicates(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate key")
    return out


def _no_constants(_):
    raise ValueError("NaN and Infinity are not JSON")


def parse(body: bytes) -> Call:
    try:
        doc = json.loads(body.decode("utf-8"), object_pairs_hook=_no_duplicates, parse_constant=_no_constants)
    except (ValueError, RecursionError):
        raise Refused(PARSE_ERROR) from None
    if not isinstance(doc, dict) or not {"jsonrpc", "id", "method"} <= set(doc) <= {"jsonrpc", "id", "method",
                                                                                   "params"}:
        raise Refused(INVALID_REQUEST)
    request_id, method = doc["id"], doc["method"]
    if type(request_id) not in (int, str):
        raise Refused(INVALID_REQUEST)
    if doc["jsonrpc"] != "2.0" or not isinstance(method, str):
        raise Refused(INVALID_REQUEST, request_id=request_id)
    params = doc.get("params", {})
    try:
        if method in SEND_METHODS:
            return Call(request_id, method, _send(params))
        if method in ("GetTask", "ListTasks", "CancelTask", "SubscribeToTask"):
            _task_params(method, params)
            return Call(request_id, method)
        if method in PUSH_METHODS:
            raise Refused(PUSH_UNSUPPORTED)
        if method == "GetExtendedAgentCard":
            raise Refused(UNSUPPORTED)
        raise Refused(METHOD_NOT_FOUND)
    except Refused as refused:
        refused.request_id = request_id
        refused.method = method if method in SEND_METHODS + PUSH_METHODS + (
            "GetTask", "ListTasks", "CancelTask", "SubscribeToTask", "GetExtendedAgentCard") else "unknown"
        raise
    except (TypeError, OverflowError):  # e.g. an unhashable value where a name was expected
        raise Refused(INVALID_PARAMS, request_id=request_id, method=method) from None


def error_body(request_id: Any, code: int, message: Optional[str] = None) -> dict:
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": code, "message": message or MESSAGES[code]}}
