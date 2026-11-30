"""The public Agent Card (design section 4.1). It offers only skills this process actually has."""
from __future__ import annotations

from typing import Iterable, Optional

from a2a.types.a2a_pb2 import (
    AgentCapabilities, AgentCard, AgentInterface, AgentSkill, ClientCredentialsOAuthFlow, HTTPAuthSecurityScheme,
    OAuth2SecurityScheme, OAuthFlows, SecurityRequirement, SecurityScheme, StringList,
)

from .grants import SKILL_SCOPES

DESCRIPTION = (
    "Glucose forecasts and clinician-reviewed glucose reports for synthetic patients only. Research output: not a "
    "diagnosis, not dosing advice, not a medical device. A report stays FHIR 'preliminary' permanently.")
SKILLS = {
    "forecast": ("Glucose forecast", "Forecast 30 and 60 minutes ahead. Input: one data part "
                 '{"skill": "forecast", "patient": "<pseudonym>"}.'),
    "glucose-report": ("Glucose report", "Summary of recent readings, released only after clinician review. Input: "
                       '{"skill": "glucose-report", "patient": "<pseudonym>", "hours": 1-72}.'),
}


def build_card(public_url: str, skills: Iterable[str], token_url: Optional[str] = None,
               version: str = "0.1.0") -> AgentCard:
    if token_url:
        scheme_name = "oauth2"
        scheme = SecurityScheme(oauth2_security_scheme=OAuth2SecurityScheme(flows=OAuthFlows(
            client_credentials=ClientCredentialsOAuthFlow(
                token_url=token_url, scopes={scope: skill for skill, scope in SKILL_SCOPES.items()}))))
    else:  # local development: a bearer token handed out by hand
        scheme_name = "bearer"
        scheme = SecurityScheme(http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="bearer",
                                                                                 bearer_format="JWT"))
    return AgentCard(
        name="GlucoPulse", description=DESCRIPTION, version=version,
        supported_interfaces=[AgentInterface(url=public_url.rstrip("/") + "/", protocol_binding="JSONRPC",
                                             protocol_version="1.0")],
        capabilities=AgentCapabilities(streaming=True, push_notifications=False, extended_agent_card=False),
        default_input_modes=["application/json"], default_output_modes=["application/json", "text/plain"],
        security_schemes={scheme_name: scheme},
        security_requirements=[SecurityRequirement(schemes={scheme_name: StringList()})],
        skills=[AgentSkill(id=skill, name=SKILLS[skill][0], description=SKILLS[skill][1], tags=["glucose"])
                for skill in SKILLS if skill in set(skills)],
    )
