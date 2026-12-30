"""Areas a change is likely to touch. A checklist for the team, not an estimate."""

from __future__ import annotations

import re

from scopeguard.models import Classification, Impact, Requirement

CATEGORY_AREAS = {
    "authentication": ["Authentication service", "Account and session security"],
    "user_management": ["User accounts and roles", "Access control"],
    "catalogue_and_search": ["Catalogue and search"],
    "orders": ["Order workflow"],
    "payments": ["Payments and billing", "Security review"],
    "notifications": ["Notification service", "Message templates"],
    "dashboard": ["Dashboard screens"],
    "reporting": ["Reporting and exports"],
    "administration": ["Admin tools"],
    "integrations": ["External integrations"],
    "security": ["Security review"],
    "deployment": ["Deployment pipeline and environments"],
    "analytics": ["Usage analytics"],
}
FAMILY_AREAS = {
    "sign-in method": ["External identity or OTP provider", "Security review"],
    "messaging channel": ["External messaging provider", "Contact data and consent"],
    "payment method": ["Payment gateway configuration", "Payment reconciliation"],
    "file format": ["Export and import formats"],
    "platform": ["New client platform", "Release process"],
    "language": ["Localisation of screens and messages"],
    "currency": ["Pricing and currency handling"],
    "frequency": ["Scheduling and background jobs"],
    "external system": ["External system integration"],
    "user role": ["User accounts and roles", "Access control"],
}
_FAMILY_IN_SIGNAL = re.compile(r"\((" + "|".join(map(re.escape, FAMILY_AREAS)) + r")\)")


def assess_impact(classification: Classification, matched: list[Requirement], variant_message: str = "") -> Impact:
    areas: list[str] = []
    for requirement in matched:
        areas += CATEGORY_AREAS.get(requirement.category, [requirement.category.replace("_", " ").capitalize()])
    if classification != Classification.IN_SCOPE:
        for family in _FAMILY_IN_SIGNAL.findall(variant_message):
            areas += FAMILY_AREAS[family]
        areas.append("Testing")
    # Complexity stays "unknown": nothing here measures effort.
    return Impact(areas=list(dict.fromkeys(areas))[:8], estimated_complexity="unknown")
