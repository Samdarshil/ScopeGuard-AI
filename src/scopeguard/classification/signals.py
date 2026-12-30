"""Deterministic, inspectable observations about a request and its evidence.

Signals are inputs to the decision, not the decision. The lexicon below describes
common dimensions of software scope (channels, methods, formats...). It was written
from general knowledge, is deliberately small, and will miss things.
"""

from __future__ import annotations

import re

from scopeguard.classification.context import RequestContext, requirement_terms
from scopeguard.models import RetrievedRequirement, Signal
from scopeguard.utils.text import content_terms, find_framing, normalize, stem

# family -> {label: pattern over normalised text}
VARIANT_FAMILIES: dict[str, dict[str, str]] = {
    "sign-in method": {
        "Google sign-in": r"\bgoogle\b",
        "Apple sign-in": r"\bapple\b",
        "Facebook sign-in": r"\bfacebook\b",
        "Microsoft sign-in": r"\bmicrosoft\b(?! teams)",
        "GitHub sign-in": r"\bgithub\b",
        "LinkedIn sign-in": r"\blinkedin\b",
        "OTP": r"\botp\b",
        "single sign-on": r"\b(sso|saml|oauth)\b",
        "biometrics": r"\b(biometrics?|fingerprint|face ?id|face recognition|passkeys?)\b",
        "magic link": r"\bmagic link\b",
        "two-factor authentication": r"\b(2fa|authenticator)\b",
        "phone-number sign-in": r"\blogin\b.{0,40}\b(phone|mobile) ?(number)?\b|\b(phone|mobile) (number )?login\b",
    },
    "messaging channel": {
        "email": r"\bemails?\b",
        "SMS": r"\b(sms|text messages?)\b",
        "WhatsApp": r"\bwhatsapp\b",
        "Telegram": r"\btelegram\b",
        "push notifications": r"\bpush\b",
        "Slack": r"\bslack\b",
        "Microsoft Teams": r"\bmicrosoft teams\b",
        "voice calls": r"\b(voice|phone|automated) calls?\b|\bivr\b",
    },
    "payment method": {
        "UPI": r"\bupi\b",
        "card payment": r"\b(credit |debit )?cards?\b",
        "cash on delivery": r"\bcod\b",
        "net banking": r"\bnetbanking\b",
        "digital wallet": r"\bwallets?\b",
        "PayPal": r"\bpaypal\b",
        "cryptocurrency": r"\b(crypto\w*|bitcoin)\b",
        "instalments": r"\b(emi|instal?lments?)\b",
        "recurring payment": r"\b(auto[ -]?pay|recurring|subscriptions?)\b",
        "bank transfer": r"\bbank transfers?\b",
    },
    "file format": {
        "CSV": r"\bcsv\b",
        "PDF": r"\bpdf\b",
        "Excel": r"\b(excel|xlsx?)\b",
        "Word": r"\b(docx|word (document|file|format))\b",
        "JSON": r"\bjson\b",
        "XML": r"\bxml\b",
    },
    "platform": {
        "Android": r"\bandroid\b",
        "iOS": r"\b(ios|iphone|ipad)\b",
        "mobile app": r"\b(mobile|native|phone) apps?\b",
        "desktop app": r"\bdesktop (app|application|client)s?\b",
        "wearables": r"\b(smart ?watch|wearables?)\b",
    },
    "language": {
        "Hindi": r"\bhindi\b",
        "French": r"\bfrench\b",
        "Spanish": r"\bspanish\b",
        "German": r"\bgerman\b",
        "Arabic": r"\barabic\b",
        "other regional language": r"\b(tamil|telugu|marathi|bengali|gujarati)\b",
        "multiple languages": r"\b(multi[ -]?lingual|multiple languages|multi[ -]language)\b",
    },
    "currency": {
        "US dollars": r"\b(usd|dollars?)\b",
        "euros": r"\b(eur|euros?)\b",
        "pounds sterling": r"\b(gbp|sterling)\b",
        "multiple currencies": r"\bmulti(ple)?[ -]?currenc(y|ies)\b",
    },
    "frequency": {
        "real-time": r"\brealtime\b",
        "hourly": r"\bhourly\b",
        "daily": r"\bdaily\b",
        "weekly": r"\bweekly\b",
        "monthly": r"\bmonth(ly)?\b",
        "quarterly": r"\bquarterly\b",
        "yearly": r"\b(yearly|annual(ly)?)\b",
    },
    "user role": {
        "a manager role": r"\b(managers?|supervisors?)\b",
        "a staff role": r"\b(staff|employees?)\b",
        "a vendor role": r"\b(vendors?|suppliers?|resellers?)\b",
        "a moderator or auditor role": r"\b(moderators?|auditors?|accountants?)\b",
        "a sales representative role": r"\bsales (reps?|representatives?|agents?)\b",
        "a super administrator": r"\bsuper ?admins?\b",
        "guest access": r"\bguests?\b",
        "an additional role": r"\b(new|another|third|custom) (user )?roles?\b",
    },
    "external system": {
        "Tally": r"\btally\b",
        "SAP": r"\bsap\b",
        "Salesforce": r"\bsalesforce\b",
        "Zoho": r"\bzoho\b",
        "QuickBooks": r"\bquickbooks\b",
        "Shopify": r"\bshopify\b",
        "HubSpot": r"\bhubspot\b",
        "Jira": r"\bjira\b",
        "Xero": r"\bxero\b",
        "ERP": r"\berp\b",
        "CRM": r"\bcrm\b",
    },
}
# Words in an exclusion that cover a whole family, e.g. "languages other than English".
FAMILY_EXCLUSION_WORDS = {
    "language": r"\blanguages?\b",
    "currency": r"\bcurrenc(y|ies)\b",
    "platform": r"\b(mobile applications?|native apps?)\b",
}

# "Currencies other than INR" excludes everything except INR, so INR must not count as excluded.
_ALLOWED_VALUE = re.compile(r"\bother than [\w -]+?(?=\s+and\b|\s*[,.;]|$)")

_CHANGE = re.compile(
    r"\binstead\b|\brather than\b|\beven (after|if|once)\b|\b(increase|raise|extend|reduce|decrease|lower)\b"
    r"|\breplace\b|\bswitch (it |them )?to\b|\bwithout (needing|requiring|having|an?)\b"
    r"|\bno longer (require|need)\w*\b|\bremove the (limit|restriction|need)\b"
    r"|\bunlimited\b|\bno limits?\b|\bwithout (any )?limits?\b"
)
# Widening who can see or do something is a security decision, however close the wording is
# to the requirement it widens ("see other companies' orders" reads like "see their orders").
_WIDER_ACCESS = re.compile(
    r"\b(?:other|another)\s+(?:customer|compan|user|client|supplier|account)\w*"
    r"|\b(?:every|all)\s+compan(?:y|ies)\b|\b(?:every|all)\s+(?:customers?|users?)'s?(?=\s)"
    r"|\b(?:everyone|anyone|anybody|publicly|the public)\b|\bvisible to (?:all|every)\w*"
    r"|\bwithout (?:signing|logging) ?in\b|\bwithout (?:a |an |any )?(?:login|password|account|permission)\b"
    r"|\bsab ?ko\b"
)
# Removing or switching off behaviour reads almost the same as delivering it to an embedding model:
# "stop sending confirmation emails" is very close to the requirement that sends them.
_REMOVAL = re.compile(
    r"^\W*(?:(?:hi|hey|hello)\b\W*(?:team\b\W*)?)?"
    r"(?:(?:please|pls|plz|kindly|also|can you|could you|can we|could we|we want to|we need to|we would like to"
    r"|we'd like to|i want to|let's)\s+)*"
    r"(?P<verb>stop|remove|disable|delete|drop|hide|scrap|take out|take away|turn off|switch off|get rid of)\b"
    r"|\bno longer (?:be able|need|want|send|show|allow|require)\w*\b"
    r"|\bany ?more\b"
    r"|\b(?:hata (?:do|dena|dijiye)|hatao|band (?:kar|karo|kardo|kar do))\b"
)
_NEGATION = re.compile(
    r"\b(?:do not|don't|dont|does not|doesn't|did not|didn't|should not|shouldn't|never)"
    r" (?:want|need|require|build|add|include|create|implement|send|show|allow|let|ask|use)\w*\b"
    r"|\bno need (?:for|to|of)\b"
    r"|\b(?:nahi|nahin|mat) (?:chahiye|chahie)\b"
)
_VAGUE = re.compile(
    r"\b(better|improve\w*|nicer|smarter|user[ -]?friendly|intuitive|seamless|streamline\w*|optimi[sz]\w*"
    r"|enhance\w*|clunky|slick|moderni[sz]\w*|revamp\w*|redesign\w*|polish\w*|faster|quicker|smoother|easier"
    r"|cleaner|professional|attractive|flexible|robust|detailed|useful)\b"
    r"|\bnot (great|good|ideal|nice)\b|\bsomething about\b|\bmore (control|options|information|detail|powerful)\b"
    r"|\bfeels? (off|slow|dated|old)\b"
)
_DEFECT = re.compile(
    r"\b(broken|bugs?|not working|isn'?t working|doesn'?t work|stopped working|fix|crash\w*|fails|failing)\b"
)

_TIME_UNITS = {"second": 1 / 60, "minute": 1, "min": 1, "hour": 60, "day": 1440, "week": 10080}
_SIZE_UNITS = {"kb": 1 / 1024, "mb": 1, "gb": 1024}
_COUNT_UNITS = ("attempt", "product", "notification", "role", "character", "item", "user")
_QUANTITY = re.compile(
    rf"\b(\d+(?:[.,]\d+)?)\s*(?:consecutive |failed |most recent )?"
    rf"({'|'.join([*_TIME_UNITS, *_SIZE_UNITS, *_COUNT_UNITS])})s?\b"
)


def quantities(text: str) -> dict[str, set[float]]:
    """Numbers with units, converted to a common base per dimension."""
    text = text.replace("half an hour", "30 minute").replace("an hour", "1 hour")
    text = re.sub(r"(?<=\d),(?=(?:\d\d,)*\d{3}\b)", "", text)  # 10,000 and 1,00,000
    found: dict[str, set[float]] = {}
    for raw, unit in _QUANTITY.findall(text):
        value = float(raw.replace(",", "."))
        if unit in _TIME_UNITS:
            found.setdefault("duration", set()).add(value * _TIME_UNITS[unit])
        elif unit in _SIZE_UNITS:
            found.setdefault("size", set()).add(value * _SIZE_UNITS[unit])
        else:
            found.setdefault(unit, set()).add(value)
    return found


def _requirement_text(hit: RetrievedRequirement) -> str:
    return " . ".join(normalize(text) for text, _ in hit.requirement.passages())


def new_variants(context: RequestContext) -> list[tuple[str, str, list[str], bool]]:
    """(label, family, sibling IDs, mentioned elsewhere) for variants the matched requirements never mention.

    Siblings are matched requirements that name another member of the same family,
    e.g. the one that says "email" when the request says "SMS".
    """
    anchor_texts = [_requirement_text(h) for h in context.anchors]
    scope_texts = [_requirement_text(h) for h in context.approved]
    found = []
    for family, members in VARIANT_FAMILIES.items():
        for label, pattern in members.items():
            if not re.search(pattern, context.stripped):
                continue
            if any(re.search(pattern, text) for text in anchor_texts):
                continue
            siblings = [
                h.requirement.id
                for h, text in zip(context.anchors, anchor_texts)
                if any(re.search(other, text) for other in members.values())
            ]
            elsewhere = any(re.search(pattern, text) for text in scope_texts)
            found.append((label, family, siblings, elsewhere))
    return found


def _shares_distinctive_word(context: RequestContext, hit: RetrievedRequirement) -> bool:
    """A word of this item that appears in no approved requirement, and that the request uses."""
    words = set(content_terms(_ALLOWED_VALUE.sub(" ", _requirement_text(hit)))) - context.approved_vocabulary
    return bool(words & set(context.terms))


def clear_exclusion(context: RequestContext) -> RetrievedRequirement | None:
    """An exclusion the request plainly asks for.

    This is the document speaking, so the pipeline lets it decide instead of the model.
    """
    for hit in context.excluded:
        if (
            hit.similarity >= context.thresholds.strong_side
            and hit.similarity >= context.best_similarity
            and _shares_distinctive_word(context, hit)
        ):
            return hit
    return None


def _plain_text(context: RequestContext) -> str:
    """The request as typed: normalising Hinglish would remove the words that negate it."""
    return context.request.text.lower().replace("\u2019", "'")


def removal_wording(context: RequestContext) -> str | None:
    match = _REMOVAL.search(_plain_text(context))
    if not match:
        return None
    verb = match.group("verb")
    if verb and any(stem(verb) in requirement_terms(hit.requirement) for hit in context.anchors):
        return None  # the approved requirement itself describes removing this
    return (verb or match.group(0)).strip()


def side_match(context: RequestContext, candidates: list[RetrievedRequirement]) -> RetrievedRequirement | None:
    """Is the request about one of these exclusions or open items?"""
    limits = context.thresholds
    for hit in candidates:
        if hit.similarity >= limits.strong_side and hit.similarity >= context.best_similarity:
            return hit
        text = _requirement_text(hit)
        covers_family = any(
            re.search(word_pattern, text)
            and any(re.search(p, context.stripped) for p in VARIANT_FAMILIES[family].values())
            for family, word_pattern in FAMILY_EXCLUSION_WORDS.items()
        )
        if (_shares_distinctive_word(context, hit) and hit.similarity >= limits.term_side) or covers_family:
            return hit
    return None


def detect_signals(context: RequestContext) -> list[Signal]:
    signals: list[Signal] = []
    anchor_ids = [h.requirement.id for h in context.anchors]

    def add(code: str, direction: str, message: str, ids: list[str] | None = None) -> None:
        signals.append(Signal(code=code, direction=direction, message=message, requirement_ids=ids or []))

    if context.request.injection_suspected:
        add("INJECTION_SUSPECTED", "INFO",
            "The request contains text that tries to instruct the classifier. It was treated as data only.")
    if context.request.non_latin:
        add("NON_LATIN_TEXT", "AMBIGUOUS",
            "The request is mostly in a non-Latin script, which the local models cannot read reliably.")
    if framing := find_framing(context.normalized):
        add("SMALL_CHANGE_FRAMING", "INFO",
            f"Wording such as \"{framing[0]}\" does not affect scope and was ignored.")
    if context.hinglish:
        add("MIXED_LANGUAGE", "INFO", "Hinglish wording detected and partly normalised to English before matching.")

    if hit := side_match(context, context.excluded):
        add("EXCLUSION_MATCH", "OUT_OF_SCOPE",
            f"{hit.requirement.id} ({hit.requirement.section}, not in the approved scope) covers this: \"{hit.requirement.description or hit.requirement.title}\"",
            [hit.requirement.id])
    if hit := side_match(context, context.pending):
        add("OPEN_ITEM_MATCH", "AMBIGUOUS",
            f"{hit.requirement.id} ({hit.requirement.section}) has not been agreed: \"{hit.requirement.title}\"",
            [hit.requirement.id])

    variants = new_variants(context)
    if variants:
        named = ", ".join(f"{label} ({family})" for label, family, _, _ in variants)
        ids = list(dict.fromkeys(i for _, _, related, _ in variants for i in related))
        if not ids and context.best_similarity >= context.thresholds.support:
            ids = anchor_ids[:1]
        if not any(elsewhere for *_, elsewhere in variants):
            where = "no approved requirement mentions"
        else:
            where = f"{' / '.join(ids)} does not mention" if ids else "the matched requirements do not mention"
        add("NEW_VARIANT", "OUT_OF_SCOPE", f"Names {named}, which {where}.", ids)

    asked = quantities(context.stripped)
    if asked:
        for hit in context.anchors:
            approved = quantities(_requirement_text(hit))
            clashes = [k for k in asked if k in approved and not asked[k] & approved[k]]
            if clashes:
                add("VALUE_CONFLICT", "OUT_OF_SCOPE",
                    f"The requested {clashes[0]} differs from the value approved in {hit.requirement.id}.",
                    [hit.requirement.id])
                break

    if match := _CHANGE.search(context.stripped):
        add("CHANGES_APPROVED_BEHAVIOUR", "OUT_OF_SCOPE",
            f"Wording \"{match.group(0)}\" suggests changing approved behaviour rather than delivering it.",
            anchor_ids[:1])
    if wording := removal_wording(context):
        add("REMOVES_BEHAVIOUR", "AMBIGUOUS",
            f"\"{wording}\" asks to remove or switch something off. Changing what was approved needs a decision.",
            anchor_ids[:1])
    if match := _WIDER_ACCESS.search(_plain_text(context)):
        add("WIDENS_ACCESS", "AMBIGUOUS",
            f"\"{match.group(0)}\" widens who can see or do something. That is a security decision.",
            anchor_ids[:1])
    for part in context.unsupported_parts[:1]:
        add("PARTLY_UNSUPPORTED", "OUT_OF_SCOPE",
            f"No approved requirement supports this part of the request: \"{part}\".")
    if match := _NEGATION.search(_plain_text(context)):
        add("NEGATED_REQUEST", "AMBIGUOUS",
            f"\"{match.group(0)}\" says something is not wanted. Negation is not reliably understood here.")
    if match := _VAGUE.search(context.stripped):
        add("VAGUE_WORDING", "AMBIGUOUS",
            f"\"{match.group(0)}\" is a judgement, not a testable behaviour.", anchor_ids[:1])
    if _DEFECT.search(context.stripped):
        add("DEFECT_REPORT", "IN_SCOPE",
            "Reads as a defect in existing behaviour rather than a new capability.", anchor_ids[:1])

    if unseen := context.unseen_terms:
        # Stems are for matching; show the words the client actually typed.
        words = _original_words(context, unseen)
        add("TERMS_NOT_IN_SCOPE", "INFO", f"Words not found in any approved requirement: {', '.join(words)}.")
    return signals


def _original_words(context: RequestContext, stems: list[str]) -> list[str]:
    words = []
    for token in re.findall(r"[a-z0-9]+", context.stripped):
        if any(s in stems for s in content_terms(token)) and token not in words:
            words.append(token)
    return words[:8]
