"""Safe, application-owned classification of API failures (no raw error text)."""
import openai


def classify_openai_error(error):
    if isinstance(error, openai.APIConnectionError):
        return "openai_connection"
    if isinstance(error, openai.APIStatusError):
        status = error.status_code
        if status == 401:
            return "openai_key_rejected"
        if status in (403, 404):
            return "openai_model_unavailable"
        if status == 429:
            return "openai_quota" if error.code == "insufficient_quota" else "openai_rate_limit"
        if status == 408:
            return "openai_connection"
        if status >= 500:
            return "openai_unavailable"
        return "openai_request_rejected"
    return "analysis_failed"


PERMANENT_ERRORS = frozenset({
    "openai_key_rejected", "openai_model_unavailable", "openai_quota",
})

ANALYSIS_REASONS = {
    "openai_key_rejected": "OpenAI godkände inte API-nyckeln.",
    "openai_model_unavailable": "OpenAI gav inte åtkomst till vald modell eller det begärda anropet.",
    "openai_quota": "OpenAI-kontots tillgängliga kvot är förbrukad.",
    "openai_rate_limit": "OpenAI begränsade antalet anrop.",
    "openai_connection": "Anslutningen till OpenAI misslyckades eller tog för lång tid.",
    "openai_unavailable": "OpenAI var tillfälligt otillgängligt.",
    "openai_request_rejected": "OpenAI avvisade analysanropet.",
    "analysis_failed": "Ett tekniskt fel uppstod under analysen.",
    "analysis_no_result": "Analysen gav inget användbart resultat.",
    "analysis_incomplete": "Analysen returnerade inte tillräckligt av den ursprungliga texten.",
}


def analysis_failure_text(failure):
    prefix = ("Analysen hoppades över på grund av ett tidigare fel."
              if failure["skipped"] else "Analysen kunde inte genomföras.")
    return prefix + " " + ANALYSIS_REASONS[failure["code"]]
