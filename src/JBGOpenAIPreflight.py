"""A metadata-only check before starting a job that uses OpenAI."""
import openai

# Fixed application-owned messages: never return or log the upstream error,
# which can contain a fragment of the API key or other request details.
FAILURES = {
    "openai_key_missing": (400, "Ange en OpenAI API-nyckel för den valda analysen."),
    "openai_key_rejected": (400, "OpenAI godkände inte API-nyckeln. Kontrollera nyckeln."),
    "openai_model_unavailable": (400, "OpenAI gav inte åtkomst till vald modell eller modellinformationen. Kontrollera nyckelns behörighet eller välj en annan modell."),
    "openai_quota": (429, "OpenAI-kontots tillgängliga kvot är förbrukad. Kontrollera kontots fakturering och budget."),
    "openai_rate_limit": (429, "OpenAI begränsar antalet anrop just nu. Försök igen om en stund."),
    "openai_connection": (503, "Kunde inte nå OpenAI i tid. Försök igen om en stund."),
    "openai_unavailable": (503, "OpenAI är tillfälligt otillgängligt. Försök igen om en stund."),
    "openai_check_failed": (503, "Kunde inte kontrollera API-nyckeln och modellen. Kontrollera inställningarna och försök igen."),
}


def check_openai_model(api_key: str, model: str):
    """Return a fixed error code, or None if the model metadata is accessible.

    GET /models/{model} does not run inference or send the audio or prompts.
    It cannot guarantee that later analysis calls will be authorized or that
    sufficient quota will remain. Do not retry this interactive check.
    """
    if not api_key.strip():
        return "openai_key_missing"

    try:
        with openai.OpenAI(api_key=api_key, timeout=10.0, max_retries=0) as client:
            client.models.retrieve(model)
    except openai.APIConnectionError:
        # APITimeoutError is a subclass of APIConnectionError in the SDK.
        return "openai_connection"
    except openai.APIStatusError as err:
        status = err.status_code
        if status == 401:
            return "openai_key_rejected"
        if status in (403, 404):
            return "openai_model_unavailable"
        if status == 429:
            if err.code == "insufficient_quota":
                return "openai_quota"
            return "openai_rate_limit"
        if status == 408:
            return "openai_connection"
        if status >= 500:
            return "openai_unavailable"
        return "openai_check_failed"
    except Exception:
        # Fail closed, without exposing SDK exceptions or key fragments.
        return "openai_check_failed"
    return None
