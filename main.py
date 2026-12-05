import csv
import json
import time
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

INPUT_FILE = "20_texts.csv"
OUTPUT_FILE = "output.csv"
MODEL_NAME = "gemini-3.5-flash-lite"
REQUEST_DELAY_SECONDS = 13  # щоб не перевищувати ліміт 5 запитів/хв на Free Tier

VALID_CATEGORIES = {"Продажі", "підтримка", "фінанси", "інше"}

ASSIGNEE_MAP = {
    "Продажі": "Команда продажів",
    "підтримка": "Команда підтримки",
    "фінанси": "Фінансовий відділ",
    "інше": "ручний розбір",
}

SYSTEM_PROMPT = """
Ти — асистент для первинного сортування клієнтських звернень.
Твоє завдання — повернути JSON за заданою схемою:
1. "category": одне зі значень ["Продажі", "підтримка", "фінанси", "інше"].
2. "summary": 1-2 речення українською строго за текстом звернення. Не вигадуй жодних фактів, яких немає у повідомленні.
3. "verif_require": "Так", якщо звернення неповне, нечітке, бракує контексту або воно поєднує кілька різних тем (наприклад, продажі і фінанси одночасно). Інакше — "ні".
4. "reason": коротке пояснення українською, якщо "verif_require" == "Так". Якщо "ні" — поверни порожній рядок "".
""".strip()


class TicketAnalysis(BaseModel):
    category: Literal["Продажі", "підтримка", "фінанси", "інше"]
    summary: str = Field(min_length=1)
    verif_require: Literal["Так", "ні"]
    reason: str


def assign_owner(category: str, needs_review: str) -> str:
    """Відповідальну команду призначає виключно правило в Python."""
    if needs_review == "Так":
        return "ручний розбір"
    return ASSIGNEE_MAP.get(category, "ручний розбір")


def analyze_ticket(client: genai.Client, text: str, max_retries: int = 3) -> TicketAnalysis:
    """Викликає Gemini API зі структурованою відповіддю та повторними спробами при тимчасових збоях."""
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=f"Текст звернення:\n{text}",
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=TicketAnalysis,
                    temperature=0.1,
                ),
            )
            raw_text = (response.text or "").strip()
            data = json.loads(raw_text)
            return TicketAnalysis.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise exc
        except Exception as exc:
            last_error = exc
            error_text = str(exc)

            # Якщо вичерпано добову квоту, повторювати запит немає сенсу
            if "PerDay" in error_text:
                raise RuntimeError(f"Вичерпано добову квоту API: {exc}") from exc

            if attempt < max_retries:
                wait_seconds = 5 * attempt
                print(f"  [retry {attempt}/{max_retries}] Тимчасова помилка API. Чекаю {wait_seconds}с...")
                time.sleep(wait_seconds)

    raise RuntimeError(f"API недоступний після {max_retries} спроб: {last_error}")


def process_row(client: genai.Client, ticket_id: str, text: str) -> dict[str, str]:
    """Обробляє один запис і гарантує, що помилка не зупинить весь пайплайн."""
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        return {
            "id": ticket_id,
            "категорія": "інше",
            "короткий_зміст": "",
            "відповідальний": "ручний розбір",
            "потрібна_перевірка": "Так",
            "причина_перевірки": "Порожній текст звернення у вхідному файлі",
        }

    try:
        analysis = analyze_ticket(client, cleaned_text)
        category = analysis.category
        summary = analysis.summary.strip()
        needs_review = analysis.verif_require
        reason = analysis.reason.strip()

        if category not in VALID_CATEGORIES or not summary:
            category = "інше"
            needs_review = "Так"
            reason = "Модель повернула неповні або некоректні поля"
        elif needs_review == "ні":
            reason = ""
        elif needs_review == "Так" and not reason:
            reason = "Позначено моделлю для ручної перевірки без уточнення причини"

        owner = assign_owner(category, needs_review)

        return {
            "id": ticket_id,
            "категорія": category,
            "короткий_зміст": summary,
            "відповідальний": owner,
            "потрібна_перевірка": needs_review,
            "причина_перевірки": reason,
        }

    except Exception as exc:
        print(f"  [ERROR] Звернення id={ticket_id} передано на ручний розбір: {exc}")
        return {
            "id": ticket_id,
            "категорія": "інше",
            "короткий_зміст": "",
            "відповідальний": "ручний розбір",
            "потрібна_перевірка": "Так",
            "причина_перевірки": f"Технічна помилка обробки: {type(exc).__name__}",
        }


def main() -> None:
    client = genai.Client()
    results: list[dict[str, str]] = []

    with open(INPUT_FILE, mode="r", encoding="utf-8-sig", newline="") as infile:
        reader = csv.DictReader(infile)
        rows = list(reader)

    total = len(rows)
    print(f"Знайдено звернень: {total}. Модель: {MODEL_NAME}. Починаю обробку...")

    for index, row in enumerate(rows, start=1):
        ticket_id = row.get("id", "").strip()
        text = row.get("текст_звернення", "")
        print(f"[{index}/{total}] Обробка id={ticket_id}...")

        result = process_row(client, ticket_id, text)
        results.append(result)

        if index < total:
            time.sleep(REQUEST_DELAY_SECONDS)

    fieldnames = [
        "id",
        "категорія",
        "короткий_зміст",
        "відповідальний",
        "потрібна_перевірка",
        "причина_перевірки",
    ]

    with open(OUTPUT_FILE, mode="w", encoding="utf-8-sig", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Готово! Результати збережено у {OUTPUT_FILE}")


if __name__ == "__main__":
    main()