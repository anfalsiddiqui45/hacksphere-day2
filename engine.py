import json
import os
import re
import time
from datetime import datetime
from difflib import get_close_matches
from pathlib import Path
from typing import Any, Dict, List, Optional
from groq import Groq

BASE_DIR = Path(__file__).parent
CATALOG_PATH = BASE_DIR / "catalog.json"
CUSTOMERS_PATH = BASE_DIR / "customers.json"
STATE_PATH = BASE_DIR / "runtime_state.json"


def _load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from .env into os.environ without external dependencies."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


_load_dotenv(BASE_DIR / ".env")

PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "openai/gpt-oss-20b")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "openai/gpt-oss-120b")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3-turbo")
VISION_MODEL = os.getenv("VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")

IMAGE_MIME_TYPES = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "gif": "image/gif",
}

ROMAN_URDU_MARKERS = {
    "chawal", "doodh", "anday", "anda", "cheeni", "chini", "atta", "ghee", "tel",
    "chai", "patti", "daal", "namak", "mirch", "sabzi", "pyaz", "aloo", "tamatar",
    "dedh", "derh", "paao", "pao", "pav", "darjan", "aadha", "adha", "sawa", "dhai",
    "aur", "wohi", "wahi", "jo", "pichli", "baar", "liya", "li", "tha", "thi", "the",
    "chahiye", "bhej", "bhejo", "bhejdo", "dena", "kar", "karo", "kardo", "bhai",
    "wala", "wali", "hata", "hatao", "nikal", "kal", "aaj", "kharab", "badbu",
    "purana", "shikayat", "galat", "ghalat", "wapis", "kitne", "kitna", "kilo",
    "mera", "meri", "mere", "pichla", "pehlay", "pehle", "abhi", "jaldi", "haan",
}

PASHTO_SCRIPT_MARKERS = set("ټډړږښڅځګڼېۍۀ")
ROMAN_PASHTO_MARKERS = {
    "pashto", "pushto", "pukhto", "sanga", "tsanga", "za", "zama", "sta",
    "staso", "ghwari", "ghwaram", "manana", "kor", "wakhla", "pukhtana",
}

ENGLISH_MARKERS = {
    "kg", "g", "gram", "grams", "liter", "litre", "pack", "packs", "dozen", "piece",
    "pieces", "rice", "milk", "egg", "eggs", "sugar", "tea", "whitener", "order",
    "please", "same", "last", "time", "usual", "remove", "make", "change", "deliver",
    "tomorrow", "instead", "today", "cancel", "add", "want", "need", "send", "price",
    "bill", "refund", "complaint", "expired", "damaged", "new", "update", "half",
}

UNIT_ALIASES = {
    "dedh": 1.5,
    "derh": 1.5,
    "paao": 0.25,
    "pao": 0.25,
    "pav": 0.25,
    "darjan": 12.0,
    "dozen": 12.0,
    "half dozen": 6.0,
    "aadha darjan": 6.0,
}

UNIT_WORD_MAP = {
    "kilo": "kg",
    "kilos": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "litre": "liter",
    "litres": "liter",
    "liters": "liter",
    "pcs": "piece",
    "pc": "piece",
    "pieces": "piece",
    "adad": "piece",
    "adady": "piece",
    "packs": "pack",
    "pkt": "pack",
    "pkts": "pack",
    "packet": "pack",
    "packets": "pack",
}

AFFIRMATIVE_REPLIES = {
    "yes", "y", "haan", "han", "ji", "ji haan", "ok", "okay", "same",
    "theek", "thik", "theek hai", "confirm", "bilkul", "krdo", "kardo",
    "kar do", "bhej do", "send",
}

NEGATIVE_REPLIES = {
    "no", "n", "nahi", "na", "nope", "cancel", "mat bhejo", "change",
}

REPEAT_ORDER_PHRASES = (
    "same as last time",
    "the usual",
    "same as usual",
    "usual order",
    "pichli baar wala",
    "wohi pichli baar",
    "same order",
)

SEMANTIC_CONCEPTS = {
    "rice": {"chawal", "rice", "basmati", "sella", "broken", "tota", "biryani", "pulao", "grain", "وریجې", "وريجې", "وریجی"},
    "milk": {"doodh", "milk", "olpers", "olper's", "tarang", "chai", "tea", "whitener", "dairy", "شیدې", "شيدي"},
    "eggs": {"anday", "anda", "egg", "eggs", "هګۍ", "هګی"},
    "sugar": {"cheeni", "chini", "sugar", "meetha", "sweet", "بوره"},
}

PRICE_DISPUTE_KEYWORDS = [
    "galat bill", "ghalat bill", "bill zyada", "price wrong", "rate zyada",
    "overcharged", "mehnga", "mehenga", "rate galat", "price dispute", "paisay zyada",
]

COMPLAINT_KEYWORDS = [
    "kharab", "badbu", "purana", "expired", "damaged", "complaint",
    "shikayat", "refund", "wapis", "film", "news",
]


def _get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY environment variable is not set.")
    return Groq(api_key=api_key)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def init_state() -> Dict[str, Any]:
    catalog = load_json(CATALOG_PATH, [])
    customers = load_json(CUSTOMERS_PATH, {})
    existing = load_json(STATE_PATH, None)
    if existing:
        existing_by_sku = {p["sku"]: p for p in existing.get("catalog", [])}
        for seed_item in catalog:
            if seed_item["sku"] not in existing_by_sku:
                existing.setdefault("catalog", []).append(seed_item)
            else:
                current = existing_by_sku[seed_item["sku"]]
                if "category" not in current and "category" in seed_item:
                    current["category"] = seed_item["category"]
                aliases = current.setdefault("aliases", [])
                for alias in seed_item.get("aliases", []):
                    if alias not in aliases:
                        aliases.append(alias)
        existing.setdefault("pending_clarifications", {})
        existing.setdefault("chat_history", {})
        return existing

    state = {
        "catalog": catalog,
        "customers": customers,
        "orders": [],
        "ledger": [],
        "decisions_queue": [],
        "flagged_messages": [],
        "pending_clarifications": {},
        "chat_history": {},
        "trace_calls": [],
        "recent_fingerprints": [],
        "full_run_tokens": 0,
        "latest_update_tokens": 0,
        "order_counter": 100,
    }
    save_json(STATE_PATH, state)
    return state


def _record_trace(
    state: Dict[str, Any],
    model: str,
    area: str,
    input_preview: str,
    output_preview: str,
    usage: Any,
    is_update: bool = False,
    pipeline_steps: Optional[List[str]] = None,
    extracted_json: Optional[Dict[str, Any]] = None,
    risk_flags: Optional[List[str]] = None,
) -> None:
    in_tok = getattr(usage, "prompt_tokens", 0) or 0
    out_tok = getattr(usage, "completion_tokens", 0) or 0
    tot_tok = getattr(usage, "total_tokens", 0) or (in_tok + out_tok)

    entry = {
        "callNumber": len(state["trace_calls"]) + 1,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "model": model,
        "area": area,
        "inputTokens": in_tok,
        "outputTokens": out_tok,
        "totalTokens": tot_tok,
        "inputPreview": input_preview[:140],
        "outputPreview": output_preview[:160],
        "fullOutput": output_preview,
        "pipelineSteps": pipeline_steps or [],
        "extractedJson": extracted_json,
        "riskFlags": risk_flags or [],
    }
    state["trace_calls"].append(entry)
    state["full_run_tokens"] += tot_tok
    if is_update:
        state["latest_update_tokens"] += tot_tok


def normalize_and_validate_phone(raw_phone: str) -> Dict[str, Any]:
    """Validate and normalize a customer phone before accepting chat input."""
    raw = (raw_phone or "").strip()
    if raw and not re.fullmatch(r"\+?[0-9\s().-]+", raw):
        return {"valid": False, "digits": "", "normalized": raw, "reason": "Use digits and an optional leading + for your phone number."}
    digits = re.sub(r"\D", "", raw)
    if digits.startswith("00"):
        digits = digits[2:]
    if digits.startswith("03") and len(digits) == 11:
        digits = "92" + digits[1:]
    elif digits.startswith("3") and len(digits) == 10:
        digits = "92" + digits

    if not digits:
        return {"valid": False, "digits": "", "normalized": "", "reason": "Enter your phone number before sending a message."}
    if digits.startswith("923") and len(digits) != 12:
        return {"valid": False, "digits": digits, "normalized": raw, "reason": "Enter a valid Pakistani mobile number, such as +92-300-5550192."}
    if len(digits) < 10 or len(digits) > 15 or digits.startswith("0"):
        return {"valid": False, "digits": digits, "normalized": raw, "reason": "Enter a valid phone number with country code."}
    if len(set(digits)) <= 1:
        return {"valid": False, "digits": digits, "normalized": raw, "reason": "Enter a valid phone number."}

    normalized = f"+92-{digits[2:5]}-{digits[5:]}" if digits.startswith("92") and len(digits) == 12 else f"+{digits}"
    return {"valid": True, "digits": digits, "normalized": normalized, "reason": "Valid phone number."}


def detect_language(text: str) -> Dict[str, Any]:
    """Detect Pashto, Urdu, Roman Urdu, English, and mixed customer text."""
    clean = (text or "").strip()
    if not clean:
        return {
            "primary": "unknown",
            "languages": [],
            "has_pashto_script": False,
            "has_roman_pashto": False,
            "has_urdu_script": False,
            "has_roman_urdu": False,
            "has_english": False,
        }

    has_arabic_script = bool(re.search(r"[\u0600-\u06FF]", clean))
    has_pashto_script = any(char in PASHTO_SCRIPT_MARKERS for char in clean)
    has_urdu_script = has_arabic_script and not has_pashto_script
    latin_tokens = re.findall(r"[a-zA-Z]+", clean.lower())
    has_roman_pashto = any(tok in ROMAN_PASHTO_MARKERS for tok in latin_tokens)
    roman_hits = [tok for tok in latin_tokens if tok in ROMAN_URDU_MARKERS]
    english_hits = [tok for tok in latin_tokens if tok in ENGLISH_MARKERS]

    # Treat non-marker Latin tokens as weak English/Roman signal only if no Urdu markers dominate
    has_roman_urdu = len(roman_hits) > 0 and not has_roman_pashto
    has_english = len(english_hits) > 0 or (
        bool(latin_tokens) and not has_roman_urdu and not has_roman_pashto and not has_arabic_script
    )

    languages: List[str] = []
    if has_pashto_script or has_roman_pashto:
        languages.append("pashto")
    if has_urdu_script:
        languages.append("urdu")
    if has_roman_urdu:
        languages.append("roman_urdu")
    if has_english:
        languages.append("english")

    if len(languages) > 1:
        primary = "mixed"
    elif len(languages) == 1:
        primary = languages[0]
    else:
        primary = "unknown"

    return {
        "primary": primary,
        "languages": languages,
        "has_pashto_script": has_pashto_script,
        "has_roman_pashto": has_roman_pashto,
        "has_urdu_script": has_urdu_script,
        "has_roman_urdu": has_roman_urdu,
        "has_english": has_english,
    }


def _sanitize_extracted_payload(raw: Dict[str, Any], lang_info: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize structured LLM extraction output to guarantee required fields."""
    items_out: List[Dict[str, Any]] = []
    for entry in raw.get("items") or []:
        if not isinstance(entry, dict):
            continue
        item_name = str(entry.get("item") or "").strip()
        if not item_name:
            continue
        raw_conf = entry.get("confidence", 0.85)
        try:
            conf = max(0.0, min(1.0, float(raw_conf)))
        except (TypeError, ValueError):
            conf = 0.85

        qty_val = entry.get("quantity")
        if qty_val is not None:
            try:
                qty_val = float(qty_val)
                if qty_val.is_integer():
                    qty_val = int(qty_val)
            except (TypeError, ValueError):
                qty_val = None

        items_out.append({
            "item": item_name,
            "quantity": qty_val,
            "unit": (str(entry.get("unit")).strip() if entry.get("unit") else None),
            "brand": (str(entry.get("brand")).strip() if entry.get("brand") else None),
            "confidence": round(conf, 2),
            "raw_phrase": str(entry.get("raw_phrase") or "").strip(),
            "use_last_brand": bool(entry.get("use_last_brand", False)),
        })

    edit_action = raw.get("edit_action") if isinstance(raw.get("edit_action"), dict) else {}
    return {
        "detected_language": (
            "pashto" if "pashto" in lang_info.get("languages", [])
            else raw.get("detected_language") or lang_info["primary"]
        ),
        "languages_detected": lang_info["languages"],
        "intent": raw.get("intent") or "new_order",
        "same_as_last": bool(raw.get("same_as_last", False)),
        "items": items_out,
        "edit_action": {
            "remove_items": list(edit_action.get("remove_items") or []),
            "set_quantities": list(edit_action.get("set_quantities") or []),
            "delivery_shift": edit_action.get("delivery_shift"),
        },
    }


def call_text_llm(
    state: Dict[str, Any],
    area: str,
    prompt: str,
    is_update: bool = False,
    lang_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    client = _get_groq_client()
    lang_info = lang_info or detect_language(prompt)
    last_err = None
    for model_name in (PRIMARY_MODEL, FALLBACK_MODEL):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                temperature=0.1,
                response_format={"type": "json_object"},
                max_tokens=400,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Extract grocery order intent from Pashto, Urdu, Roman Urdu, English, or mixed text strictly as JSON. "
                            "Keys: "
                            "detected_language ('pashto'|'urdu'|'roman_urdu'|'english'|'mixed'), "
                            "intent ('new_order'|'edit_order'|'complaint_or_other'), "
                            "same_as_last (bool, true ONLY if entire order is 'same as last time'/'the usual'), "
                            "items (list of {item, quantity, unit, brand, confidence (0..1), raw_phrase, use_last_brand (bool)}), "
                            "edit_action ({remove_items:[], set_quantities:[], delivery_shift:null}). "
                            "Rules: convert local words carefully (dedh=1.5, paao=0.25 kg, darjan=12 or dozen). "
                            "If a single item says 'wohi doodh jo pichli baar liya tha', include that item in items with use_last_brand=true and keep same_as_last=false. "
                            "Pashto may be written in Arabic-based Pashto script or Roman Pashto. Identify the language from the message itself. Understand local grocery names and quantities; return item names in English/catalog-friendly form where possible. "
                            "Keep output concise valid JSON."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            content = resp.choices[0].message.content or "{}"
            _record_trace(state, model_name, area, prompt, content, resp.usage, is_update=is_update)
            parsed = json.loads(content)
            return _sanitize_extracted_payload(parsed, lang_info)
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(f"All text models failed: {last_err}")


def transcribe_audio(state: Dict[str, Any], file_path: str, is_update: bool = False) -> str:
    client = _get_groq_client()
    prompt_hint = (
        "This grocery order may be spoken in Pashto, Urdu, Roman Urdu, English, or a mixture. "
        "Transcribe it in the speaker's original language and script; do not translate or convert into Hindi/Devanagari. "
        "Preserve product names, quantities, and units."
    )
    with open(file_path, "rb") as audio_file:
        resp = client.audio.transcriptions.create(
            file=(Path(file_path).name, audio_file.read()),
            model=WHISPER_MODEL,
            prompt=prompt_hint,
            response_format="verbose_json",
        )
    text = (getattr(resp, "text", "") or "").strip()
    _record_trace(
        state,
        WHISPER_MODEL,
        "voice_stt",
        f"Audio file: {Path(file_path).name}",
        text,
        getattr(resp, "usage", None),
        is_update=is_update,
    )
    return text


def extract_from_image(state: Dict[str, Any], file_path: str, is_update: bool = False) -> str:
    import base64
    client = _get_groq_client()
    b64 = base64.b64encode(Path(file_path).read_bytes()).decode("utf-8")
    ext = Path(file_path).suffix.lower().lstrip(".")
    mime_type = IMAGE_MIME_TYPES.get(ext, "image/jpeg")
    prompt_text = (
        "Read this handwritten shopping list (Pashto, Urdu, Roman Urdu, or English). "
        "Transcribe every item, quantity, unit, and brand accurately as clear plain lines without guessing extra items."
    )
    resp = client.chat.completions.create(
        model=VISION_MODEL,
        temperature=0.1,
        max_tokens=300,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                ],
            }
        ],
    )
    text = (resp.choices[0].message.content or "").strip()
    _record_trace(state, VISION_MODEL, "image_ocr", prompt_text, text, resp.usage, is_update=is_update)
    return text


def normalize_quantity_and_unit(raw_qty: Any, raw_unit: Optional[str], text_hint: str = "") -> tuple[float, str]:
    unit = (raw_unit or "").strip().lower()
    unit = UNIT_WORD_MAP.get(unit, unit)
    hint_lower = (text_hint or "").lower()
    combined = f"{unit} {hint_lower}".strip()

    try:
        qty: Optional[float] = float(raw_qty) if raw_qty is not None else None
    except (TypeError, ValueError):
        qty = None

    if qty is None:
        if re.search(r"\b(dedh|derh)\b", combined):
            qty = 1.5
        elif re.search(r"\b(dhai|dhaai)\b", combined):
            qty = 2.5
        elif re.search(r"\b(aadha|adha|half)\b", combined) and not re.search(r"\b(half dozen|aadha darjan)\b", combined):
            qty = 0.5
        else:
            qty = 1.0

    if unit in ("paao", "pao", "pav") or (not unit and re.search(r"\b(paao|pao|pav)\b", hint_lower)):
        return round(qty * 0.25, 3), "kg"

    if re.search(r"\b(half dozen|aadha darjan)\b", combined) and unit != "piece":
        return 6.0, "piece"

    if unit in ("dozen", "darjan") or (unit in ("", "unit") and re.search(r"\b(dozen|darjan)\b", hint_lower)):
        return round(qty * 12.0, 2), "piece"

    if unit in ("g", "gram", "grams"):
        return round(qty / 1000.0, 3), "kg"

    return qty, (unit or "unit")


def match_catalog_item(
    catalog: List[Dict[str, Any]],
    customer: Optional[Dict[str, Any]],
    raw_item: str,
    brand_hint: Optional[str] = None,
) -> List[Dict[str, Any]]:
    from difflib import SequenceMatcher

    needle = f"{brand_hint or ''} {raw_item}".strip().lower()
    needle_tokens = set(re.findall(r"[^\W_]+", needle, flags=re.UNICODE))
    matches: List[Dict[str, Any]] = []
    preferred = (customer or {}).get("preferred_items", {})
    last_skus = {it.get("sku") for it in (customer or {}).get("last_order", {}).get("items", [])}
    past_sku_counts: Dict[str, int] = {}
    for po in (customer or {}).get("past_orders", []):
        for it in po.get("items", []):
            sku = it.get("sku")
            if sku:
                past_sku_counts[sku] = past_sku_counts.get(sku, 0) + 1

    inferred_categories = {
        cat for cat, words in SEMANTIC_CONCEPTS.items() if needle_tokens & words
    }

    for prod in catalog:
        aliases = [a.lower() for a in prod.get("aliases", [])] + [prod["name"].lower(), prod["sku"].lower()]
        score = 0
        if needle in aliases:
            score += 14
        elif any(a in needle or needle in a for a in aliases if len(a) > 2):
            score += 10

        best_ratio = max((SequenceMatcher(None, needle, a).ratio() for a in aliases), default=0.0)
        if best_ratio >= 0.58 or get_close_matches(needle, aliases, n=1, cutoff=0.55):
            score += round(6 * max(best_ratio, 0.75))

        prod_cat = (prod.get("category") or "").lower()
        if prod_cat and prod_cat in inferred_categories:
            score += 5

        if score > 0:
            history_bonus = 0
            for alias_key, pref_sku in preferred.items():
                if alias_key in needle and prod["sku"] == pref_sku:
                    history_bonus += 10
            if prod["sku"] in last_skus:
                history_bonus += 4
            history_bonus += min(past_sku_counts.get(prod["sku"], 0), 3) * 2
            matches.append({**prod, "_score": score + history_bonus, "_has_history": history_bonus > 0})

    matches.sort(key=lambda x: x["_score"], reverse=True)
    return matches


def compute_line_price(prod: Dict[str, Any], qty: float, unit: str) -> Dict[str, Any]:
    if prod["unit"] == "dozen" and unit == "piece":
        piece_rate = prod.get("piece_price") or round(prod["price"] / 12.0, 2)
        subtotal = round(qty * piece_rate, 2)
        return {"unit_price": piece_rate, "line_total": subtotal, "discount_applied": False}

    effective_qty = qty
    unit_price = float(prod["price"])
    discount_applied = False

    bulk_min = prod.get("bulk_min_qty")
    bulk_price = prod.get("bulk_price")
    if bulk_min is not None and bulk_price is not None and effective_qty >= float(bulk_min):
        unit_price = float(bulk_price)
        discount_applied = True

    return {
        "unit_price": unit_price,
        "line_total": round(effective_qty * unit_price, 2),
        "discount_applied": discount_applied,
    }


def _format_last_order_summary(items: List[Dict[str, Any]]) -> str:
    parts = []
    for item in items:
        qty_val = item.get("qty", 1)
        qty_str = f"{qty_val:g}" if isinstance(qty_val, (int, float)) else str(qty_val)
        parts.append(f"{qty_str} {item.get('unit', '')} {item.get('name', '')}".strip())
    return ", ".join(parts)


def _update_customer_memory(
    state: Dict[str, Any],
    phone: str,
    cust_summary: Dict[str, Any],
    order: Dict[str, Any],
    credit_delta: float,
) -> None:
    """Persist last order, past orders history, usual brands, and credit balance."""
    customers = state.setdefault("customers", {})
    cust = customers.get(phone)
    if cust is None:
        cust = {
            "name": cust_summary.get("name", phone),
            "type": cust_summary.get("type", "household"),
            "credit_limit": cust_summary.get("credit_limit", 5000),
            "credit_balance": 0.0,
            "last_order": None,
            "past_orders": [],
            "preferred_items": {},
        }
        customers[phone] = cust

    order_items_snapshot = [
        {
            "sku": l["sku"],
            "name": l["name"],
            "qty": l["qty"],
            "unit": l["unit"],
        }
        for l in order.get("lines", [])
    ]
    cust["last_order"] = {
        "order_id": order["order_id"],
        "days_ago": 0,
        "items": order_items_snapshot,
    }

    past = cust.setdefault("past_orders", [])
    existing_idx = next((i for i, p in enumerate(past) if p.get("order_id") == order["order_id"]), None)
    history_entry = {
        "order_id": order["order_id"],
        "created_at": order.get("created_at"),
        "total": order.get("total", 0),
        "items": order_items_snapshot,
    }
    if existing_idx is not None:
        past[existing_idx] = history_entry
    else:
        past.append(history_entry)

    cust["credit_balance"] = round(max(0.0, float(cust.get("credit_balance", 0)) + credit_delta), 2)

    prefs = cust.setdefault("preferred_items", {})
    for line in order.get("lines", []):
        if line.get("substitute_note"):
            continue
        raw_alias = (line.get("matched_alias") or "").strip().lower()
        if raw_alias:
            prefs[raw_alias] = line["sku"]


def _append_chat_history(
    state: Dict[str, Any],
    phone: str,
    role: str,
    text: str,
    status: Optional[str] = None,
    quick_replies: Optional[List[str]] = None,
    modality: str = "text",
) -> None:
    history = state.setdefault("chat_history", {}).setdefault(phone, [])
    history.append({
        "role": role,
        "text": text,
        "status": status,
        "quick_replies": quick_replies or [],
        "modality": modality,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    })
    if len(history) > 40:
        del history[:-40]


def adjust_stock_for_order(state: Dict[str, Any], order: Dict[str, Any], sign: int = -1) -> None:
    """Apply stock delta (-1 deduct, +1 restore) for all lines in an order."""
    for line in order.get("lines", []):
        for prod in state.get("catalog", []):
            if prod["sku"] == line["sku"]:
                qty_in_stock_units = (
                    line["qty"] / 12.0 if (prod["unit"] == "dozen" and line["unit"] == "piece") else line["qty"]
                )
                prod["stock"] = max(0.0, round(float(prod["stock"]) + sign * float(qty_in_stock_units), 3))


def _sync_ledger_entry(state: Dict[str, Any], order: Dict[str, Any]) -> None:
    for row in state.get("ledger", []):
        if row.get("order_id") == order["order_id"]:
            row["amount"] = order["total"]
            row["status"] = order["status"]
            return
    state.setdefault("ledger", []).append({
        "order_id": order["order_id"],
        "customer": order.get("customer_name", order["phone"]),
        "phone": order["phone"],
        "amount": order["total"],
        "status": order["status"],
        "timestamp": order.get("created_at"),
    })


def apply_order_edit(
    state: Dict[str, Any],
    target_order: Dict[str, Any],
    edit_info: Dict[str, Any],
    phone: str,
    cust_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Update affected order lines, delivery schedule, invoice total, stock (if deducted), and ledger."""
    was_stock_deducted = bool(target_order.get("stock_deducted"))
    if was_stock_deducted:
        adjust_stock_for_order(state, target_order, sign=+1)

    removed = [r.lower() for r in (edit_info.get("remove_items") or [])]
    removed_names: List[str] = []
    updated_lines: List[Dict[str, Any]] = []
    changed_skus = set()

    for line in target_order["lines"]:
        if any(r in line["name"].lower() or r in line["sku"].lower() for r in removed):
            removed_names.append(line["name"])
            continue
        new_qty = line["qty"]
        for sq in (edit_info.get("set_quantities") or []):
            item_name = (sq.get("item") or "").lower()
            if item_name and (item_name in line["name"].lower() or item_name in line["sku"].lower()):
                new_qty, _ = normalize_quantity_and_unit(sq.get("quantity"), sq.get("unit"), sq.get("raw_phrase") or "")
                changed_skus.add(line["sku"])
        prod = next((p for p in state["catalog"] if p["sku"] == line["sku"]), None)
        if prod:
            pricing = compute_line_price(prod, new_qty, line["unit"])
            updated_lines.append({**line, "qty": new_qty, **pricing, "changed": line["sku"] in changed_skus})
        else:
            updated_lines.append(line)

    delivery_shift = edit_info.get("delivery_shift")
    if delivery_shift:
        target_order["delivery_schedule"] = str(delivery_shift).strip()

    old_total = float(target_order.get("total", 0))
    new_total = round(sum(l["line_total"] for l in updated_lines), 2)
    target_order["version"] = target_order.get("version", 1) + 1
    target_order["lines"] = updated_lines
    target_order["removed_items"] = removed_names
    target_order["total"] = new_total

    if was_stock_deducted:
        adjust_stock_for_order(state, target_order, sign=-1)

    line_parts = [
        f"{'[UPDATED] ' if l.get('changed') else ''}{l['qty']:g} {l['unit']} {l['name']} (Rs {l['line_total']})"
        for l in updated_lines
    ]
    if removed_names:
        line_parts.append(f"[REMOVED: {', '.join(removed_names)}]")
    if target_order.get("delivery_schedule"):
        line_parts.append(f"[DELIVERY: {target_order['delivery_schedule']}]")

    target_order["whatsapp_summary"] = (
        f"Updated Order #{target_order['order_id']} (v{target_order['version']}): "
        + ", ".join(line_parts)
        + f" | Total: Rs {target_order['total']}"
    )
    _sync_ledger_entry(state, target_order)
    _update_customer_memory(state, phone, cust_summary, target_order, credit_delta=new_total - old_total)
    return target_order


def finalize_new_order(
    state: Dict[str, Any],
    phone: str,
    cust_summary: Dict[str, Any],
    lines: List[Dict[str, Any]],
    total: float,
    input_modality: str = "text",
    detected_language: Optional[str] = None,
) -> Dict[str, Any]:
    state["order_counter"] += 1
    order_id = f"ORD-{state['order_counter']}"
    sub_notes = [l["substitute_note"] for l in lines if l.get("substitute_note")]
    order_status = "needs clarification" if sub_notes else "new"

    order = {
        "order_id": order_id,
        "phone": phone,
        "customer_name": cust_summary.get("name", phone),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": order_status,
        "version": 1,
        "input_modality": input_modality,
        "detected_language": detected_language,
        "delivery_schedule": "standard",
        "stock_deducted": False,
        "lines": lines,
        "total": total,
        "question": sub_notes[0] if sub_notes else None,
        "whatsapp_summary": (
            f"Order #{order_id} ({cust_summary.get('name', phone)}): "
            + ", ".join(f"{l['qty']:g} {l['unit']} {l['name']} = Rs {l['line_total']}" for l in lines)
            + f" | Total: Rs {total}"
        ),
    }
    state["orders"].append(order)
    _sync_ledger_entry(state, order)
    _update_customer_memory(state, phone, cust_summary, order, credit_delta=total)
    return order


def _detect_unit_conflict(
    prod: Dict[str, Any],
    entry_unit: Optional[str],
    item_hint: str,
    clean_text: str,
) -> bool:
    """Detect conflicting or ambiguous piece-vs-dozen unit specifications."""
    hint = (item_hint or clean_text or "").lower()
    has_dozen = bool(re.search(r"\b(dozen|darjan)\b", hint))
    has_piece = bool(re.search(r"\b(piece|pieces|pcs|pc|adad|adady)\b", hint))
    if has_dozen and has_piece:
        return True
    if "vs" in clean_text.lower() and has_dozen:
        return True
    if prod.get("unit") == "dozen":
        raw_u = (entry_unit or "").strip().lower()
        if raw_u in ("", "unit") and not has_dozen and not has_piece:
            return True
    return False


def _build_order_lines(
    state: Dict[str, Any],
    customer: Optional[Dict[str, Any]],
    cust_summary: Dict[str, Any],
    phone: str,
    clean_text: str,
    raw_items: List[Dict[str, Any]],
    pipeline_meta: Dict[str, Any],
) -> tuple[Optional[List[Dict[str, Any]]], Optional[Dict[str, Any]]]:
    """Normalize units, apply guardrails, match catalog, check stock, and compute line pricing."""
    last_items = (customer or {}).get("last_order", {}).get("items", [])
    lines: List[Dict[str, Any]] = []
    pending_store = state.setdefault("pending_clarifications", {})

    for idx, entry in enumerate(raw_items):
        item_hint = entry.get("raw_phrase") or ""
        entry_qty = entry.get("quantity")
        entry_unit = entry.get("unit")
        entry_brand = entry.get("brand")
        item_label = entry.get("item") or ""

        if entry.get("use_last_brand") and last_items:
            hist_matches = match_catalog_item(state["catalog"], customer, item_label, entry_brand)
            hist_skus = {m["sku"] for m in hist_matches}
            matched_hist = next((h for h in last_items if h.get("sku") in hist_skus), None)
            if matched_hist:
                entry_brand = matched_hist["name"]
                if entry_qty is None:
                    entry_qty = matched_hist["qty"]
                if not entry_unit:
                    entry_unit = matched_hist["unit"]

        qty, unit = normalize_quantity_and_unit(entry_qty, entry_unit, item_hint)

        # Quantity sanity guardrail for household customers
        if not entry.get("sanity_confirmed") and cust_summary.get("type") == "household" and unit == "kg" and qty >= 100:
            suggested_qty = round(qty / 100.0, 2) if (qty / 100.0) >= 1 else 5.0
            if float(suggested_qty).is_integer():
                suggested_qty = int(suggested_qty)
            flagged = {
                "id": f"QTY-{len(state['flagged_messages']) + 1}",
                "status": "QUANTITY_SANITY",
                "sender": phone,
                "text": clean_text,
                "reason": f"Unrealistic household quantity ({qty:g} kg {item_label}). Ask: did you mean {suggested_qty} kg?",
            }
            state["flagged_messages"].append(flagged)
            pending_store[phone] = {
                "type": "quantity_sanity",
                "item_idx": idx,
                "suggested_qty": suggested_qty,
                "draft_items": raw_items,
                "modality": pipeline_meta.get("modality", "text"),
                "detected_language": (pipeline_meta.get("structured_extraction") or {}).get("detected_language"),
            }
            save_json(STATE_PATH, state)
            return None, {
                "status": "needs_clarification",
                "question": f"That is {qty:g} kg {item_label}—did you mean {suggested_qty} kg?",
                "quick_replies": [f"Yes, {suggested_qty} kg", f"Keep {qty:g} kg"],
                "flagged": flagged,
                "pipeline": pipeline_meta,
            }

        if entry.get("approved_sku"):
            candidates = [p for p in state["catalog"] if p["sku"] == entry["approved_sku"]]
        else:
            candidates = match_catalog_item(state["catalog"], customer, item_label, entry_brand)

        if not candidates:
            return None, {
                "status": "needs_clarification",
                "question": f"Which item did you mean for '{item_label}'?",
                "pipeline": pipeline_meta,
            }

        chosen = candidates[0]

        # Ask only when variant choice changes price and customer has no brand/history preference
        if not entry.get("approved_sku") and not entry_brand and not chosen.get("_has_history"):
            tied = [
                c for c in candidates
                if c["_score"] == candidates[0]["_score"]
            ]
            distinct_prices = {c["price"] for c in tied}
            if len(tied) > 1 and len(distinct_prices) > 1:
                opts_text = ", ".join(f"{c['name']} is Rs {c['price']:g}" for c in tied)
                pending_store[phone] = {
                    "type": "variant_choice",
                    "item_idx": idx,
                    "options": [{"sku": c["sku"], "name": c["name"], "price": c["price"]} for c in tied],
                    "draft_items": raw_items,
                    "modality": pipeline_meta.get("modality", "text"),
                    "detected_language": (pipeline_meta.get("structured_extraction") or {}).get("detected_language"),
                }
                save_json(STATE_PATH, state)
                return None, {
                    "status": "needs_clarification",
                    "question": f"For {item_label}, {opts_text}—which one do you prefer?",
                    "quick_replies": [c["name"] for c in tied],
                    "pipeline": pipeline_meta,
                }

        # Unit conflict check (e.g. "2 anday" vs "2 dozen anday")
        if not entry.get("unit_confirmed") and _detect_unit_conflict(chosen, entry_unit, item_hint, clean_text):
            piece_rate = chosen.get("piece_price") or round(chosen["price"] / 12.0, 2)
            base_n = qty / 12.0 if unit == "piece" and "dozen" in (entry_unit or "").lower() else qty
            base_n = max(1, round(base_n))
            flagged = {
                "id": f"UNIT-{len(state['flagged_messages']) + 1}",
                "status": "UNIT_CONFLICT",
                "sender": phone,
                "text": clean_text,
                "reason": f"Ambiguous or conflicting unit for {chosen['name']} ({base_n} pieces vs {base_n} dozen).",
            }
            state["flagged_messages"].append(flagged)
            pending_store[phone] = {
                "type": "unit_conflict",
                "item_idx": idx,
                "base_qty": base_n,
                "draft_items": raw_items,
                "modality": pipeline_meta.get("modality", "text"),
                "detected_language": (pipeline_meta.get("structured_extraction") or {}).get("detected_language"),
            }
            save_json(STATE_PATH, state)
            return None, {
                "status": "needs_clarification",
                "question": (
                    f"Unit conflict for {chosen['name']}: did you mean {base_n} pieces (Rs {base_n * piece_rate:g}) "
                    f"or {base_n} dozen ({base_n * 12} pieces, Rs {base_n * chosen['price']:g})?"
                ),
                "quick_replies": [f"{base_n} pieces", f"{base_n} dozen"],
                "flagged": flagged,
                "pipeline": pipeline_meta,
            }

        # Live stock check: out of stock -> ask before substituting (Core Rule: never guess on money)
        substitute_note = entry.get("substitute_note")
        if chosen["stock"] <= 0:
            chosen_cat = chosen.get("category")
            alt = next(
                (
                    p for p in state["catalog"]
                    if p["sku"] != chosen["sku"]
                    and p["unit"] == chosen["unit"]
                    and p["stock"] > 0
                    and (not chosen_cat or p.get("category") == chosen_cat)
                ),
                None,
            )
            if alt:
                diff = round(chosen["price"] - alt["price"], 2)
                direction = "cheaper" if diff > 0 else "more expensive"
                question = f"{chosen['name']} is out of stock. {alt['name']} is Rs {abs(diff):g} {direction}—OK?"
                pending_store[phone] = {
                    "type": "substitute_offer",
                    "item_idx": idx,
                    "original_name": chosen["name"],
                    "alt_sku": alt["sku"],
                    "alt_name": alt["name"],
                    "substitute_note": question,
                    "draft_items": raw_items,
                    "modality": pipeline_meta.get("modality", "text"),
                    "detected_language": (pipeline_meta.get("structured_extraction") or {}).get("detected_language"),
                }
                save_json(STATE_PATH, state)
                return None, {
                    "status": "needs_clarification",
                    "question": question,
                    "quick_replies": ["OK", "No, skip it"],
                    "pipeline": pipeline_meta,
                }
            return None, {
                "status": "needs_clarification",
                "question": f"{chosen['name']} is currently out of stock. Would you like another item instead?",
                "pipeline": pipeline_meta,
            }

        # Live stock check: partial stock shortage
        req_stock_units = qty / 12.0 if (chosen["unit"] == "dozen" and unit == "piece") else qty
        if not entry.get("partial_stock_confirmed") and req_stock_units > float(chosen["stock"]):
            avail = float(chosen["stock"])
            avail_qty = round(avail * 12.0, 2) if (chosen["unit"] == "dozen" and unit == "piece") else avail
            avail_label = f"{avail_qty:g} {unit}"
            pending_store[phone] = {
                "type": "partial_stock",
                "item_idx": idx,
                "avail_qty": avail_qty,
                "avail_unit": unit,
                "draft_items": raw_items,
                "modality": pipeline_meta.get("modality", "text"),
                "detected_language": (pipeline_meta.get("structured_extraction") or {}).get("detected_language"),
            }
            save_json(STATE_PATH, state)
            return None, {
                "status": "needs_clarification",
                "question": f"Only {avail_label} of {chosen['name']} is in stock. Send {avail_label} instead?",
                "quick_replies": [f"Yes, {avail_label}", "No, skip it"],
                "pipeline": pipeline_meta,
            }

        pricing = compute_line_price(chosen, qty, unit)
        lines.append({
            "sku": chosen["sku"],
            "name": chosen["name"],
            "qty": qty,
            "unit": unit,
            "matched_alias": item_label.lower().strip(),
            "confidence": entry.get("confidence", 0.9),
            "substitute_note": substitute_note,
            **pricing,
        })

    return lines, None


def _resolve_pending_clarification(
    state: Dict[str, Any],
    phone: str,
    clean_text: str,
    lower_text: str,
) -> tuple[Optional[List[Dict[str, Any]]], Optional[str], Optional[Dict[str, Any]]]:
    """Resolve one pending clarification turn. Returns (draft_items, early_question, updated_meta)."""
    pending_store = state.setdefault("pending_clarifications", {})
    pending = pending_store.get(phone)
    if not pending:
        return None, None, None

    reply_clean = re.sub(r"[^\w\s]", "", lower_text).strip()
    ptype = pending["type"]

    if ptype == "repeat_order":
        pending_store.pop(phone, None)
        if reply_clean in AFFIRMATIVE_REPLIES:
            items = [
                {
                    "item": hist["name"],
                    "quantity": hist["qty"],
                    "unit": hist["unit"],
                    "brand": hist["name"],
                    "confidence": 0.99,
                    "raw_phrase": "confirmed repeat order",
                }
                for hist in pending["items"]
            ]
            return items, None, {"detected_language": pending.get("detected_language")}
        if reply_clean in NEGATIVE_REPLIES:
            return None, "Okay! What would you like to order instead?", None
        return None, None, None

    draft_items = list(pending.get("draft_items") or [])
    idx = pending.get("item_idx", 0)
    if idx >= len(draft_items):
        pending_store.pop(phone, None)
        return None, None, None

    target = dict(draft_items[idx])

    if ptype == "variant_choice":
        options = pending.get("options") or []
        chosen_opt = next(
            (o for o in options if o["sku"].lower() in lower_text or any(w in o["name"].lower() for w in re.findall(r"[a-z0-9']+", lower_text) if len(w) > 2)),
            None,
        )
        if chosen_opt:
            pending_store.pop(phone, None)
            target["approved_sku"] = chosen_opt["sku"]
            target["brand"] = chosen_opt["name"]
            draft_items[idx] = target
            return draft_items, None, {"detected_language": pending.get("detected_language")}
        pending_store.pop(phone, None)
        return None, None, None

    if ptype == "substitute_offer":
        pending_store.pop(phone, None)
        if reply_clean in AFFIRMATIVE_REPLIES or (
            pending.get("alt_name") and pending["alt_name"].lower().split()[0] in lower_text
        ):
            target["approved_sku"] = pending["alt_sku"]
            target["brand"] = pending["alt_name"]
            target["substitute_note"] = f"Substituted {pending['original_name']} -> {pending['alt_name']}"
            draft_items[idx] = target
            return draft_items, None, {"detected_language": pending.get("detected_language")}
        if reply_clean in NEGATIVE_REPLIES or "skip" in lower_text:
            draft_items.pop(idx)
            if not draft_items:
                return None, "Okay, skipped! Would you like anything else?", None
            return draft_items, None, {"detected_language": pending.get("detected_language")}
        return None, None, None

    if ptype == "partial_stock":
        pending_store.pop(phone, None)
        if reply_clean in AFFIRMATIVE_REPLIES or "yes" in lower_text:
            target["quantity"] = pending["avail_qty"]
            target["unit"] = pending["avail_unit"]
            target["partial_stock_confirmed"] = True
            draft_items[idx] = target
            return draft_items, None, {"detected_language": pending.get("detected_language")}
        if reply_clean in NEGATIVE_REPLIES or "skip" in lower_text:
            draft_items.pop(idx)
            if not draft_items:
                return None, "Okay, skipped! What else can I help you with?", None
            return draft_items, None, {"detected_language": pending.get("detected_language")}
        return None, None, None

    if ptype == "quantity_sanity":
        pending_store.pop(phone, None)
        num_match = re.search(r"\b(\d+(?:\.\d+)?)\b", lower_text)
        if "keep" in lower_text:
            target["sanity_confirmed"] = True
            draft_items[idx] = target
            return draft_items, None, {"detected_language": pending.get("detected_language")}
        if reply_clean in AFFIRMATIVE_REPLIES or "yes" in lower_text:
            target["quantity"] = pending["suggested_qty"]
            target["sanity_confirmed"] = True
            draft_items[idx] = target
            return draft_items, None, {"detected_language": pending.get("detected_language")}
        if num_match:
            target["quantity"] = float(num_match.group(1))
            target["sanity_confirmed"] = True
            draft_items[idx] = target
            return draft_items, None, {"detected_language": pending.get("detected_language")}
        return None, None, None

    if ptype == "unit_conflict":
        pending_store.pop(phone, None)
        num_match = re.search(r"\b(\d+(?:\.\d+)?)\b", lower_text)
        if num_match:
            target["quantity"] = float(num_match.group(1))
        else:
            target["quantity"] = pending.get("base_qty", 1)
        if re.search(r"\b(dozen|darjan)\b", lower_text):
            target["unit"] = "dozen"
            target["raw_phrase"] = f"{target['quantity']} dozen"
            target["unit_confirmed"] = True
            draft_items[idx] = target
            return draft_items, None, {"detected_language": pending.get("detected_language")}
        if re.search(r"\b(piece|pieces|pcs|pc|adad)\b", lower_text):
            target["unit"] = "piece"
            target["raw_phrase"] = f"{target['quantity']} piece"
            target["unit_confirmed"] = True
            draft_items[idx] = target
            return draft_items, None, {"detected_language": pending.get("detected_language")}
        return None, None, None

    pending_store.pop(phone, None)
    return None, None, None


def _route_owner_issue(
    state: Dict[str, Any],
    phone: str,
    clean_text: str,
    issue_type: str,
    flag_status: str,
    flag_id_prefix: str,
    decision_question: str,
    flag_reason: str,
    pipeline_meta: Dict[str, Any],
) -> Dict[str, Any]:
    decision = {
        "id": f"DEC-{len(state['decisions_queue']) + 1}",
        "type": issue_type,
        "sender": phone,
        "message": clean_text,
        "question": decision_question,
    }
    state["decisions_queue"].append(decision)
    flagged = {
        "id": f"{flag_id_prefix}-{len(state['flagged_messages']) + 1}",
        "status": flag_status,
        "sender": phone,
        "text": clean_text,
        "reason": flag_reason,
    }
    state["flagged_messages"].append(flagged)
    save_json(STATE_PATH, state)
    return {
        "status": "needs_owner_decision",
        "decision": decision,
        "flagged": flagged,
        "question": "I've forwarded your message to the store owner—they will respond shortly.",
        "pipeline": pipeline_meta,
    }


def _format_bot_chat_text(res: Dict[str, Any]) -> str:
    if res.get("question"):
        return str(res["question"])
    if res.get("order") and res["order"].get("whatsapp_summary"):
        return str(res["order"]["whatsapp_summary"])
    if res.get("flagged") and res["flagged"].get("reason"):
        return f"[{res['flagged'].get('status')}] {res['flagged']['reason']}"
    if res.get("decision") and res["decision"].get("question"):
        return f"Sent to owner for review: {res['decision']['question']}"
    return json.dumps(res)


def _preferred_reply_language(lang_info: Dict[str, Any]) -> str:
    languages = lang_info.get("languages", [])
    for language in ("pashto", "urdu", "roman_urdu", "english"):
        if language in languages:
            return language
    return "english"


def _localize_bot_reply(
    state: Dict[str, Any],
    reply: str,
    quick_replies: Optional[List[str]],
    language: str,
    is_update: bool = False,
) -> tuple[str, Optional[List[str]]]:
    language_names = {
        "pashto": "Pashto in Arabic-based Pashto script",
        "urdu": "Urdu in Urdu script",
        "roman_urdu": "Roman Urdu written in Latin letters",
    }
    target = language_names.get(language)
    if not target:
        return reply, quick_replies

    source = {"reply": reply, "quick_replies": quick_replies or []}
    for model_name in (PRIMARY_MODEL, FALLBACK_MODEL):
        try:
            client = _get_groq_client()
            resp = client.chat.completions.create(
                model=model_name,
                temperature=0.1,
                response_format={"type": "json_object"},
                max_tokens=350,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"Translate the customer-facing reply and quick replies into {target}. "
                            "Return only JSON with keys reply (string) and quick_replies (array of strings). "
                            "Keep product and brand names, SKU codes, quantities, currency, and every number exactly unchanged. "
                            "Do not add facts or change the meaning. Use natural, concise language."
                        ),
                    },
                    {"role": "user", "content": json.dumps(source, ensure_ascii=False)},
                ],
            )
            content = resp.choices[0].message.content or "{}"
            parsed = json.loads(content)
            localized_reply = str(parsed.get("reply") or "").strip()
            if not localized_reply:
                continue
            localized_quick = parsed.get("quick_replies")
            if not isinstance(localized_quick, list) or len(localized_quick) != len(source["quick_replies"]):
                localized_quick = source["quick_replies"]
            localized_quick = [str(item) for item in localized_quick]
            _record_trace(
                state,
                model_name,
                "reply_localization",
                json.dumps(source, ensure_ascii=False),
                content,
                resp.usage,
                is_update=is_update,
            )
            return localized_reply, localized_quick
        except Exception:
            continue
    return reply, quick_replies


def process_incoming_message(
    state: Dict[str, Any],
    phone: str,
    raw_text: str,
    is_update: bool = False,
    now_ts: Optional[float] = None,
    input_modality: str = "text",
) -> Dict[str, Any]:
    now_ts = now_ts or time.time()
    phone_check = normalize_and_validate_phone(phone)
    if not phone_check["valid"]:
        return {
            "status": "invalid_phone",
            "question": phone_check["reason"],
            "pipeline": {"modality": input_modality, "language_detection": detect_language(raw_text or "")},
        }
    phone = phone_check["normalized"]
    clean_text = (raw_text or "").strip()
    if clean_text:
        _append_chat_history(state, phone, "user", clean_text, modality=input_modality)

    res = _process_message_core(
        state=state,
        phone=phone,
        clean_text=clean_text,
        is_update=is_update,
        now_ts=now_ts,
        input_modality=input_modality,
    )

    pipeline_info = res.get("pipeline") or {}
    lang_info = pipeline_info.get("language_detection") or detect_language(clean_text)
    extraction = pipeline_info.get("structured_extraction") or {}
    extracted_language = extraction.get("detected_language")
    explicit_input_language = next(
        (lang for lang in ("pashto", "urdu", "roman_urdu", "english") if lang in lang_info.get("languages", [])),
        None,
    )
    if extracted_language == "pashto":
        reply_language = "pashto"
    elif explicit_input_language:
        reply_language = explicit_input_language
    elif extracted_language in {"pashto", "urdu", "roman_urdu", "english"}:
        reply_language = extracted_language
    else:
        reply_language = _preferred_reply_language(lang_info)
    reply_text, localized_quick_replies = _localize_bot_reply(
        state,
        _format_bot_chat_text(res),
        res.get("quick_replies"),
        reply_language,
        is_update=is_update,
    )
    if localized_quick_replies is not None:
        res["quick_replies"] = localized_quick_replies

    steps_taken = [f"ingest:{input_modality}", f"lang:{(pipeline_info.get('language_detection') or {}).get('primary', 'unknown')}"]
    steps_taken.append(f"reply:{reply_language}")
    if pipeline_info.get("structured_extraction"):
        steps_taken.append("structured_json_extraction")
    steps_taken.append(f"outcome:{res.get('status', 'unknown')}")

    flags: List[str] = []
    if res.get("flagged") and res["flagged"].get("status"):
        flags.append(res["flagged"]["status"])
    if res.get("decision") and res["decision"].get("type"):
        flags.append(res["decision"]["type"])

    _record_trace(
        state,
        model="deterministic-pipeline",
        area="pipeline_audit",
        input_preview=clean_text,
        output_preview=reply_text,
        usage=None,
        is_update=is_update,
        pipeline_steps=steps_taken,
        extracted_json=pipeline_info.get("structured_extraction"),
        risk_flags=flags,
    )

    _append_chat_history(
        state,
        phone,
        "bot",
        reply_text,
        status=res.get("status"),
        quick_replies=res.get("quick_replies"),
        modality=input_modality,
    )
    save_json(STATE_PATH, state)
    return res


def _process_message_core(
    state: Dict[str, Any],
    phone: str,
    clean_text: str,
    is_update: bool,
    now_ts: float,
    input_modality: str,
) -> Dict[str, Any]:
    lower_text = clean_text.lower()
    lang_info = detect_language(clean_text)
    pipeline_meta: Dict[str, Any] = {
        "modality": input_modality,
        "raw_text": clean_text,
        "language_detection": lang_info,
        "structured_extraction": None,
    }

    if not clean_text:
        return {
            "status": "needs_clarification",
            "question": "Could not read any text from your input. Please send a clear message, voice note, or shopping list photo.",
            "pipeline": pipeline_meta,
        }

    # 1. Duplicate check within 120 seconds (skip when replying to an active clarification)
    has_pending = bool(state.get("pending_clarifications", {}).get(phone))
    if not has_pending:
        fingerprint = f"{phone}::{re.sub(r'\s+', ' ', lower_text)}"
        state["recent_fingerprints"] = [
            fp for fp in state["recent_fingerprints"] if now_ts - fp["ts"] <= 120
        ]
        for fp in state["recent_fingerprints"]:
            if fp["key"] == fingerprint:
                flagged = {
                    "id": f"DUP-{len(state['flagged_messages']) + 1}",
                    "status": "DUPLICATE",
                    "sender": phone,
                    "text": clean_text,
                    "reason": "Same order sent within 2 minutes (120s window).",
                }
                state["flagged_messages"].append(flagged)
                save_json(STATE_PATH, state)
                return {
                    "status": "flagged",
                    "flagged": flagged,
                    "question": "Duplicate order detected within 2 minutes—skipped to avoid double billing.",
                    "pipeline": pipeline_meta,
                }
        state["recent_fingerprints"].append({"key": fingerprint, "ts": now_ts})

    # 2. Price dispute & Complaint / out-of-scope checks
    if any(kw in lower_text for kw in PRICE_DISPUTE_KEYWORDS):
        return _route_owner_issue(
            state, phone, clean_text,
            issue_type="price_dispute",
            flag_status="PRICE_DISPUTE",
            flag_id_prefix="PRC",
            decision_question="Customer raised a price/bill dispute—review and adjust invoice?",
            flag_reason="Price dispute routed to owner queue.",
            pipeline_meta=pipeline_meta,
        )

    if any(kw in lower_text for kw in COMPLAINT_KEYWORDS):
        return _route_owner_issue(
            state, phone, clean_text,
            issue_type="complaint_or_out_of_scope",
            flag_status="OUT_OF_SCOPE",
            flag_id_prefix="OOS",
            decision_question="Route complaint/request to owner for resolution?",
            flag_reason="Routed to owner queue (complaint or non-order request).",
            pipeline_meta=pipeline_meta,
        )

    customer = state["customers"].get(phone)
    is_new_customer = customer is None
    cust_summary = customer or {"name": "New Customer", "type": "household", "credit_limit": 0, "credit_balance": 0}

    # 3. Resolve single-question pending clarification if active
    raw_items, early_question, resolved_meta = _resolve_pending_clarification(state, phone, clean_text, lower_text)
    if early_question is not None:
        return {"status": "needs_clarification", "question": early_question, "pipeline": pipeline_meta}
    if raw_items is not None:
        pipeline_meta["structured_extraction"] = {
            "detected_language": (resolved_meta or {}).get("detected_language") or lang_info["primary"],
            "languages_detected": lang_info["languages"],
            "intent": "new_order",
            "resumed_clarification": True,
            "items": raw_items,
        }

    if raw_items is None:
        extracted = call_text_llm(
            state,
            area="extraction",
            prompt=(
                f"Modality: {input_modality} | Detected Language: {lang_info['primary']} ({', '.join(lang_info['languages']) or 'unknown'}) | "
                f"Phone: {phone} | Customer: {json.dumps(cust_summary)} | Message: {clean_text}"
            ),
            is_update=is_update,
            lang_info=lang_info,
        )
        if not extracted.get("items") and any(p in lower_text for p in REPEAT_ORDER_PHRASES):
            extracted["same_as_last"] = True
        pipeline_meta["structured_extraction"] = extracted

        if extracted.get("intent") == "complaint_or_other":
            return _route_owner_issue(
                state, phone, clean_text,
                issue_type="complaint_or_out_of_scope",
                flag_status="OUT_OF_SCOPE",
                flag_id_prefix="OOS",
                decision_question="Route non-order question/complaint to owner?",
                flag_reason="LLM classified as complaint or out-of-scope question.",
                pipeline_meta=pipeline_meta,
            )

        # 4. Post-confirmation edit handling
        if extracted.get("intent") == "edit_order" and state["orders"]:
            target_order = next((o for o in reversed(state["orders"]) if o["phone"] == phone), state["orders"][-1])
            edit_info = extracted.get("edit_action") or {}
            if target_order["status"] == "packed":
                alert = {
                    "id": f"DEC-{len(state['decisions_queue']) + 1}",
                    "type": "packed_order_edit_blocked",
                    "sender": phone,
                    "order_id": target_order["order_id"],
                    "message": clean_text,
                    "pending_edit": edit_info,
                    "question": f"Order {target_order['order_id']} is already PACKED. Approve manual re-pack or keep packed?",
                }
                state["decisions_queue"].append(alert)
                save_json(STATE_PATH, state)
                return {
                    "status": "packed_edit_alert",
                    "order": target_order,
                    "decision": alert,
                    "question": f"Order {target_order['order_id']} is already packed—I've alerted the owner to approve this change.",
                    "pipeline": pipeline_meta,
                }

            apply_order_edit(state, target_order, edit_info, phone, cust_summary)
            save_json(STATE_PATH, state)
            return {"status": "order_updated_v2", "order": target_order, "pipeline": pipeline_meta}

        # 5. Handle whole-order "same as last time" / "the usual" with explicit confirmation
        raw_items = list(extracted.get("items") or [])
        last_items = (customer or {}).get("last_order", {}).get("items", [])

        if extracted.get("same_as_last") and not raw_items:
            if not last_items:
                return {
                    "status": "needs_clarification",
                    "question": "I don't have a previous order on file for you yet. What items would you like to order?",
                    "pipeline": pipeline_meta,
                }
            state.setdefault("pending_clarifications", {})[phone] = {
                "type": "repeat_order",
                "items": last_items,
                "detected_language": extracted.get("detected_language"),
            }
            save_json(STATE_PATH, state)
            summary = _format_last_order_summary(last_items)
            return {
                "status": "needs_confirmation",
                "question": f"Last time: {summary}. Same?",
                "quick_replies": ["Yes, same", "No"],
                "last_order_items": last_items,
                "pipeline": pipeline_meta,
            }

        if extracted.get("same_as_last") and last_items:
            for hist in last_items:
                raw_items.append({
                    "item": hist["name"],
                    "quantity": hist["qty"],
                    "unit": hist["unit"],
                    "brand": hist["name"],
                    "confidence": 0.99,
                    "raw_phrase": "same as last time",
                })

    lines, early_resp = _build_order_lines(
        state, customer, cust_summary, phone, clean_text, raw_items, pipeline_meta
    )
    if early_resp is not None:
        return early_resp

    if not lines:
        return {
            "status": "needs_clarification",
            "question": "Could you please repeat the grocery items and quantities clearly in Urdu, Roman Urdu, or English?",
            "pipeline": pipeline_meta,
        }

    total = round(sum(l["line_total"] for l in lines), 2)
    detected_lang = (pipeline_meta.get("structured_extraction") or {}).get("detected_language")

    # 6. Fraud / New-number high-credit & Existing-customer credit-limit checks
    if is_new_customer and total >= 10000:
        decision = {
            "id": f"DEC-{len(state['decisions_queue']) + 1}",
            "type": "new_number_high_credit",
            "sender": phone,
            "amount": total,
            "message": clean_text,
            "held_order": {
                "phone": phone,
                "cust_summary": cust_summary,
                "lines": lines,
                "total": total,
                "input_modality": input_modality,
                "detected_language": detected_lang,
            },
            "question": f"New number requesting Rs {total:g} order—approve or hold?",
        }
        state["decisions_queue"].append(decision)
        save_json(STATE_PATH, state)
        return {
            "status": "needs_owner_decision",
            "decision": decision,
            "total": total,
            "question": f"Your Rs {total:g} order is pending owner approval for a new number.",
            "pipeline": pipeline_meta,
        }

    credit_limit = float(cust_summary.get("credit_limit") or 0)
    credit_balance = float(cust_summary.get("credit_balance") or 0)
    if not is_new_customer and credit_limit > 0 and (credit_balance + total) > credit_limit:
        projected = round(credit_balance + total, 2)
        decision = {
            "id": f"DEC-{len(state['decisions_queue']) + 1}",
            "type": "credit_limit_exceeded",
            "sender": phone,
            "amount": total,
            "message": clean_text,
            "held_order": {
                "phone": phone,
                "cust_summary": cust_summary,
                "lines": lines,
                "total": total,
                "input_modality": input_modality,
                "detected_language": detected_lang,
            },
            "question": (
                f"{cust_summary.get('name', phone)} credit will reach Rs {projected:g} "
                f"(limit Rs {credit_limit:g})—approve or hold?"
            ),
        }
        state["decisions_queue"].append(decision)
        save_json(STATE_PATH, state)
        return {
            "status": "needs_owner_decision",
            "decision": decision,
            "total": total,
            "question": f"Order (Rs {total:g}) exceeds your credit limit (Rs {credit_limit:g})—sent to owner for approval.",
            "pipeline": pipeline_meta,
        }

    order = finalize_new_order(
        state=state,
        phone=phone,
        cust_summary=cust_summary,
        lines=lines,
        total=total,
        input_modality=input_modality,
        detected_language=detected_lang,
    )
    save_json(STATE_PATH, state)
    return {"status": order["status"], "order": order, "pipeline": pipeline_meta}
