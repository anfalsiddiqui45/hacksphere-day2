# HackSphere · Kiryana & Wholesale Ops Command Center

An AI-assisted WhatsApp ordering, inventory, billing, and owner-control system built for local **kiryana (grocery) & wholesale stores**. Customers can place and edit orders via **Pashto, Urdu, Roman Urdu, and English text or voice notes**, plus handwritten shopping list photos. The bot replies in the customer's detected language while deterministic backend logic handles pricing, bulk discounts, live stock, credit limits, and risk guardrails.

---

## 1. Problem & Solution (Slide Summary)

### The Problem
- Local kiryana and wholesale shops receive messy, unstructured orders on WhatsApp in **Pashto, Urdu, Roman Urdu, and English**, often as **voice notes** or **handwritten paper lists**.
- Local units (`dedh`, `paao`, `darjan`), ambiguous variants (`chawal` = Basmati vs. Sella vs. Broken), out-of-stock substitutes, post-order edits, and credit limits cause manual billing mistakes and revenue loss.

### Our Solution
- **Models for Language, Code for Math:** LLMs/STT/Vision extract structured intent from messy multi-modal inputs, while **deterministic Python code** computes all quantities, unit conversions, bulk discounts, stock updates, credit balances, and invoices.
- **Core Rule:** *Ask one clear question at a time and never guess on money-affecting details.*
- **Dual-Workspace UI:** Launches with a **Role Selection Gate** separating the **Customer (User) Chatbot** from the **Store Owner (Admin) Command Center**.

---

## 2. System Architecture & Pipeline

```mermaid
flowchart LR
    A["Multi-Input<br/>Text / Voice / Photo"] --> B["Whisper STT / Vision OCR"]
    B --> C["Language Detection<br/>(Pashto / Urdu / Roman Urdu / English / Mixed)"]
    C --> D["Early Risk Guardrails<br/>(120s Duplicate, Price Dispute, Complaint)"]
    D --> E["Groq LLM Extraction<br/>Structured JSON (item, qty, unit, brand, confidence)"]
    E --> F["Deterministic Engine<br/>Fuzzy + Semantic Match, Unit Norm, Stock & Credit"]
    F --> G{"Money-Affecting<br/>Ambiguity?"}
    G -- "Yes (1 question)" --> H["Pending Clarification<br/>WhatsApp Quick Replies"]
    G -- "No / Confirmed" --> I["Order Finalized<br/>WhatsApp Summary, EN/UR PDF, Ledger & Stock"]
    F --> J["Owner Decision Queue<br/>High Credit / Credit Limit / Packed Edit / Disputes"]
```

---

## 3. Tech Stack & Models Used

| Layer | Technology / Model | Purpose |
| :--- | :--- | :--- |
| **Backend API** | FastAPI + Pydantic (Python 3.12) | REST endpoints, file uploads, state persistence, CSV & PDF streaming |
| **Frontend UI** | HTML5, CSS3 (Light Theme), Vanilla JS | Role Gate, Customer WhatsApp Chatbot, Owner Dashboard, Trace Inspector |
| **Primary Text LLM** | `openai/gpt-oss-20b` (via Groq API) | Structured JSON extraction (`intent`, `same_as_last`, `items`, `edit_action`) |
| **Fallback Text LLM** | `openai/gpt-oss-120b` (via `.env` `FALLBACK_MODEL`) | Automatic fallback if the primary text model fails |
| **Speech-to-Text (STT)** | `whisper-large-v3-turbo` (via Groq API) | Voice note transcription (Pashto, Urdu, Roman Urdu, English) |
| **Vision OCR** | `meta-llama/llama-4-scout-17b-16e-instruct` (`VISION_MODEL`) | Reading handwritten shopping list photos |
| **PDF Generation** | `fpdf2` + `NotoNaskhArabic-Regular.ttf` / `NotoSans-Regular.ttf` | Downloadable **English & Urdu** PDF invoices |

> **Configuration:** Environment variables (`GROQ_API_KEY`, `PRIMARY_MODEL`, `FALLBACK_MODEL`, etc.) are automatically loaded from `.env` at startup by `_load_dotenv()` in `engine.py`.

---

## 4. Implemented Features & System Requirements

### 1. Multi-Input Understanding
- **Supported Modalities:** Text (`/api/message`), Voice Notes `.wav/.mp3/.m4a` (`/api/voice`), and Handwritten List Photos (`/api/image`).
- **Pipeline:** `STT / OCR` → `detect_language()` → `call_text_llm()` → `_sanitize_extracted_payload()` returning structured JSON with `item`, `quantity`, `unit`, `brand`, `confidence`, `raw_phrase`, and `use_last_brand`.
- **Example Handled:** `"2 kg chawal, dedh dozen anday, aur wohi doodh jo pichli baar liya tha."`

### 2. Customer Memory & Local Unit Normalization
- Stores `last_order`, `past_orders`, `preferred_items` (usual brands), `credit_limit`, and `credit_balance` in `customers.json` / `runtime_state.json`.
- **Repeat Orders:** Saying `"same as last time"` or `"the usual"` triggers a confirmation prompt first (`"Last time: 2 kg Super Kernel Basmati Rice, 1 pack Olper's Milk (1L Pack). Same?"`) before placing the order.
- **Local Units Normalized:**
  - `dedh` / `derh` = `1.5` (e.g., `dedh dozen` → `18 piece`, `dedh kilo` → `1.5 kg`)
  - `paao` / `pao` / `pav` = `250 g` (`0.25 kg`)
  - `darjan` / `dozen` = `12` pieces (`aadha darjan` = `6` pieces)
  - `kilo` → `kg`, `g`/`gram` → `kg`, `adad`/`pcs` → `piece`

### 3. Smart Item Matching
- `match_catalog_item()` combines:
  1. Exact & substring matching on product names, SKUs, and multilingual aliases (`chawal`, `doodh`, `anday`, `cheeni`).
  2. Fuzzy matching (`difflib.SequenceMatcher` + `get_close_matches`).
  3. Semantic category concepts (`SEMANTIC_CONCEPTS` across `rice`, `milk`, `eggs`, `sugar`).
  4. Customer history ranking (`preferred_items`, `last_order`, `past_orders`).
- **Ask Only When Price Changes:** A new customer asking for `"chawal"` is asked to choose between **Super Kernel Basmati Rice (Rs 320)**, **Sella Rice (Rs 270)**, and **Broken Rice (Tota) (Rs 190)**; returning customers with preference history resolve automatically without extra questions.

### 4. Live Stock & Price Engine
- **Out-of-Stock Substitutes:** Checks live stock before confirming and offers a category-matched alternative with the exact price difference (e.g., `"Olper's Milk (1L Pack) is out of stock. Tarang Tea Whitener (1L) is Rs 20 cheaper—OK?"`).
- **Partial Stock Check:** If requested quantity exceeds live stock (`req > stock`), asks whether to ship the available quantity instead.
- **Bulk Discounts:** Deterministic tier pricing via `bulk_min_qty` and `bulk_price` in `compute_line_price()`.
- **Daily Prices & Credit Limits:** Live SKU price/stock updates via `POST /api/catalog/price`; orders exceeding `credit_limit` route to the owner approval queue (`credit_limit_exceeded`).

### 5. Post-Confirmation Edits
- Handles `"Remove the eggs,"` `"make the rice 5 kg,"` and `"deliver tomorrow instead"` (`delivery_schedule`).
- Increments invoice version (`v2`), marks `[UPDATED]`, `[REMOVED: ...]`, and `[DELIVERY: ...]` in the WhatsApp summary and PDF invoice, recalculates totals, updates `ledger` and `credit_balance`, and adjusts stock if already deducted.
- **Packed Order Protection:** If an order's status is already `packed`, edits are blocked and an alert (`packed_order_edit_blocked`) is sent to the owner for manual re-pack approval.

### 6. Risk, Fraud & Anomaly Guardrails
- **Quantity Sanity:** Household orders with `>= 100 kg` (e.g., `"500 kg sugar"`) flag `QUANTITY_SANITY` and ask `"That is 500 kg White Refined Sugar—did you mean 5 kg?"`.
- **Unit Conflicts:** Detects ambiguous or conflicting piece-vs-dozen quantities (e.g., `"2 anday"` vs `"2 dozen anday"`) and flags `UNIT_CONFLICT` before billing.
- **Duplicate Orders:** Blocks identical orders from the same phone within a `120-second` window (`DUPLICATE`).
- **Fraud & Credit Holds:** Orders `>= Rs 10,000` from a new phone number (`new_number_high_credit`) or exceeding an existing customer's credit limit (`credit_limit_exceeded`) are held for owner approval.
- **Price Disputes & Out-of-Scope:** Price/bill disputes (`PRICE_DISPUTE`) and complaints/general questions (`OUT_OF_SCOPE`) route directly to the owner decision queue.

### 7. Separate Customer (User) & Store Owner (Admin) Views
- **Role Gate (`#role-gate`):** On launch, users choose **Customer (User)** or **Store Owner (Admin)** (with header switchers and `#user` / `#admin` URL hash support).
- **Customer View:** WhatsApp-style chat thread, quick-reply chips, sample prompts, voice/photo upload, customer memory banner, and personal order/invoice history.
- **Owner Dashboard:** KPI summary cards, filterable Live Orders Board (`new`, `needs clarification`, `packed`, `delivered`), Low-Stock Alert banner, inline daily price & stock editor, and **Needs Your Decision** queue with **One-Tap Approve**, **Hold / Reject**, and **Correct & Teach Bot** (`learn_preference`).

### 8. Outputs & Traceability
- **Outputs:** Downloadable **English & Urdu PDF invoices** (`/api/export/pdf/{order_id}?lang=en|ur`), **WhatsApp v1/v2 confirmations**, **live stock updates**, and **CSV daily sales & credit ledger** (`/api/export/ledger`).
- **Traceability:** Every model call and deterministic pipeline turn is logged in `trace_calls` and displayed in the **Model & Pipeline Execution Trace** table with pipeline steps, full inspectable extracted JSON, risk flag badges, and exact model-reported token counts.

---

## 5. Seed Catalog & Customer Data

### Catalog (`catalog.json`)

| SKU | Item | Category | Unit | Price (Rs) | Bulk Rule | Seed Stock |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `RICE-01` | Super Kernel Basmati Rice | `rice` | `kg` | 320 | ≥ 10 kg @ Rs 300 | 45 kg |
| `RICE-02` | Sella Rice | `rice` | `kg` | 270 | ≥ 10 kg @ Rs 255 | 30 kg |
| `RICE-03` | Broken Rice (Tota) | `rice` | `kg` | 190 | ≥ 10 kg @ Rs 175 | 50 kg |
| `MILK-01` | Olper's Milk (1L Pack) | `milk` | `pack` | 290 | ≥ 12 pack @ Rs 280 | 0 pack (triggers substitute) |
| `MILK-02` | Tarang Tea Whitener (1L) | `milk` | `pack` | 270 | ≥ 12 pack @ Rs 260 | 24 pack |
| `EGG-01` | Farm Fresh Eggs | `eggs` | `dozen` | 360 (Rs 30/pc) | — | 15 dozen |
| `SUG-01` | White Refined Sugar | `sugar` | `kg` | 155 | ≥ 25 kg @ Rs 148 | 120 kg |

### Seed Customer (`customers.json`)
- **Phone:** `+92-300-5550192` (**Tariq Mahmood**, `household`)
- **Credit:** Balance `Rs 1,200` / Limit `Rs 5,000`
- **Last Order:** `2 kg Super Kernel Basmati Rice`, `1 pack Olper's Milk (1L Pack)`
- **Preferred Items:** `chawal → RICE-01`, `doodh → MILK-01`

---

## 6. API Reference (`server.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/state` | Fetch full runtime state (catalog, customers, orders, decisions, flags, chat, trace) |
| `POST` | `/api/reset` | Reset runtime state back to `catalog.json` & `customers.json` seed data |
| `POST` | `/api/message` | Process incoming customer text (`phone`, `text`, `is_update`) |
| `POST` | `/api/voice` | Transcribe audio via Whisper STT and process order (`file`, `phone`, `is_update`) |
| `POST` | `/api/image` | OCR handwritten list photo via Vision model and process order (`file`, `phone`, `is_update`) |
| `POST` | `/api/order/status` | Update order status (`packed`/`delivered`), approve/reject decisions, or teach bot (`learn_preference`) |
| `POST` | `/api/catalog/price` | Update daily `price`, `bulk_price`, or live `stock` for an SKU |
| `POST` | `/api/customer/payment` | Record customer credit payment and reduce `credit_balance` |
| `GET` | `/api/export/pdf/{order_id}?lang=en\|ur` | Download English or Urdu PDF invoice |
| `GET` | `/api/export/ledger` | Download `daily_sales_credit_ledger.csv` |

---

## 7. Quick Start & Live Demo Flow

### Run Locally
1. Ensure `.env` contains your `GROQ_API_KEY`:
   ```env
   GROQ_API_KEY=your_groq_api_key
   PRIMARY_MODEL=openai/gpt-oss-20b
   FALLBACK_MODEL=openai/gpt-oss-120b
   ```
2. Start the FastAPI server:
   ```bash
   .venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000
   ```
3. Open `http://127.0.0.1:8000` in your browser and choose **Customer (User)** or **Store Owner (Admin)**.

### Suggested Judge Demo Script (5 Minutes)
1. **Customer View — Mixed Order + Out-of-Stock Substitute:**
   Send `"2 kg chawal, dedh dozen anday, aur wohi doodh jo pichli baar liya tha."` → Bot detects mixed Roman Urdu/English, normalizes `dedh dozen` = `18 piece`, recognizes `Olper's` is out of stock, and asks: `"Olper's Milk (1L Pack) is out of stock. Tarang Tea Whitener (1L) is Rs 20 cheaper—OK?"` → Click `OK`.
2. **Customer View — Repeat Order Memory:**
   Send `"the usual"` → Bot asks `"Last time: ... Same?"`.
3. **Customer View — Post-Confirmation Edit:**
   Send `"Remove the eggs, make the rice 5 kg, deliver tomorrow instead"` → Generates highlighted `v2` summary and updates invoice total.
4. **Customer View — Risk Guardrails:**
   - Send `"500 kg sugar"` → `"did you mean 5 kg?"`
   - Send `"2 anday vs 2 dozen anday"` → Unit conflict prompt.
   - Send `"chawal kharab hai"` → Routed to owner decision queue (`OUT_OF_SCOPE`).
5. **Admin View — Owner Control & Outputs:**
   Switch to **Admin View**, show KPI cards, approve/teach bot in the decision queue, mark an order `Packed` (watch live stock drop), download **PDF (EN)** / **PDF (UR)**, export the **CSV Ledger**, and expand a row in **Model & Pipeline Execution Trace** to inspect full extracted JSON and token counts.

---

## 8. Suggested Pitch Slide Outline (8 Slides)

1. **Title:** Kiryana & Wholesale Command Center — AI-Assisted WhatsApp Commerce
2. **The Problem:** Multilingual voice/photo orders, local units, variant ambiguity, and manual billing errors
3. **Solution & Core Rule:** *Models for Language, Code for Math* + *One Clear Question at a Time*
4. **Multi-Input Pipeline:** Text / Whisper STT / Vision OCR → Language Detection → Structured JSON
5. **Smart Engine:** Customer Memory, Semantic + Fuzzy Matching, Live Stock Substitutes & Bulk Pricing
6. **Guardrails & Safety:** Quantity Sanity, Unit Conflicts, 120s Duplicates, Credit Fraud Holds & Out-of-Scope Routing
7. **Dual-Role UI Demo:** Customer WhatsApp Chatbot vs. Store Owner Command Center (with EN/UR PDF & CSV Ledger)
8. **Traceability & Impact:** Full JSON/flag audit log, exact token reporting, and zero-guesswork billing accuracy
