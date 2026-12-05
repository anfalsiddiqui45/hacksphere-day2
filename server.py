import csv
import io
import shutil
import tempfile
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fpdf import FPDF
from pydantic import BaseModel

import engine

BASE_DIR = Path(__file__).parent
FRONTEND_DIR = BASE_DIR / "Practise" if (BASE_DIR / "Practise").exists() else BASE_DIR

app = FastAPI(title="HackSphere Kiryana & Wholesale Ops API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE = engine.init_state()


class TextMessagePayload(BaseModel):
    phone: str
    text: str
    is_update: bool = False


class StatusUpdatePayload(BaseModel):
    order_id: str = ""
    status: str = "new"
    decision_id: Optional[str] = None
    action: str = "approve"
    learn_preference: Optional[dict] = None


class CatalogUpdatePayload(BaseModel):
    sku: str
    price: Optional[float] = None
    bulk_price: Optional[float] = None
    stock: Optional[float] = None


class CustomerPaymentPayload(BaseModel):
    phone: str
    amount: float


@app.get("/api/state")
def get_state():
    return STATE


@app.post("/api/reset")
def reset_state():
    global STATE
    if engine.STATE_PATH.exists():
        engine.STATE_PATH.unlink()
    STATE = engine.init_state()
    return {"status": "reset", "state": STATE}


@app.post("/api/message")
def handle_text_message(payload: TextMessagePayload):
    phone_check = engine.normalize_and_validate_phone(payload.phone)
    if not phone_check["valid"]:
        return JSONResponse(status_code=422, content={"detail": phone_check["reason"]})
    try:
        result = engine.process_incoming_message(
            STATE,
            phone=phone_check["normalized"],
            raw_text=payload.text,
            is_update=payload.is_update,
            input_modality="text",
        )
        return {"result": result, "state": STATE}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.post("/api/voice")
async def handle_voice_note(
    file: UploadFile = File(...),
    phone: str = Form(...),
    is_update: bool = Form(False),
):
    phone_check = engine.normalize_and_validate_phone(phone)
    if not phone_check["valid"]:
        return JSONResponse(status_code=422, content={"detail": phone_check["reason"]})
    phone = phone_check["normalized"]
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        transcript = engine.transcribe_audio(STATE, tmp_path, is_update=is_update)
        result = engine.process_incoming_message(
            STATE,
            phone=phone,
            raw_text=transcript,
            is_update=is_update,
            input_modality="voice",
        )
        return {"transcript": transcript, "result": result, "state": STATE}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"detail": str(exc)})
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/api/image")
async def handle_image_note(
    file: UploadFile = File(...),
    phone: str = Form(...),
    is_update: bool = Form(False),
):
    phone_check = engine.normalize_and_validate_phone(phone)
    if not phone_check["valid"]:
        return JSONResponse(status_code=422, content={"detail": phone_check["reason"]})
    phone = phone_check["normalized"]
    suffix = Path(file.filename or "list.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        ocr_text = engine.extract_from_image(STATE, tmp_path, is_update=is_update)
        result = engine.process_incoming_message(
            STATE,
            phone=phone,
            raw_text=ocr_text,
            is_update=is_update,
            input_modality="image",
        )
        return {"ocr_text": ocr_text, "result": result, "state": STATE}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"detail": str(exc)})
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/api/order/status")
def update_order_status(payload: StatusUpdatePayload):
    decision_obj = None
    if payload.decision_id:
        decision_obj = next((d for d in STATE["decisions_queue"] if d.get("id") == payload.decision_id), None)
        STATE["decisions_queue"] = [
            d for d in STATE["decisions_queue"] if d.get("id") != payload.decision_id
        ]

    if decision_obj:
        sender = decision_obj.get("sender")
        if payload.action == "approve":
            if decision_obj.get("held_order"):
                held = decision_obj["held_order"]
                new_order = engine.finalize_new_order(
                    STATE,
                    phone=held["phone"],
                    cust_summary=held["cust_summary"],
                    lines=held["lines"],
                    total=held["total"],
                    input_modality=held.get("input_modality", "text"),
                    detected_language=held.get("detected_language"),
                )
                if sender:
                    engine._append_chat_history(
                        STATE,
                        sender,
                        "bot",
                        f"Owner approved! {new_order['whatsapp_summary']}",
                        status=new_order["status"],
                    )
            elif decision_obj.get("type") == "packed_order_edit_blocked" and decision_obj.get("pending_edit"):
                target = next((o for o in STATE["orders"] if o["order_id"] == decision_obj.get("order_id")), None)
                if target:
                    cust = STATE["customers"].get(target["phone"]) or {"name": target.get("customer_name", target["phone"])}
                    engine.apply_order_edit(STATE, target, decision_obj["pending_edit"], target["phone"], cust)
                    if sender:
                        engine._append_chat_history(
                            STATE,
                            sender,
                            "bot",
                            f"Owner approved re-pack! {target['whatsapp_summary']}",
                            status="order_updated_v2",
                        )
            elif sender:
                engine._append_chat_history(
                    STATE,
                    sender,
                    "bot",
                    f"Owner reviewed and approved your request ({decision_obj.get('id')}).",
                    status="approved",
                )
        elif payload.action == "reject" and sender:
            engine._append_chat_history(
                STATE,
                sender,
                "bot",
                f"Owner placed your request ({decision_obj.get('id')}) on hold. Please contact the store.",
                status="rejected",
            )

    if payload.order_id:
        for order in STATE["orders"]:
            if order["order_id"] == payload.order_id:
                if not order.get("stock_deducted") and payload.status in ("packed", "delivered"):
                    engine.adjust_stock_for_order(STATE, order, sign=-1)
                    order["stock_deducted"] = True
                order["status"] = payload.status
                engine._sync_ledger_entry(STATE, order)

    if payload.learn_preference:
        phone = payload.learn_preference.get("phone")
        alias = payload.learn_preference.get("alias")
        sku = payload.learn_preference.get("sku")
        if phone and alias and sku:
            cust = STATE.setdefault("customers", {}).setdefault(
                phone,
                {
                    "name": phone,
                    "type": "household",
                    "credit_limit": 5000,
                    "credit_balance": 0.0,
                    "last_order": None,
                    "past_orders": [],
                    "preferred_items": {},
                },
            )
            cust.setdefault("preferred_items", {})[alias.lower().strip()] = sku

    engine.save_json(engine.STATE_PATH, STATE)
    return {"status": "ok", "state": STATE}


@app.post("/api/catalog/price")
def update_catalog_item(payload: CatalogUpdatePayload):
    updated = None
    for prod in STATE.get("catalog", []):
        if prod["sku"] == payload.sku:
            if payload.price is not None and payload.price > 0:
                prod["price"] = round(float(payload.price), 2)
            if payload.bulk_price is not None and payload.bulk_price > 0:
                prod["bulk_price"] = round(float(payload.bulk_price), 2)
            if payload.stock is not None and payload.stock >= 0:
                prod["stock"] = round(float(payload.stock), 3)
            updated = prod
            break
    engine.save_json(engine.STATE_PATH, STATE)
    return {"status": "ok" if updated else "not_found", "item": updated, "state": STATE}


@app.post("/api/customer/payment")
def record_customer_payment(payload: CustomerPaymentPayload):
    cust = STATE.get("customers", {}).get(payload.phone)
    if cust and payload.amount > 0:
        cust["credit_balance"] = round(max(0.0, float(cust.get("credit_balance", 0)) - float(payload.amount)), 2)
        engine.save_json(engine.STATE_PATH, STATE)
    return {"status": "ok", "state": STATE}


@app.get("/api/export/pdf/{order_id}")
def export_pdf(order_id: str, lang: str = "en"):
    order = next((o for o in STATE["orders"] if o["order_id"] == order_id), None)
    if not order:
        order = STATE["orders"][-1] if STATE["orders"] else {
            "order_id": "ORD-0",
            "customer_name": "Sample Customer",
            "phone": "+92-300-5550192",
            "version": 1,
            "status": "new",
            "delivery_schedule": "standard",
            "lines": [],
            "total": 0,
        }

    pdf = FPDF()
    pdf.add_page()
    urdu_font = Path("/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf")
    sans_font = Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf")
    use_urdu = (lang.lower() == "ur") and urdu_font.exists() and sans_font.exists()

    if use_urdu:
        pdf.add_font("NotoSans", "", str(sans_font))
        pdf.add_font("Urdu", "", str(urdu_font))
        pdf.set_fallback_fonts(["NotoSans"])
        pdf.set_font("Urdu", size=16)
        pdf.cell(0, 11, f"کرایانہ اور ہول سیل انوائس - {order['order_id']} (v{order.get('version', 1)})", ln=True)
        pdf.set_font("Urdu", size=11)
        pdf.cell(
            0,
            8,
            f"گاہک: {order.get('customer_name')} | فون: {order.get('phone')} | حالت: {order.get('status')} | ترسیل: {order.get('delivery_schedule', 'standard')}",
            ln=True,
        )
        pdf.ln(4)
        for line in order.get("lines", []):
            tag = " [تبدیل شدہ / UPDATED]" if line.get("changed") else ""
            pdf.cell(
                0,
                8,
                f"- {line['name']} ({line['sku']}): {line['qty']} {line['unit']} x Rs {line['unit_price']} = Rs {line['line_total']}{tag}",
                ln=True,
            )
        pdf.ln(4)
        pdf.set_font("Urdu", size=13)
        pdf.cell(0, 10, f"کل رقم: Rs {order.get('total', 0)}", ln=True)
    else:
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, f"Kiryana & Wholesale Invoice - {order['order_id']} (v{order.get('version', 1)})", ln=True)
        pdf.set_font("Helvetica", "", 11)
        pdf.cell(
            0,
            8,
            f"Customer: {order.get('customer_name')} | Phone: {order.get('phone')} | Status: {order.get('status')} | Delivery: {order.get('delivery_schedule', 'standard')}",
            ln=True,
        )
        pdf.ln(4)
        for line in order.get("lines", []):
            tag = " [UPDATED]" if line.get("changed") else ""
            disc = " (Bulk)" if line.get("discount_applied") else ""
            pdf.cell(
                0,
                8,
                f"- {line['name']} ({line['sku']}): {line['qty']} {line['unit']} @ Rs {line['unit_price']}{disc} = Rs {line['line_total']}{tag}",
                ln=True,
            )
        if order.get("removed_items"):
            pdf.cell(0, 8, f"Removed: {', '.join(order['removed_items'])}", ln=True)
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 10, f"Grand Total: Rs {order.get('total', 0)}", ln=True)

    pdf_bytes = bytes(pdf.output())
    suffix = "ur" if use_urdu else "en"
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=invoice_{order['order_id']}_{suffix}.pdf"},
    )


@app.get("/api/export/ledger")
def export_ledger():
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Order ID", "Customer", "Phone", "Amount (Rs)", "Status", "Credit Balance (Rs)", "Timestamp"])
    customers = STATE.get("customers", {})
    for row in STATE.get("ledger", []):
        cust_bal = (customers.get(row.get("phone"), {}) or {}).get("credit_balance", 0)
        writer.writerow([
            row.get("order_id"),
            row.get("customer"),
            row.get("phone"),
            row.get("amount"),
            row.get("status"),
            cust_bal,
            row.get("timestamp"),
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=daily_sales_credit_ledger.csv"},
    )


@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(FRONTEND_DIR / "index.html", media_type="text/html")


@app.get("/app.js", include_in_schema=False)
def serve_app_script():
    return FileResponse(FRONTEND_DIR / "app.js", media_type="text/javascript")


@app.get("/styles.css", include_in_schema=False)
def serve_stylesheet():
    return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css")
