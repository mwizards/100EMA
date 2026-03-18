"""
SMS alerts for LONG_ADD signals via email-to-SMS gateway.

Sends a text message when new bounce entry opportunities appear.
Uses Gmail SMTP → carrier email-to-SMS gateway (free, no API needed).

Required env vars:
    ALERT_PHONE: 10-digit phone number (e.g., 5551234567)
    ALERT_CARRIER: one of tmobile, verizon, att, sprint
    GMAIL_ADDRESS: your Gmail address
    GMAIL_APP_PASSWORD: Gmail app password (not your regular password)
"""
import os
import smtplib
from email.mime.text import MIMEText

# Carrier SMS gateways (email → text message)
CARRIER_GATEWAYS = {
    "tmobile": "tmomail.net",
    "verizon": "vtext.com",
    "att": "txt.att.net",
    "sprint": "messaging.sprintpcs.com",
    "uscellular": "email.uscc.net",
    "mint": "tmomail.net",       # Mint uses T-Mobile
    "googlefi": "msg.fi.google.com",
    "visible": "vtext.com",      # Visible uses Verizon
    "cricket": "sms.cricketwireless.net",
    "boost": "sms.myboostmobile.com",
}


def send_sms(message: str) -> bool:
    """Send a text message via email-to-SMS gateway."""
    phone = os.getenv("ALERT_PHONE", "").strip().replace("-", "").replace(" ", "")
    carrier = os.getenv("ALERT_CARRIER", "").strip().lower()
    gmail_addr = os.getenv("GMAIL_ADDRESS", "").strip()
    gmail_pass = os.getenv("GMAIL_APP_PASSWORD", "").strip()

    if not all([phone, carrier, gmail_addr, gmail_pass]):
        print("SMS alert skipped: missing env vars (ALERT_PHONE, ALERT_CARRIER, GMAIL_ADDRESS, GMAIL_APP_PASSWORD)")
        return False

    gateway = CARRIER_GATEWAYS.get(carrier)
    if not gateway:
        print(f"Unknown carrier: {carrier}. Options: {', '.join(CARRIER_GATEWAYS.keys())}")
        return False

    to_addr = f"{phone}@{gateway}"

    msg = MIMEText(message)
    msg["From"] = gmail_addr
    msg["To"] = to_addr
    # No subject — keeps SMS cleaner

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(gmail_addr, gmail_pass)
            server.send_message(msg)
        print(f"SMS sent to {phone} via {carrier}")
        return True
    except Exception as e:
        print(f"SMS failed: {e}")
        return False


def alert_on_adds(results) -> bool:
    """Send SMS alert if any LONG_ADD signals found."""
    adds = [r for r in results if r.signal == "LONG_ADD"]

    if not adds:
        print("No ADD signals — no alert sent.")
        return False

    # Keep it short — SMS has 160 char limit
    lines = []
    for r in adds:
        lines.append(f"{r.ticker} ${r.last_close:.2f} ({r.price_vs_ema_pct:+.2f}%)")

    message = f"BUY ALERT\n{', '.join(lines)}\n100EMA bounce"

    return send_sms(message)
