"""
parser.py - Chat Log Parser Module
Supports: WhatsApp .txt exports, CSV files, JSON files
Converts raw chat logs into structured event records
"""

import re
import json
import pandas as pd
from datetime import datetime


# ──────────────────────────────────────────────
# WHATSAPP .TXT PARSER
# ──────────────────────────────────────────────

# Matches lines like: 12/01/2024, 10:45 AM - John: Hello there
WHATSAPP_PATTERN = re.compile(
    r'(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}),?\s+'
    r'(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap][Mm])?)\s*[-–]\s+'
    r'([^:]+?):\s+(.*)'
)

def parse_whatsapp(filepath):
    """Parse a WhatsApp exported .txt file into structured event records."""
    events = []
    index = 0

    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    current_event = None

    for line in lines:
        line = line.strip()
        if not line:
            continue

        match = WHATSAPP_PATTERN.match(line)
        if match:
            # Save previous event
            if current_event:
                events.append(current_event)

            date_str, time_str, sender, message = match.groups()

            # Parse timestamp
            timestamp = _parse_timestamp(date_str, time_str)

            current_event = {
                "event_id": index,
                "timestamp": timestamp,
                "sender": sender.strip(),
                "message": message.strip(),
                "source": "whatsapp"
            }
            index += 1
        else:
            # Continuation of previous message
            if current_event:
                current_event["message"] += " " + line

    # Add last event
    if current_event:
        events.append(current_event)

    return _to_dataframe(events)


# ──────────────────────────────────────────────
# CSV PARSER
# ──────────────────────────────────────────────

def parse_csv(filepath):
    """
    Parse a CSV file into structured event records.
    Expected columns: timestamp, sender, message
    Flexible: also accepts date/time, from/author, text/content
    """
    df = pd.read_csv(filepath)
    df.columns = [col.strip().lower() for col in df.columns]

    # Map flexible column names
    column_map = {
        "timestamp": ["timestamp", "date", "datetime", "date_time", "time"],
        "sender":    ["sender", "from", "author", "name", "user"],
        "message":   ["message", "text", "content", "msg", "body"]
    }

    rename = {}
    for standard, alternatives in column_map.items():
        for alt in alternatives:
            if alt in df.columns and standard not in df.columns:
                rename[alt] = standard
                break

    df = df.rename(columns=rename)

    # Ensure required columns exist
    for col in ["timestamp", "sender", "message"]:
        if col not in df.columns:
            df[col] = "Unknown"

    df["event_id"] = range(len(df))
    df["source"] = "csv"
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["timestamp"] = df["timestamp"].astype(str)

    return _to_dataframe(df[["event_id", "timestamp", "sender", "message", "source"]].to_dict("records"))


# ──────────────────────────────────────────────
# JSON PARSER
# ──────────────────────────────────────────────

def parse_json(filepath):
    """
    Parse a JSON file into structured event records.
    Supports array of message objects.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Handle both list and dict with a messages key
    if isinstance(data, dict):
        for key in ["messages", "chats", "events", "data"]:
            if key in data:
                data = data[key]
                break

    events = []
    for index, item in enumerate(data):
        # Flexible key mapping
        timestamp = (item.get("timestamp") or item.get("date") or
                     item.get("datetime") or item.get("time") or "Unknown")
        sender    = (item.get("sender") or item.get("from") or
                     item.get("author") or item.get("name") or "Unknown")
        message   = (item.get("message") or item.get("text") or
                     item.get("content") or item.get("msg") or "")

        events.append({
            "event_id": index,
            "timestamp": str(timestamp),
            "sender": str(sender).strip(),
            "message": str(message).strip(),
            "source": "json"
        })

    return _to_dataframe(events)


# ──────────────────────────────────────────────
# MAIN ENTRY POINT
# ──────────────────────────────────────────────

def parse_file(filepath):
    """
    Auto-detect file type and parse into structured event records.
    Returns a pandas DataFrame with columns:
        event_id | timestamp | sender | message | source
    """
    filepath = str(filepath)

    if filepath.endswith(".txt"):
        df = parse_whatsapp(filepath)
    elif filepath.endswith(".csv"):
        df = parse_csv(filepath)
    elif filepath.endswith(".json"):
        df = parse_json(filepath)
    else:
        raise ValueError(f"Unsupported file type: {filepath}. Use .txt, .csv, or .json")

    if df.empty:
        raise ValueError("No events could be parsed from the uploaded file.")

    return df


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

def _parse_timestamp(date_str, time_str):
    """Try multiple date/time formats and return a clean string."""
    formats = [
        "%m/%d/%Y %I:%M %p",
        "%m/%d/%Y %I:%M:%S %p",
        "%d/%m/%Y %I:%M %p",
        "%d/%m/%Y %H:%M",
        "%m/%d/%y %I:%M %p",
        "%d-%m-%Y %H:%M",
    ]
    combined = f"{date_str} {time_str}".strip()
    for fmt in formats:
        try:
            return datetime.strptime(combined, fmt).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
    # Return raw if no format matched
    return combined


def _to_dataframe(events):
    """Convert list of event dicts to a clean DataFrame."""
    df = pd.DataFrame(events, columns=["event_id", "timestamp", "sender", "message", "source"])
    df["event_id"] = range(len(df))
    df["message"] = df["message"].fillna("").astype(str)
    df["sender"] = df["sender"].fillna("Unknown").astype(str)
    return df
