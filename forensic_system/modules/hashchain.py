"""
hashchain.py - SHA-256 Hash Chaining Module

Creates a tamper-evident chain of events.
Each event hash depends on:
    - event data
    - previous hash

Any modification → breaks the chain
"""

import hashlib
import pandas as pd


# ──────────────────────────────────────────────
# STEP 1: GENERATE HASH FOR A SINGLE EVENT
# ──────────────────────────────────────────────

def generate_event_hash(event, prev_hash):
    """
    Generate SHA-256 hash for a single event.

    Input:
        event     : row (dict or pandas Series)
        prev_hash : hash of previous event

    Output:
        hex string hash
    """
    # Combine event data into a single string
    data_string = f"{event['event_id']}_{event['timestamp']}_{event['sender']}_{event['message']}_{prev_hash}"

    # Encode and hash
    hash_value = hashlib.sha256(data_string.encode('utf-8')).hexdigest()

    return hash_value


# ──────────────────────────────────────────────
# STEP 2: BUILD HASH CHAIN
# ──────────────────────────────────────────────

def build_hash_chain(df):
    """
    Build a SHA-256 hash chain for all events.

    Input:
        DataFrame with event records

    Output:
        DataFrame with added columns:
            - prev_hash
            - hash
    """
    df = df.copy()

    hashes = []
    prev_hashes = []

    prev_hash = "0"  # initial seed

    for _, row in df.iterrows():
        prev_hashes.append(prev_hash)

        current_hash = generate_event_hash(row, prev_hash)
        hashes.append(current_hash)

        prev_hash = current_hash

    df["prev_hash"] = prev_hashes
    df["hash"] = hashes

    return df


# ──────────────────────────────────────────────
# STEP 3: VERIFY INTEGRITY
# ──────────────────────────────────────────────

def verify_chain(df):
    """
    Verify integrity of the hash chain.

    Returns:
        True  → chain is valid
        False → tampering detected
    """
    prev_hash = "0"

    for _, row in df.iterrows():
        expected_hash = generate_event_hash(row, prev_hash)

        if row["hash"] != expected_hash:
            return False

        prev_hash = row["hash"]

    return True


# ──────────────────────────────────────────────
# STEP 4: ADD INTEGRITY FLAG
# ──────────────────────────────────────────────

def add_integrity_flag(df):
    """
    Add column 'integrity_status' to DataFrame.
    """
    is_valid = verify_chain(df)

    df = df.copy()
    df["integrity_status"] = "VALID" if is_valid else "TAMPERED"

    return df