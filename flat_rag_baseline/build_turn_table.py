"""Flatten LoCoMo10 into a normalized turn table: one row per dialogue turn."""
import json
import re
from datetime import datetime

import pandas as pd

SRC = "data/locomo10.json"


def parse_session_dt(s):
    # LoCoMo format: "1:56 pm on 8 May, 2023"
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %B %Y"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except (ValueError, AttributeError):
            pass
    return None


def build(data):
    rows = []
    for conv in data:
        sample_id = conv["sample_id"]
        c = conv["conversation"]
        session_nums = sorted(
            int(m.group(1)) for k in c if (m := re.fullmatch(r"session_(\d+)", k))
        )
        for n in session_nums:
            raw_dt = c.get(f"session_{n}_date_time")
            dt = parse_session_dt(raw_dt) if raw_dt else None
            for i, turn in enumerate(c[f"session_{n}"], start=1):
                rows.append({
                    "conversation_id": sample_id,
                    "session": n,
                    "session_timestamp": dt.isoformat(timespec="minutes") if dt else None,
                    "session_timestamp_raw": raw_dt,
                    "turn_in_session": i,
                    "dialogue_id": turn.get("dia_id"),
                    "speaker": turn.get("speaker"),
                    "text": turn.get("text", ""),
                    "has_image": bool(turn.get("img_url")),
                    "image_caption": turn.get("blip_caption"),
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = json.load(open(SRC))
    df = build(data)
    df.to_csv("data/locomo_turns_all.csv", index=False)

    # sanity checks
    print("rows:", len(df))
    print("conversations:", df.conversation_id.nunique())
    print("sessions:", df.groupby("conversation_id").session.nunique().sum())
    print("unparsed timestamps:", df.session_timestamp.isna().sum())
    print("duplicate dialogue ids:", df.duplicated(["conversation_id", "dialogue_id"]).sum())
    print("empty text:", (df.text.str.strip() == "").sum())
    print("turns with images:", df.has_image.sum())
    print(df.head(8).to_string())
