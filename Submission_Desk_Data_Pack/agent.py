import difflib
import itertools
import json
import os
import re
from collections import Counter
from datetime import datetime
from rapidocr_onnxruntime import RapidOCR
from pypdf import PdfReader
from rapidocr_onnxruntime import RapidOCR
import fitz
import io
from fpdf import FPDF

import pandas as pd
import streamlit as st
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings

BASE = os.path.dirname(os.path.abspath(__file__))

# course/ folder (notes, rules, ...) is separate
DOCS_FOLDER = os.path.join(BASE, "course")

# These files sit next to agent.py
CLASS_LIST_FILE = os.path.join(BASE, "class_list.csv")
PORTAL_FILE = os.path.join(BASE, "portal_export.csv")
SAMPLE_QUESTIONS = os.path.join(BASE, "student_questions.csv")   # the 8 questions already asked

# Shared storage written by the app (works across browsers)
DATA_DIR = os.path.join(BASE, "data")
QUESTIONS_FILE = os.path.join(DATA_DIR, "questions.csv")
SUBMISSIONS_FILE = os.path.join(DATA_DIR, "submissions_log.csv")
MESSAGES_FILE = os.path.join(DATA_DIR, "messages.csv")        
SUBMISSIONS_DIR = os.path.join(DATA_DIR, "submissions")   

QUESTION_COLS = ["id", "asked_at", "student", "roll", "channel", "question", "status", "reply", "replied_at"]
SUBMISSION_COLS = ["roll", "student", "file", "channel", "received_at", "saved_at", "status"]
MESSAGE_COLS = ["id", "sent_at", "name", "roll", "email", "platform", "to", "recipient", "topic", "message", "status"]

DEADLINE = datetime(2026, 11, 27, 23, 59)   

# Marking agent
SUBMISSIONS_ROOT = os.path.join(BASE, "submissions")   #
MARKS_FILE = os.path.join(DATA_DIR, "marks.csv")
BRIEF_FILE = os.path.join(DOCS_FOLDER, "assignment_3_brief.md")
RUBRIC_FILE = os.path.join(DOCS_FOLDER, "rubric.csv")
RULES_FILE = os.path.join(DOCS_FOLDER, "course_rules.md")
MARKER_MODEL = "llama3"
QCOLS = ["q1", "q2", "q3", "q4"]
MARK_COLS = ["key", "roll", "student", "channel", "files", "q1", "q2", "q3", "q4", "adjustments", "penalty",
             "total", "final", "similarity", "why", "flags", "status", "approved", "details"]

# Direct messages by email are routed by the address / name in the "To" line
STAFF = {"TA": "Ritam Bose <ritam.bose@example.edu>",
         "Professor": "Prof. S. Mitra <s.mitra@example.edu>"}

# The help desk answers ONLY from these files (course rules, section 5.1).
STUDENT_SOURCES = ["course_rules.md", "course_notes_unit3.md"]

MIN_SCORE = 0.5   # tune it: watch the "scores:" line printed in the terminal

GREETINGS = {"hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "good morning"}
CODE_REQUEST = re.compile(r"\b(give|write|send|share)\b.*\b(code|solution)s?\b", re.I)

FIXED = {
    "greet": "Hi! Ask me about the course rules or the concepts in the notes.",
    "refuse": (
        "I can't give answers or code for assignment questions (rule 5.2). "
        "I can explain the underlying concept from the course notes if you ask about it."
    ),
    "escalate": (
        "I can't answer that from the course material, so I've passed it to the TA, "
        "who replies within two working days (rule 5.3). Check 'Your questions to the TA' below for the reply."
    ),
}

st.set_page_config(page_title="Submission Desk", page_icon="🎓", layout="wide")
st.title("Submission Desk")
st.caption("Your intelligent academic workspace")

if "chats" not in st.session_state:
    st.session_state.chats = {}     # one chat history per student


# =============================================================================
# Who is this? Match messy names / roll numbers / emails to class_list.csv
# (plain code, no LLM)
# =============================================================================
@st.cache_data
def load_class_list() -> pd.DataFrame:
    if not os.path.exists(CLASS_LIST_FILE):
        return pd.DataFrame(columns=["roll_no", "name", "college_email", "section"])
    df = pd.read_csv(CLASS_LIST_FILE, dtype=str).fillna("")
    return df.apply(lambda col: col.str.strip())


def normalise_roll(text):
    """'22CSE011', 'cse/22/07', 'CSE-22-014', 'cse22024', 'CSE/22/18' -> 'CSE/22/NNN'"""
    t = re.sub(r"[^a-z0-9]", "", str(text).lower())
    m = re.fullmatch(r"cse(\d{2})(\d{1,3})", t) or re.fullmatch(r"(\d{2})cse(\d{1,3})", t)
    return f"CSE/{m.group(1)}/{int(m.group(2)):03d}" if m else None


def _name_fits(full_name: str, tokens: list) -> bool:
    """'Ishita Roy' fits ['ishita'], ['ishita','r'], ['ishita','roy']"""
    parts = full_name.lower().split()
    if parts[0] != tokens[0]:
        return False
    return len(tokens) == 1 or parts[-1].startswith(tokens[1])


def resolve_student(text) -> dict:
    """Return {'status': matched|ambiguous|unknown, 'roll', 'name', 'section', 'candidates'}."""
    cl = load_class_list()
    t = str(text).strip()
    unknown = {"status": "unknown", "roll": "", "name": "", "section": "", "candidates": []}

    def hit(row):
        return {"status": "matched", "roll": row["roll_no"], "name": row["name"],
                "section": row["section"], "candidates": [row["name"]]}

    if not t or cl.empty:
        return unknown

    roll = normalise_roll(t)                       # 1. roll number in any format
    if roll:
        found = cl[cl["roll_no"] == roll]
        if not found.empty:
            return hit(found.iloc[0])

    if "@" in t:                                   # 2. college email
        found = cl[cl["college_email"].str.lower() == t.lower()]
        return hit(found.iloc[0]) if not found.empty else unknown

    tokens = re.findall(r"[a-z]+", t.lower())      # 3. name, full or partial
    if tokens:
        found = cl[cl["name"].map(lambda n: _name_fits(n, tokens))]
        if len(found) == 1:
            return hit(found.iloc[0])
        if len(found) > 1:
            return {**unknown, "status": "ambiguous", "candidates": list(found["name"])}
    return unknown


def describe_match(res: dict) -> str:
    if res["status"] == "matched":
        return f"{res['name']} ({res['roll']})"
    if res["status"] == "ambiguous":
        return "Ambiguous: " + " / ".join(res["candidates"])
    return "Unknown"


# =============================================================================
# Lateness from the course rules (rule 2.2). Extensions are NOT applied yet.
# =============================================================================
def lateness(when: datetime):
    """Return (hours_late, penalty). Penalty bands from rule 2.2."""
    hrs = (when - DEADLINE).total_seconds() / 3600
    if hrs <= 0:
        return 0.0, "None"
    hrs_shown = max(round(hrs, 1), 0.1)
    if hrs <= 24:
        return hrs_shown, "10%"
    if hrs <= 72:
        return hrs_shown, "25%"
    return hrs_shown, "Not marked"


def build_portal_table():
    """portal_export.csv + class_list.csv -> one clean table. Returns None if the file is missing."""
    if not os.path.exists(PORTAL_FILE):
        return None
    p = pd.read_csv(PORTAL_FILE, dtype=str).fillna("")
    rows = []
    for _, r in p.iterrows():
        by_roll = resolve_student(r["roll_entered"])
        by_mail = resolve_student(r["portal_login_email"])
        by_name = resolve_student(r["name_entered"])
        me = by_roll if by_roll["status"] == "matched" else by_mail

        notes = []
        if by_roll["status"] != "matched":
            notes.append("Roll number not recognised")
        elif by_mail["status"] == "matched" and by_mail["roll"] != by_roll["roll"]:
            notes.append("Roll and login email point to different students")
        if me["status"] == "matched":
            if by_name["status"] == "matched" and by_name["roll"] != me["roll"]:
                notes.append("Name entered does not match the roll number")
            elif by_name["status"] == "ambiguous" and me["name"] not in by_name["candidates"]:
                notes.append("Name entered does not match the roll number")

        when = datetime.strptime(r["submitted_at_ist"], "%Y-%m-%d %H:%M:%S")
        hours, penalty = lateness(when)
        flag = r["portal_status"].strip().lower()
        if flag == "on time" and hours > 0:
            notes.append("Portal says On time, rules say late")
        if flag == "late" and hours == 0:
            notes.append("Portal says Late, rules say on time")

        rows.append({
            "submission_id": r["submission_id"], "submitted_at": r["submitted_at_ist"],
            "roll": me["roll"] or "?", "student": me["name"] or "Unmatched", "section": me["section"],
            "files": r["files"], "portal_status": r["portal_status"],
            "hours_late": hours, "penalty": penalty, "version": "1 of 1", "notes": notes,
        })

    df = pd.DataFrame(rows).sort_values(["roll", "submitted_at"]).reset_index(drop=True)

    # Resubmissions: the LATEST version is the one that is marked (rule 2.4)
    for roll, grp in df.groupby("roll"):
        n = len(grp)
        if n == 1 or roll == "?":
            continue
        first_on_time = df.at[grp.index[0], "hours_late"] == 0
        for i, idx in enumerate(grp.index, 1):
            if i < n:
                df.at[idx, "version"] = f"{i} of {n} (superseded)"
                df.at[idx, "notes"].append("Replaced by a later version (rule 2.4)")
            else:
                df.at[idx, "version"] = f"{i} of {n} (marked)"
                if first_on_time and df.at[idx, "hours_late"] > 0:
                    df.at[idx, "notes"].append("Earlier version was on time, but the latest is late, so the whole submission is late (rule 2.4)")

    df["notes"] = df["notes"].map("; ".join)
    return df


def with_lateness(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """Add hours_late / penalty columns to a table with a 'YYYY-MM-DD HH:MM' column."""
    hrs, pens = [], []
    for v in df[time_col]:
        try:
            h, p = lateness(datetime.strptime(v, "%Y-%m-%d %H:%M"))
        except ValueError:
            h, p = "", ""
        hrs.append(h)
        pens.append(p)
    out = df.copy()
    out["hours_late"], out["penalty"] = hrs, pens
    return out


# =============================================================================
# Small helpers for the shared files
# =============================================================================
def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def name_key(name: str) -> str:
    """'CSE/22/007' -> 'cse_22_007'  (used for folder names)"""
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def load_table(path: str, cols: list) -> pd.DataFrame:
    if os.path.exists(path):
        df = pd.read_csv(path, dtype=str).fillna("")
        for c in cols:
            if c not in df.columns:
                df[c] = ""
        return df[cols]
    return pd.DataFrame(columns=cols)


def save_table(df: pd.DataFrame, path: str):
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(path, index=False)


def match_for_question(row) -> dict:
    """Who asked? Use the stored roll if there is one, else match the free-text name."""
    return resolve_student(row["roll"] or row["student"])


def add_question(roll: str, name: str, question: str):
    """THE QUEUE TOOL: called when the chatbot cannot answer.
    Who is asking comes from the page (matched student), never from the LLM."""
    df = load_table(QUESTIONS_FILE, QUESTION_COLS)
    row = {"id": f"Q{len(df) + 1}", "asked_at": now(), "student": name, "roll": roll,
           "channel": "help desk chat", "question": question,
           "status": "Open", "reply": "", "replied_at": ""}
    save_table(pd.concat([df, pd.DataFrame([row])], ignore_index=True), QUESTIONS_FILE)


def seed_questions():
    """Load the 8 sample questions into questions.csv (only the ones not there yet)."""
    if not os.path.exists(SAMPLE_QUESTIONS):
        return
    src = pd.read_csv(SAMPLE_QUESTIONS, dtype=str).fillna("")
    samples = pd.DataFrame({
        "id": src["question_id"], "asked_at": src["asked_at_ist"], "student": src["asked_by"],
        "roll": "", "channel": src["asked_via"], "question": src["question"],
        "status": "Open", "reply": "", "replied_at": ""})
    df = load_table(QUESTIONS_FILE, QUESTION_COLS)
    new = samples[~samples["id"].isin(df["id"])]
    if not new.empty:
        save_table(pd.concat([new, df], ignore_index=True), QUESTIONS_FILE)


def reply_to_question(qid: str, reply: str):
    df = load_table(QUESTIONS_FILE, QUESTION_COLS)
    mask = df["id"] == qid
    df.loc[mask, ["status", "reply", "replied_at"]] = ["Answered", reply, now()]
    save_table(df, QUESTIONS_FILE)


def save_submission(me: dict, channel: str, received_at: str, files) -> int:
    """Store each file under submissions/<roll>/ and log it."""
    folder = os.path.join(SUBMISSIONS_DIR, name_key(me["roll"]))
    os.makedirs(folder, exist_ok=True)
    # Rule 1.3: WhatsApp / Drive links are not accepted channels -> professor decides
    status = "Needs professor decision (rule 1.3)" if channel.startswith("WhatsApp") else "Received"

    log = load_table(SUBMISSIONS_FILE, SUBMISSION_COLS)
    rows = []
    for f in files:
        stored_name = datetime.now().strftime("%Y%m%d_%H%M%S_") + f.name   # keeps every version
        with open(os.path.join(folder, stored_name), "wb") as out:
            out.write(f.getbuffer())
        rows.append({"roll": me["roll"], "student": me["name"], "file": stored_name,
                     "channel": channel, "received_at": received_at,
                     "saved_at": now(), "status": status})
    save_table(pd.concat([log, pd.DataFrame(rows)], ignore_index=True), SUBMISSIONS_FILE)
    return len(rows)


def route_recipient(platform: str, to_text: str):
    """Who gets a direct message? By email, the 'To' line decides. Any other platform goes to the TA.
    Returns (recipient, error)."""
    if platform != "Email":
        return "TA", ""
    t = re.sub(r"[^a-z0-9]", "", to_text.lower())     # 'Ritam Bose <ritam.bose@...>' and 'RitamBose' both work
    to_ta = "ritam" in t or "bose" in t
    to_prof = "mitra" in t
    if to_ta and to_prof:
        return "", "Please send to one person at a time."
    if to_ta:
        return "TA", ""
    if to_prof:
        return "Professor", ""
    return "", "Recipient not recognised. Use " + " or ".join(STAFF.values()) + "."


def add_message(name, roll, email, platform, topic, message, to="", recipient="TA"):
    """A student writes to the TA or the professor. Saved to a shared file both tabs read."""
    df = load_table(MESSAGES_FILE, MESSAGE_COLS)
    row = {"id": f"M{len(df) + 1}", "sent_at": now(), "name": name.strip(), "roll": roll.strip(),
           "email": email.strip(), "platform": platform, "to": to.strip(), "recipient": recipient,
           "topic": topic, "message": message.strip(), "status": "New"}
    save_table(pd.concat([df, pd.DataFrame([row])], ignore_index=True), MESSAGES_FILE)


def match_message(row):
    """Match a message to a student using whatever they gave (roll, email, name).
    Returns (who, check). 'check' says when the details disagree or look wrong."""
    given = {k: row[k] for k in ("roll", "email", "name") if str(row[k]).strip()}
    results = {k: resolve_student(v) for k, v in given.items()}
    matched = [r for r in results.values() if r["status"] == "matched"]
    notes = [f"{k} not recognised" for k in ("roll", "email")
             if k in results and results[k]["status"] == "unknown"]

    if len({r["roll"] for r in matched}) > 1:
        return "Conflict", "Roll, email and name point to different students"
    if matched:
        return describe_match(matched[0]), "; ".join(notes)
    ambiguous = [r for r in results.values() if r["status"] == "ambiguous"]
    if ambiguous:
        return describe_match(ambiguous[0]), "; ".join(notes + ["Ask for the roll number"])
    return "Unknown", "; ".join(notes + ["Not found in class list"])


# =============================================================================
# RAG for the student help desk
# =============================================================================
@st.cache_resource(show_spinner="Reading course material...")
def get_store():
    docs = []
    for name in STUDENT_SOURCES:
        path = os.path.join(DOCS_FOLDER, name)
        if os.path.exists(path):
            docs += TextLoader(path, encoding="utf-8").load()
    if not docs:
        return None
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80).split_documents(docs)
    return InMemoryVectorStore.from_documents(chunks, OllamaEmbeddings(model="nomic-embed-text"))


@st.cache_resource
def get_chain():
    llm = init_chat_model("llama3", model_provider="ollama", temperature=0,
                          num_predict=250, keep_alive="30m")
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are the CS201 help desk. Answer the student's question using ONLY the course "
         "text provided. Mention the rule number (for example 'rule 2.2') when you use a rule. "
         "Reply in at most 4 sentences. Do not write code, do not give answers to assignment "
         "questions, and do not add anything that is not in the text."),
        ("human", "Course text:\n{context}\n\nQuestion: {question}"),
    ])
    return prompt | llm | StrOutputParser()


def route(question: str):
    """Decide what to do with a question. Plain code, no LLM.
    Returns (action, context, sources)."""
    q = question.strip().lower().strip("!.? ")
    if q in GREETINGS:
        return "greet", "", []
    if CODE_REQUEST.search(question):
        return "refuse", "", []

    results = get_store().similarity_search_with_score(question, k=3)
    print("scores:", [round(s, 2) for _, s in results], flush=True)
    good = [(d, s) for d, s in results if s >= MIN_SCORE]
    if not good:
        return "escalate", "", []

    context = "\n\n".join(d.page_content for d, _ in good)
    sources = sorted({os.path.basename(d.metadata.get("source", "")) for d, _ in good})
    return "answer", context, sources


# =============================================================================
# MARKING AGENT
# The LLM only DRAFTS marks and reasons from the rubric. Finding the files,
# matching students, lateness, similarity and the word limit are plain code.
# The professor reviews and approves every mark.
# =============================================================================
MAX_WORK_CHARS = 7000
ROLL_IN_TEXT = re.compile(r"(?i)\b(?:cse\s*[/\-_ ]\s*\d{2}\s*[/\-_ ]\s*\d{1,3}|cse\d{3,5}|\d{2}\s*cse\s*\d{1,3})\b")

MARKER_SYSTEM = (
    "You are marking CS201 Assignment 3 for the professor using the MARKING RUBRIC, "
    "ASSIGNMENT BRIEF, and COURSE RULES (e.g., code not in Python 3 gets 0 for that question).\n"
    "Rules:\n"
    "- Judge only what is in STUDENT WORK. Never invent content.\n"
    "- If a question is missing or empty, set attempted to false and marks to 0.\n"
    "- If an unreadable file is listed and the question is missing from text, set marks to null.\n"
    "- marks must not exceed the rubric max for that question.\n"
    "- Keep reason to 1-2 sentences naming the rubric band used.\n"
    'Return ONLY valid JSON with exact lowercase keys q1, q2, q3, q4:\n'
    '{"q1": {"attempted": true, "marks": 0, "max": 5, "reason": "...", "evidence": "..."}, '
    '"q2": {"attempted": true, "marks": 0, "max": 5, "reason": "...", "evidence": "..."}, '
    '"q3": {"attempted": true, "marks": 0, "max": 5, "reason": "...", "evidence": "..."}, '
    '"q4": {"attempted": true, "marks": 0, "max": 5, "reason": "...", "evidence": "..."}}'
)



def list_submission_files() -> list:
    """Every file in submissions/portal, submissions/email_attachments, submissions/whatsapp_drive_link."""
    out = []
    for channel in ("portal", "email_attachments", "whatsapp_drive_link"):
        for root, _, names in os.walk(os.path.join(SUBMISSIONS_ROOT, channel)):
            for f in sorted(names):
                if not f.startswith("."):
                    out.append({"channel": channel, "file": f, "path": os.path.join(root, f)})
    return out


@st.cache_data(show_spinner=False)
def read_file_text(path: str, mtime: float):
    """Lightweight reader for .txt, .py, .md, .csv, .xlsx, .docx, .pdf, and images (via CPU RapidOCR)."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".txt", ".py", ".md", ".csv"):
            with open(path, encoding="utf-8", errors="ignore") as fh:
                return fh.read(), ""

        if ext in (".xlsx", ".xls"):
            sheets = pd.read_excel(path, sheet_name=None)
            parts = [f"=== SHEET: {s} ===\n{df.fillna('').to_csv(index=False)}" for s, df in sheets.items()]
            return "\n\n".join(parts), ""

        if ext == ".docx":
            import docx
            return "\n".join(p.text for p in docx.Document(path).paragraphs), ""

        if ext == ".pdf":
            from pypdf import PdfReader
            text = "\n".join((pg.extract_text() or "") for pg in PdfReader(path).pages)
            if text.strip():
                return text, ""
            ocr = RapidOCR()
            doc = fitz.open(path)
            ocr_pages = []
            for i, page in enumerate(doc, 1):
                pix = page.get_pixmap(dpi=150)
                res, _ = ocr(pix.tobytes("png"))
                if res:
                    ocr_pages.append(f"--- Page {i} ---\n" + "\n".join(line[1] for line in res))
            joined = "\n\n".join(ocr_pages).strip()
            return joined, "" if joined else "Scanned PDF had no readable text"

        if ext in (".jpg", ".jpeg", ".png"):
            ocr = RapidOCR()
            res, _ = ocr(path)
            text = "\n".join(line[1] for line in res) if res else ""
            return text, "" if text.strip() else "Image had no readable text"

    except ImportError as e:
        return "", f"missing library for {ext} ({e})"
    except Exception as e:
        return "", f"could not read file ({e})"
    return "", f"unsupported file type {ext}"



def read_course_text(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        return fh.read()


def identify_from_header(text: str) -> dict:
    """Rule 1.4: every file starts with the student's name and roll number."""
    head = "\n".join([ln for ln in text.splitlines() if ln.strip()][:8])
    for m in ROLL_IN_TEXT.finditer(head):
        res = resolve_student(m.group(0))
        if res["status"] == "matched":
            return res
    for line in head.splitlines():
        cleaned = re.sub(r"(?i)^\s*(name|student)\s*[:\-]\s*", "", line).strip()
        cleaned = re.sub(r"[^A-Za-z .]", " ", cleaned).strip()
        if 2 <= len(cleaned) <= 40 and len(cleaned.split()) <= 4:
            res = resolve_student(cleaned)
            if res["status"] == "matched":
                return res
    return {"status": "unknown", "roll": "", "name": "", "section": "", "candidates": []}


def make_sub(key, roll, student, channel, files, penalty, hours_late, flags, skip) -> dict:
    parts, unreadable = [], []
    for f in files:
        text, note = read_file_text(f["path"], os.path.getmtime(f["path"]))
        if note:
            unreadable.append(f"{f['file']}: {note}")
        if text.strip():
            parts.append((f["file"], text))
    return {
        "key": key, "roll": roll, "student": student, "channel": channel, "files": files,
        "penalty": penalty, "hours_late": hours_late, "flags": list(flags), "skip": skip,
        "unreadable": unreadable,
        "text": "\n\n".join(f"=== FILE: {n} ===\n{t}" for n, t in parts),   # sent to the marker
        "plain": "\n".join(t for _, t in parts),                          # used for similarity / word count
    }


def collect_submissions() -> list:
    """Find every submission, work out whose it is, and attach the lateness. Plain code."""
    files = list_submission_files()
    by_name = {(f["channel"], f["file"].lower()): f for f in files}
    claimed, subs = set(), []

    # 1) Portal: the export says who submitted what and when
    portal = build_portal_table()
    if portal is not None:
        for _, r in portal.iterrows():
            found, flags = [], []
            for n in [x.strip() for x in r["files"].split(";") if x.strip()]:
                f = by_name.get(("portal", n.lower()))
                if f:
                    found.append(f)
                    claimed.add(f["path"])
                else:
                    flags.append(f"{n} is in the portal export but not in submissions/portal")
            if r["notes"]:
                flags.append(r["notes"])
            if r["penalty"] == "Not marked":
                flags.append("More than 72 hours late: not marked (rule 2.2)")
            elif r["penalty"] != "None":
                flags.append(f"{r['hours_late']} hours late, so a {r['penalty']} penalty (extensions not applied yet)")
            subs.append(make_sub(r["submission_id"], r["roll"], r["student"], "portal", found,
                                 r["penalty"], r["hours_late"], flags, "superseded" in r["version"]))

    # 2) Everything else: identify the student from the header inside the file
    groups = {}
    for f in files:
        if f["path"] in claimed:
            continue
        text, _ = read_file_text(f["path"], os.path.getmtime(f["path"]))
        res = identify_from_header(text)
        k = res["roll"] or ("file:" + f["file"])
        groups.setdefault((f["channel"], k), {"res": res, "files": []})["files"].append(f)
    for (channel, k), g in groups.items():
        res, flags = g["res"], []
        skip_channel = False
        if channel == "whatsapp_drive_link":
            flags.append("BLOCKED (Rule 1.3): WhatsApp / Drive links are not accepted channels.")
            skip_channel = True   # Do not auto-mark disallowed channel submissions
        elif channel == "email_attachments":
            flags.append("Arrived by email: counts only if portal was down (Rule 1.2). Check message.")
        else:
            flags.append("Portal file not listed in portal_export.csv")
        flags.append("Submission time unknown, so no late penalty applied")
        if res["status"] != "matched":
            flags.append("Student not identified from file header (Rule 1.4)")
        subs.append(make_sub(f"{channel}:{k}", res["roll"] or "?", res["name"] or "Unmatched", channel,
                             g["files"], "Unknown", "", flags, skip_channel))


    # 3) Same student on more than one channel
    live = [s for s in subs if not s["skip"] and s["roll"] != "?"]
    counts = Counter(s["roll"] for s in live)
    for s in live:
        if counts[s["roll"]] > 1:
            s["flags"].append("This student submitted on more than one channel: check which one counts (rule 2.4)")
    return subs


def find_similar(subs: list) -> dict:
    """Flag pairs of submissions that look almost the same (rule 4.2). Flag only, never penalise."""
    norm = {s["key"]: re.sub(r"\s+", " ", s["plain"].lower())[:5000] for s in subs}
    found = {s["key"]: [] for s in subs}
    for a, b in itertools.combinations(subs, 2):
        ta, tb = norm[a["key"]], norm[b["key"]]
        if len(ta) < 200 or len(tb) < 200 or a["roll"] == b["roll"]:
            continue
        sm = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
        if sm.real_quick_ratio() < 0.8 or sm.quick_ratio() < 0.8:
            continue
        ratio = sm.ratio()
        if ratio >= 0.8:
            found[a["key"]].append(f"{b['student']} ({ratio:.0%})")
            found[b["key"]].append(f"{a['student']} ({ratio:.0%})")
    return {k: ("Very similar to " + ", ".join(v) + ": the professor decides (rule 4.2)") if v else ""
            for k, v in found.items()}


def q1_word_adjustment(text: str):
    """Rule 3.3: Question 1 has a 200-word limit; over it loses 3 marks. Returns (delta, note)."""
    parts = re.split(r"(?im)^\s*(?:#+\s*)?(?:question|q)\s*\.?\s*([1-4])\b[\s.:)\-]*", text)
    answers = {int(parts[i]): parts[i + 1] for i in range(1, len(parts) - 1, 2)}
    if 1 not in answers:
        return 0, "Q1 heading not found, so the 200-word limit was not checked"
    words = len(answers[1].split())
    if words > 200:
        return -3, f"Q1 has about {words} words, over the 200-word limit: -3 marks (rule 3.3)"
    return 0, ""


def _num(x):
    try:
        return None if x is None or x == "" else float(x)
    except (TypeError, ValueError):
        return None


def _find_q_dicts(obj, found=None):
    """Recursively find q1..q4 dicts anywhere in the model's JSON (nested dicts, lists, or '1'..'4')."""
    if found is None:
        found = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            norm_k = re.sub(r"^(?:question|q)?\s*\.?\s*([1-4])$", r"q\1", str(k).strip().lower())
            if norm_k in QCOLS and isinstance(v, dict):
                found[norm_k] = v
            else:
                _find_q_dicts(v, found)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                q_id = str(item.get("question") or item.get("id") or item.get("q") or "").strip().lower()
                norm_k = re.sub(r"^(?:question|q)?\s*\.?\s*([1-4])$", r"q\1", q_id)
                if norm_k in QCOLS:
                    found[norm_k] = item
                else:
                    _find_q_dicts(item, found)
    return found


def parse_marking(raw: str):
    """Turn the model's JSON reply into {'q1': {...}, ...}. Returns (result, note)."""
    print("RAW MARKER OUTPUT:", raw, flush=True)
    data = None
    try:
        data = json.loads(raw)
    except ValueError:
        m = re.search(r"\{.*\}", raw or "", re.S)
        if m:
            try:
                data = json.loads(m.group(0))
            except ValueError:
                data = None
    if not isinstance(data, (dict, list)):
        return None, "The marker's reply was not valid JSON: mark by hand"

    qs = _find_q_dicts(data)
    out, missing = {}, []
    for q in QCOLS:
        item = qs.get(q)
        if not isinstance(item, dict):
            out[q] = {"attempted": None, "marks": None, "max": None,
                      "reason": "The marker did not return this question", "evidence": ""}
            missing.append(q.upper())
            continue
        item = {str(k).strip().lower(): v for k, v in item.items()}
        marks = _num(item.get("marks") if "marks" in item else item.get("score"))
        mx = _num(item.get("max") if "max" in item else item.get("max_marks"))
        if marks is not None:
            marks = max(marks, 0.0) if mx is None else min(max(marks, 0.0), mx)
        elif item.get("attempted") is False:
            marks = 0.0
        out[q] = {"attempted": item.get("attempted"), "marks": marks, "max": mx,
                  "reason": str(item.get("reason", "")), "evidence": str(item.get("evidence", ""))}
    note = f"No answer returned for {', '.join(missing)} (raw: {raw[:150]})" if missing else ""
    return out, note




def penalty_percent(penalty) -> float:
    p = str(penalty).strip().lower()
    if p.endswith("%"):
        try:
            return float(p[:-1])
        except ValueError:
            return 0.0
    return 100.0 if p == "not marked" else 0.0


def total_and_final(marks: list, penalty):
    vals = [float(m) for m in marks if m is not None and not pd.isna(m) and m != ""]
    if not vals:
        return None, None
    total = round(sum(vals), 1)
    return total, round(total * (1 - penalty_percent(penalty) / 100), 1)


def _fmt(x) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "?"
    return str(int(x)) if float(x) == int(float(x)) else str(x)


def mark_submission(sub: dict, ask) -> dict:
    """Mark one submission. `ask(system, human)` returns the model's raw reply."""
    brief, rubric, rules = (read_course_text(f) for f in (BRIEF_FILE, RUBRIC_FILE, RULES_FILE))
    work = sub["text"][:MAX_WORK_CHARS]
    flags = list(sub["flags"])
    if len(sub["text"]) > MAX_WORK_CHARS:
        flags.append("Long submission: only the first part was sent to the marker")

    if work.strip():
        human = (
            f"ASSIGNMENT BRIEF:\n{brief}\n\nMARKING RUBRIC (csv):\n{rubric}\n\n"
            f"COURSE RULES:\n{rules}\n\nSTUDENT WORK:\n{work}\n\n"
            "FILES YOU CANNOT READ: " + ("; ".join(sub["unreadable"]) or "none")
        )
        result, note = parse_marking(ask(MARKER_SYSTEM, human))
    else:
        result, note = None, "No readable text in this submission: mark by hand"
    if note:
        flags.append(note)
    flags += ["Could not read " + u for u in sub["unreadable"]]

    blank = {"attempted": None, "marks": None, "max": None, "reason": "Not marked by the system", "evidence": ""}
    q = {k: (result[k] if result else dict(blank)) for k in QCOLS}

    adjustments = ""
    delta, adj_note = q1_word_adjustment(sub["plain"]) if sub["plain"].strip() else (0, "")
    if delta and q["q1"]["marks"] is not None:
        q["q1"]["marks"] = max(0.0, q["q1"]["marks"] + delta)
        adjustments = adj_note
    elif adj_note:
        flags.append(adj_note)

    total, final = total_and_final([q[k]["marks"] for k in QCOLS], sub["penalty"])
    why = "  ".join(f"Q{i} ({_fmt(q[k]['marks'])}/{_fmt(q[k]['max'])}): {q[k]['reason']}"
                    for i, k in enumerate(QCOLS, 1))
    needs_human = bool(sub["unreadable"]) or sub["roll"] == "?" or result is None
    return {
        "key": sub["key"], "roll": sub["roll"], "student": sub["student"], "channel": sub["channel"],
        "files": "; ".join(f["file"] for f in sub["files"]),
        **{k: ("" if q[k]["marks"] is None else q[k]["marks"]) for k in QCOLS},
        "adjustments": adjustments, "penalty": sub["penalty"],
        "total": "" if total is None else total, "final": "" if final is None else final,
        "similarity": "", "why": why, "flags": "; ".join(flags),
        "status": "Needs human check" if needs_human else "Draft",
        "approved": "False", "details": json.dumps(q),
    }


@st.cache_resource
def get_marker_llm():
    # Bigger context window than the chatbot: the brief, rubric, rules and the work all go in one prompt
    return init_chat_model(MARKER_MODEL, model_provider="ollama", temperature=0, format="json",
                           num_ctx=8192, num_predict=1500, keep_alive="30m")


def run_marking(subs: list, remark: bool):
    marks = load_table(MARKS_FILE, MARK_COLS)
    live = [s for s in subs if not s["skip"]]
    sims = find_similar(live)
    todo = [s for s in live if remark or s["key"] not in set(marks["key"])]
    failed = False

    if todo:
        llm = get_marker_llm()
        ask = lambda system, human: llm.invoke([("system", system), ("human", human)]).content
        bar = st.progress(0.0, text="Starting...")
        for i, s in enumerate(todo):
            bar.progress(i / len(todo), text=f"Marking {s['student']} ({i + 1} of {len(todo)})")
            try:
                row = mark_submission(s, ask)
            except Exception as e:
                st.error(f"Stopped at {s['student']}: {e}. Is Ollama running?")
                failed = True
                break
            row["similarity"] = sims.get(s["key"], "")
            marks = pd.concat([marks[marks["key"] != s["key"]], pd.DataFrame([row])], ignore_index=True)
            save_table(marks, MARKS_FILE)    # saved after every student, so you can stop and resume

    if not marks.empty:                      # refresh the similarity column on every row
        marks["similarity"] = [sims.get(k, old) for k, old in zip(marks["key"], marks["similarity"])]
        save_table(marks, MARKS_FILE)
    if not failed:
        st.session_state["flash"] = f"Marked {len(todo)} submission(s)."
        st.rerun()


def render_marks_tab():
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    for f in (BRIEF_FILE, RUBRIC_FILE):
        if not os.path.exists(f):
            st.error(f"Missing {f}")
            return
    subs = collect_submissions()
    if not subs:
        st.warning(f"No files found in {SUBMISSIONS_ROOT} (expected the folders portal, "
                   "email_attachments and whatsapp_drive_link).")
        return
    by_key = {s["key"]: s for s in subs}

    with st.expander(f"Submissions found ({len(subs)})"):
        st.dataframe(pd.DataFrame([{
            "key": s["key"], "student": s["student"], "channel": s["channel"],
            "files": "; ".join(f["file"] for f in s["files"]), "penalty": s["penalty"],
            "will be marked": "no (replaced by a later version)" if s["skip"] else "yes",
            "flags": "; ".join(s["flags"]),
        } for s in subs]), hide_index=True)

    c1, c2 = st.columns([1, 3])
    remark = c2.checkbox("Re-mark everything (this replaces earlier marks and your edits)")
    if c1.button("Mark submissions"):
        run_marking(subs, remark)
    st.caption("The marks below are drafts written by the model from rubric.csv. Late penalties come from the "
               "deadline only: extensions are not applied yet. Edit any mark and tick Approved when you agree.")

    marks = load_table(MARKS_FILE, MARK_COLS)
    if marks.empty:
        st.info("No marks yet. Click 'Mark submissions'.")
        return

    df = marks.copy()
    for c in QCOLS + ["total", "final"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["approved"] = df["approved"].str.lower() == "true"
    show = ["student", "roll", "channel", "q1", "q2", "q3", "q4", "penalty", "total", "final",
            "status", "approved", "why", "similarity", "flags", "adjustments", "key"]
    config = {c: st.column_config.NumberColumn(c.upper(), min_value=0.0, step=0.5) for c in QCOLS}
    config["approved"] = st.column_config.CheckboxColumn("Approved")
    edited = st.data_editor(df[show], hide_index=True, key="marks_editor", column_config=config,
                            disabled=[c for c in show if c not in QCOLS + ["approved"]])
    if st.button("Save changes"):
        out = marks.set_index("key")
        for _, r in edited.iterrows():
            k = r["key"]
            for c in QCOLS:
                out.at[k, c] = "" if pd.isna(r[c]) else r[c]
            total, final = total_and_final([r[c] for c in QCOLS], out.at[k, "penalty"])
            out.at[k, "total"] = "" if total is None else total
            out.at[k, "final"] = "" if final is None else final
            approved = bool(r["approved"])
            out.at[k, "approved"] = str(approved)
            if approved:
                out.at[k, "status"] = "Approved"
            elif out.at[k, "status"] == "Approved":
                out.at[k, "status"] = "Draft"
        save_table(out.reset_index(), MARKS_FILE)
        st.session_state["flash"] = "Saved."
        st.rerun()


    st.divider()
    st.markdown("**Export Grade Sheet**")
    export_cols = ["roll", "student", "channel", "q1", "q2", "q3", "q4",
                   "adjustments", "penalty", "total", "final", "status"]
    exp_df = marks[export_cols].fillna("")

    def build_marks_pdf(df_to_export: pd.DataFrame) -> bytes:
        pdf = FPDF(orientation="L", unit="mm", format="A4")
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 10, "CS201 Assignment 3 - Final Grade Sheet", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=8)
        col_widths = [24, 38, 28, 12, 12, 12, 12, 32, 18, 15, 15, 32]
        for col, w in zip(df_to_export.columns, col_widths):
            pdf.cell(w, 7, str(col).upper(), border=1)
        pdf.ln()
        for _, r in df_to_export.iterrows():
            for col, w in zip(df_to_export.columns, col_widths):
                pdf.cell(w, 6, str(r[col])[:22], border=1)
            pdf.ln()
        return bytes(pdf.output())

    c_csv, c_xlsx, c_pdf = st.columns(3)
    c_csv.download_button(
        "⬇ Export CSV",
        exp_df.to_csv(index=False).encode("utf-8"),
        file_name="assignment3_marks.csv",
        mime="text/csv",
    )

    xlsx_buf = io.BytesIO()
    with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
        exp_df.to_excel(writer, index=False, sheet_name="Marks")
    c_xlsx.download_button(
        "⬇ Export Excel (.xlsx)",
        xlsx_buf.getvalue(),
        file_name="assignment3_marks.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    c_pdf.download_button(
        "⬇ Export PDF",
        build_marks_pdf(exp_df),
        file_name="assignment3_marks.pdf",
        mime="application/pdf",
    )

    # ---- Why did they get these marks? -----------------------------------------
    st.divider()
    st.markdown("**Why these marks? Check a submission**")
    labels = [f"{r['student']} ({r['roll']}) | {r['key']}" for _, r in marks.iterrows()]
    key = st.selectbox("Student", labels).split(" | ")[-1]
    row = marks[marks["key"] == key].iloc[0]
    try:
        details = json.loads(row["details"]) if row["details"] else {}
    except ValueError:
        details = {}

    for i, q in enumerate(QCOLS, 1):
        d = details.get(q, {})
        st.markdown(f"**Q{i}: {_fmt(d.get('marks'))} / {_fmt(d.get('max'))}**")
        st.write(d.get("reason", ""))
        if d.get("evidence"):
            st.caption("From the student's work: " + str(d["evidence"]))
    if row["adjustments"]:
        st.info(row["adjustments"])
    if row["similarity"]:
        st.warning(row["similarity"])
    for fl in [x for x in row["flags"].split("; ") if x]:
        st.write("⚠️ " + fl)

    st.markdown("**Submission files**")
    sub = by_key.get(key)
    if sub is None:
        st.caption("The files for this submission are no longer in the submissions folder.")
    for f in (sub["files"] if sub else []):
        with open(f["path"], "rb") as fh:
            st.download_button(f"⬇ {f['file']}  ({f['channel']})", fh.read(), file_name=f["file"],
                               key=f"dl_{key}_{f['file']}")
        if f["file"].lower().endswith((".jpg", ".jpeg", ".png")):
            st.image(f["path"], caption=f["file"])
        else:
            text, _ = read_file_text(f["path"], os.path.getmtime(f["path"]))
            if text.strip():
                with st.expander(f"Preview: {f['file']}"):
                    st.code(text[:4000])


def show_messages(recipient: str):
    """Messages students sent directly. recipient is 'TA' or 'Professor'."""
    mdf = load_table(MESSAGES_FILE, MESSAGE_COLS)
    mdf = mdf[mdf["recipient"].replace("", "TA") == recipient]
    if mdf.empty:
        st.caption("No messages yet.")
        return
    matches = [match_message(r) for _, r in mdf.iterrows()]
    view = mdf.copy()
    view.insert(2, "matched_student", [m[0] for m in matches])
    view["check"] = [m[1] for m in matches]
    st.dataframe(
        view[["id", "sent_at", "matched_student", "name", "roll", "email", "platform", "to",
              "topic", "message", "check", "status"]].iloc[::-1],
        hide_index=True,
    )


seed_questions()   # makes sure the 8 already-asked questions are in the TA's table

# =============================================================================
# Tabs
# =============================================================================
tab_prof, tab_ta, tab_student = st.tabs(["🎓 Professor", "📋 Teaching Faculty", "📖 Student"])

# ---- Professor (dummy) ------------------------------------------------------
with tab_prof:
    st.subheader("Professor")
    p_marks, p_msgs = st.tabs(["Marks & review", "Messages"])
    with p_marks:
        render_marks_tab()
    with p_msgs:
        st.caption("Messages students sent to Prof. S. Mitra.")
        show_messages("Professor")

# ---- Teaching Faculty -------------------------------------------------------
with tab_ta:
    st.subheader("Teaching Faculty")
    t_questions, t_subs, t_msgs = st.tabs(["Student questions", "Submissions", "Messages & extensions"])

    # 1) Questions: already asked + new ones from the chatbot, with a reply box
    with t_questions:
        qdf = load_table(QUESTIONS_FILE, QUESTION_COLS)
        if qdf.empty:
            st.caption("No questions yet.")
        else:
            view = qdf.drop(columns=["roll"])
            view.insert(3, "matched_student",
                        [describe_match(match_for_question(r)) for _, r in qdf.iterrows()])
            st.dataframe(view, hide_index=True)

            open_q = qdf[qdf["status"] == "Open"]
            if open_q.empty:
                st.success("All questions answered.")
            else:
                with st.form("reply_form", clear_on_submit=True):
                    labels = [f"#{r['id']} | {r['student']} | {r['question']}" for _, r in open_q.iterrows()]
                    pick = st.selectbox("Question to answer", labels)
                    reply = st.text_area("Your reply")
                    if st.form_submit_button("Send reply") and reply.strip():
                        reply_to_question(pick.split(" | ")[0].lstrip("#"), reply.strip())
                        st.rerun()

    # 2) Submissions: full portal data matched to the class list, plus a drop box for other channels
    with t_subs:
        st.markdown("**Portal submissions** (portal_export.csv matched to class_list.csv)")
        portal = build_portal_table()
        if portal is None:
            st.warning(f"Could not find {PORTAL_FILE}")
        else:
            st.caption(
                "Hours late are counted from the deadline (27 Nov 2026, 23:59 IST) using rule 2.2. "
                "Extensions from messages are not applied yet (rule 2.3)."
            )
            st.dataframe(portal, hide_index=True)

        st.divider()
        st.markdown("**Other channels** (email, WhatsApp, ...). Drop the files here, they are filed under the student's roll number.")
        with st.form("upload_form", clear_on_submit=True):
            who = st.text_input("Student (name, roll number or college email)")
            channel = st.selectbox("Channel it arrived by", ["Email", "WhatsApp / Drive link", "Portal", "Other"])
            c1, c2 = st.columns(2)
            d = c1.date_input("Received date", value=datetime.now().date())
            t = c2.time_input("Received time (IST)", value=datetime.now().time().replace(second=0, microsecond=0))
            files = st.file_uploader("Drop files here", accept_multiple_files=True)
            if st.form_submit_button("Save files"):
                me = resolve_student(who)
                if me["status"] == "ambiguous":
                    st.error("More than one student matches: " + ", ".join(me["candidates"]) + ". Type the roll number.")
                elif me["status"] == "unknown":
                    st.error("No student in class_list.csv matches that.")
                elif not files:
                    st.error("Add at least one file.")
                else:
                    received = datetime.combine(d, t).strftime("%Y-%m-%d %H:%M")
                    n = save_submission(me, channel, received, files)
                    st.success(f"Saved {n} file(s) for {me['name']} ({me['roll']}).")

        log = load_table(SUBMISSIONS_FILE, SUBMISSION_COLS)
        st.dataframe(with_lateness(log, "received_at"), hide_index=True)

        # Who has not submitted through any channel we know about?
        cl = load_class_list()
        done = set(log["roll"])
        if portal is not None:
            done |= set(portal["roll"])
        missing = cl[~cl["roll_no"].isin(done)][["roll_no", "name", "section"]]
        with st.expander(f"Students with no submission on record ({len(missing)})"):
            st.dataframe(missing, hide_index=True)

    # 3) Messages students sent to the TA
    # 3) Messages & extensions: view messages, grant extensions, or forward to Professor via TA
    # 3) Messages students sent to the TA
    with t_msgs:
        st.caption("A request is not an extension until the TA or professor grants it in writing (rule 2.3). "
                   "Tracking who granted what comes next.")
        show_messages("TA")

        mdf = load_table(MESSAGES_FILE, MESSAGE_COLS)
        ta_msgs = mdf[mdf["recipient"].replace("", "TA") == "TA"]

        if not ta_msgs.empty:
            st.divider()
            st.markdown("**Forward a message to Prof. S. Mitra (via TA)**")
            with st.form("forward_prof_form", clear_on_submit=True):
                msg_labels = [
                    f"#{r['id']} | {r['name']} ({r['topic']}) | {str(r['message'])[:50]}..."
                    for _, r in ta_msgs.iterrows()
                ]
                pick = st.selectbox("Select message to forward", msg_labels)
                ta_note = st.text_area(
                    "TA note for Prof. S. Mitra",
                    placeholder="e.g., Checked student's details. Forwarding for professor approval."
                )

                if st.form_submit_button("Forward to Professor"):
                    msg_id = pick.split(" | ")[0].lstrip("#")
                    row = ta_msgs[ta_msgs["id"] == msg_id].iloc[0]

                    forwarded_text = (
                        f"[Forwarded by TA] {row['message']}\n\n"
                        f"--- TA Note ---\n{ta_note.strip() or 'Forwarded for review.'}"
                    )

                    # 1. Save a copy to messages.csv routed to "Professor" so it appears in Professor -> Messages
                    add_message(
                        name=row["name"],
                        roll=row["roll"],
                        email=row["email"],
                        platform=row["platform"],
                        topic=f"[Via TA] {row['topic']}",
                        message=forwarded_text,
                        to=STAFF["Professor"],
                        recipient="Professor",
                    )

                    # 2. Mark the TA's original row as forwarded
                    full_df = load_table(MESSAGES_FILE, MESSAGE_COLS)
                    full_df.loc[full_df["id"] == msg_id, "status"] = "Forwarded to Professor"
                    save_table(full_df, MESSAGES_FILE)

                    st.success(f"Message #{msg_id} forwarded to Prof. S. Mitra.")
                    st.rerun()



# ---- Student ----------------------------------------------------------------
with tab_student:
    st.subheader("Student")

    section = st.radio(
        "What would you like to do?",
        ["💬 Ask the help desk (chatbot)", "✉️ Message the TA directly"],
        horizontal=True,
        key="student_section",
    )

    if section.startswith("💬"):
        try:
            store = get_store()
        except Exception as e:
            store = None
            st.error(f"The help desk could not start. Is Ollama running? ({e})")
        else:
            if store is None:
                st.warning(f"Could not find {STUDENT_SOURCES} in: {DOCS_FOLDER}")

        if store is not None:
            # keep the typed name when the student switches to the other section and back
            if "student_name_input" not in st.session_state:
                st.session_state["student_name_input"] = st.session_state.get("saved_name", "")
            who = st.text_input("Your name, roll number or college email", key="student_name_input")
            st.session_state["saved_name"] = who
            me = resolve_student(who)

            if not who.strip():
                st.info("Enter your name, roll number or college email to start.")
            elif me["status"] == "ambiguous":
                st.warning("More than one student matches: " + ", ".join(me["candidates"])
                           + ". Please type your roll number or college email.")
            elif me["status"] == "unknown":
                st.error("I couldn't find you in the class list. Try your full name, roll number or college email.")
            else:
                st.caption(f"Signed in as {me['name']} ({me['roll']})")

                # This student's own chat (other students keep theirs, hidden until selected)
                chat = st.session_state.chats.setdefault(me["roll"], [])

                for m in chat:                                    # show earlier messages
                    with st.chat_message(m["role"]):
                        st.write(m["content"])
                        if m.get("sources"):
                            st.caption("Sources: " + ", ".join(m["sources"]))

                question = st.chat_input("Ask your queries")
                if question:
                    chat.append({"role": "user", "content": question})
                    with st.chat_message("user"):
                        st.write(question)

                    action, context, sources = route(question)
                    with st.chat_message("assistant"):
                        if action in FIXED:
                            reply = FIXED[action]
                            st.write(reply)
                        else:
                            reply = st.write_stream(
                                get_chain().stream({"context": context, "question": question})
                            )
                            st.caption("Sources: " + ", ".join(sources))

                    if action == "escalate":
                        add_question(me["roll"], me["name"], question)    # goes to the TA tab
                    chat.append({"role": "assistant", "content": reply, "sources": sources})

                # Replies written by the TA for THIS student's questions
                st.divider()
                st.markdown("**Your questions to the TA**")
                st.button("Refresh replies")
                qdf = load_table(QUESTIONS_FILE, QUESTION_COLS)
                mine = qdf[[match_for_question(r)["roll"] == me["roll"] for _, r in qdf.iterrows()]]
                if mine.empty:
                    st.caption("None yet.")
                else:
                    st.dataframe(mine[["asked_at", "question", "status", "reply"]], hide_index=True)

    else:
        st.markdown("Send a message directly to the TA or the professor.")
        m_platform = st.selectbox("Platform you are writing from",
                                  ["Portal", "Email", "WhatsApp", "In person", "Other"], key="m_platform")
        with st.form("message_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            m_name = c1.text_input("Your name")
            m_roll = c2.text_input("Roll number (optional)")
            m_email = c1.text_input("Your college email")
            m_to = ""
            if m_platform == "Email":
                m_to = c2.text_input(
                    "To", placeholder=STAFF["TA"],
                    help="Ritam Bose <ritam.bose@example.edu> goes to the TA, "
                         "Prof. S. Mitra <s.mitra@example.edu> goes to the professor.")
            else:
                c2.caption("This message goes to the TA.")
            m_topic = st.selectbox("Request type", ["Extension request", "Excuse for late or missing work",
                                                    "Submission problem", "Question for the TA", "Other"])
            via_ta = st.checkbox("Ask TA to forward this to Prof. S. Mitra")
            m_text = st.text_area("Message")
            if st.form_submit_button("Send"):
                # If "via TA" is checked, route to TA first even on Email
                effective_to = STAFF["TA"] if (via_ta and m_platform == "Email") else m_to
                recipient, err = route_recipient(m_platform, effective_to)
                if not m_name.strip() or not m_text.strip():
                    st.error("Please enter your name and a message.")
                elif err:
                    st.error(err)
                else:
                    final_topic = f"{m_topic} (Request forward to Prof)" if via_ta else m_topic
                    add_message(m_name, m_roll, m_email, m_platform, final_topic, m_text, effective_to, recipient)
                    if via_ta:
                        st.success("Message sent to the TA with a request to forward to the professor.")
                    else:
                        st.success("Message sent to the " + ("professor." if recipient == "Professor" else "TA."))

