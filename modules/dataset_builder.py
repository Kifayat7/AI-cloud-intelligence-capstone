"""Builds the labelled SYNTHETIC document dataset (Invoice, Resume, Receipt, Application Form).

Each document is assembled from templates with random names, amounts, dates and wording.
To keep the task realistic, documents share many generic fields (name, phone, date, total),
some documents are missing their most telling lines, some contain misleading lines from other
types, and some text has OCR-style character errors.

This is teaching data, not real documents. Scores measured on it will usually be higher than
scores on real scanned documents.
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path

from config.settings import DOC_CATEGORIES, TEST_CSV, TRAIN_CSV

FIRST = ["Ali", "Sara", "John", "Maria", "Ahmed", "Fatima", "David", "Emma", "Omar", "Ayesha", "Daniel", "Zara",
         "Hassan", "Linda", "Usman", "Priya", "Michael", "Hina", "Robert", "Noor", "Bilal", "Sophia"]
LAST = ["Khan", "Smith", "Ahmed", "Johnson", "Malik", "Brown", "Raza", "Williams", "Sheikh", "Davis", "Iqbal",
        "Wilson", "Hussain", "Taylor", "Chaudhry", "Anderson", "Siddiqui", "Martin", "Butt", "Clark"]
COMPANIES = ["ABC Company", "Nova Traders", "BlueSky Solutions", "Prime Logistics", "Green Valley Foods",
             "Techwave Systems", "Metro Supplies", "Delta Engineering", "Sunrise Pharma", "Orbit Digital",
             "Crescent Textiles", "Apex Consulting", "Pioneer Hardware", "Silverline Media"]
STREETS = ["Main Street", "Park Avenue", "Market Road", "Station Road", "Lake View", "Garden Town", "Mall Road",
           "Canal Street", "University Road", "Airport Road"]
CITIES = ["Karachi", "Lahore", "Islamabad", "London", "Dubai", "Toronto", "Sydney", "Singapore", "Boston", "Berlin"]
PRODUCTS = ["Cloud consulting", "Web hosting", "Office chairs", "Printer ink", "Laptop repair", "Software license",
            "Network cables", "Training session", "Paper reams", "Monitor stand", "Support plan", "Data backup",
            "Security audit", "Maintenance fee", "Delivery charge"]
GROCERY = ["Milk 1L", "Bread", "Eggs dozen", "Rice 5kg", "Coffee beans", "Orange juice", "Chicken", "Tomatoes",
           "Cooking oil", "Bananas", "Yogurt", "Sugar 2kg", "Tea bags", "Pasta", "Cheese"]
JOBS = ["Software Engineer", "Data Analyst", "Accountant", "Project Manager", "Sales Executive", "Graphic Designer",
        "Network Administrator", "Marketing Officer", "Teacher", "Mechanical Engineer", "HR Officer"]
DEGREES = ["BSc Computer Science", "MBA", "BCom", "BA Economics", "MSc Data Science", "BE Electrical Engineering",
           "Diploma in IT", "BBA"]
UNIVERSITIES = ["City University", "National University", "Greenfield University", "Riverside College",
                "Metropolitan Institute", "Central University"]
SKILLS = ["Python", "SQL", "Excel", "Communication", "Leadership", "Project planning", "Java", "Teamwork",
          "Photoshop", "Networking", "Accounting", "Public speaking", "Machine learning", "Customer service"]
FORM_TYPES = ["Admission", "Job", "Scholarship", "Loan", "Membership", "Visa", "Account Opening", "Passport"]

GENERIC_TAILS = ["Page 1 of 1", "Please keep a copy for your records.", "Contact us for any questions.",
                 "Thank you.", "Authorized signature", "Powered by OfficeSoft", "Printed on recycled paper"]


def _name(r): return f"{r.choice(FIRST)} {r.choice(LAST)}"
def _phone(r): return r.choice(["+92", "+1", "+44", "0"]) + " " + " ".join(str(r.randint(100, 999)) for _ in range(3))
def _email(r, name): return f"{name.lower().replace(' ', '.')}@{r.choice(['mail.com', 'example.org', 'company.net'])}"
def _addr(r): return f"{r.randint(1, 999)} {r.choice(STREETS)}, {r.choice(CITIES)}"
def _money(r, lo=5, hi=900): return f"{r.uniform(lo, hi):,.2f}"


def _date(r):
    d, m, y = r.randint(1, 28), r.randint(1, 12), r.randint(2022, 2026)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    return r.choice([f"{d:02d}/{m:02d}/{y}", f"{d:02d}-{m:02d}-{y}", f"{y}-{m:02d}-{d:02d}", f"{d} {months[m - 1]} {y}"])


# --------------------------------------------------------------------------- templates
def make_invoice(r: random.Random) -> list[tuple[str, bool]]:
    """Returns lines as (text, is_cue). Cue lines are the ones that most clearly identify the type."""
    cust = _name(r)
    lines = [(r.choice(["INVOICE", "TAX INVOICE", "Invoice", "SALES INVOICE"]), True),
             (r.choice(COMPANIES), False),
             (f"Invoice No: {r.choice(['INV', 'INV-', 'IN'])}{r.randint(100, 99999)}", True),
             (f"Date: {_date(r)}", False),
             (f"Due Date: {_date(r)}", True),
             (f"Bill To: {cust}", True),
             (_addr(r), False)]
    if r.random() < 0.5: lines.append((f"Phone: {_phone(r)}", False))
    if r.random() < 0.4: lines.append((f"Email: {_email(r, cust)}", False))
    if r.random() < 0.3: lines.append((f"PO Number: PO{r.randint(1000, 9999)}", True))
    lines.append(("Description Qty Unit Price Amount", True))
    subtotal = 0.0
    for _ in range(r.randint(1, 5)):
        qty, price = r.randint(1, 10), r.uniform(10, 500)
        subtotal += qty * price
        lines.append((f"{r.choice(PRODUCTS + GROCERY[:8])} {qty} {price:,.2f} {qty * price:,.2f}", False))
    lines.append((f"Subtotal: {subtotal:,.2f}", False))
    lines.append((f"{r.choice(['Tax', 'VAT', 'GST'])} {r.choice([5, 10, 15, 17])}%: {subtotal * .1:,.2f}", False))
    lines.append((f"{r.choice(['Total Due', 'Amount Due', 'Total', 'Balance Due'])}: ${subtotal * 1.1:,.2f}", False))
    lines.append((r.choice(["Payment terms: Net 30", "Payment due within 14 days", "Please remit payment by the due date"]), True))
    if r.random() < 0.4: lines.append((f"Bank: {r.choice(['HBL', 'Barclays', 'Chase'])} Account {r.randint(10**9, 10**10)}", False))
    return lines


def make_receipt(r: random.Random) -> list[tuple[str, bool]]:
    lines = [(r.choice(COMPANIES + ["Corner Mart", "Daily Fresh", "City Pharmacy", "Quick Bites Cafe"]), False),
             (_addr(r), False),
             (f"Receipt #{r.randint(1000, 999999)}", True),
             (f"{_date(r)} {r.randint(8, 21):02d}:{r.randint(0, 59):02d}", False)]
    if r.random() < 0.7: lines.append((f"Cashier: {r.choice(FIRST)}", True))
    if r.random() < 0.5: lines.append((f"Store #{r.randint(1, 300)} Terminal {r.randint(1, 9)}", True))
    total = 0.0
    for _ in range(r.randint(2, 9)):
        price = r.uniform(0.8, 40)
        total += price
        lines.append((f"{r.choice(GROCERY + PRODUCTS)} {price:.2f}", False))
    lines.append((f"Subtotal {total:.2f}", False))
    lines.append((f"Tax {total * .08:.2f}", False))
    lines.append((f"TOTAL {total * 1.08:.2f}", False))
    pay = r.choice(["Cash", "VISA ****%04d" % r.randint(0, 9999), "Mastercard ****%04d" % r.randint(0, 9999), "Debit card"])
    lines.append((f"Paid by: {pay}", True))
    if pay == "Cash": lines.append((f"Change {r.uniform(0, 20):.2f}", True))
    lines.append((r.choice(["Thank you for shopping with us!", "Thanks, come again!", "Have a nice day"]), True))
    if r.random() < 0.4: lines.append(("Returns accepted within 14 days with receipt", True))
    return lines


def make_resume(r: random.Random) -> list[tuple[str, bool]]:
    name = _name(r)
    lines = [(name, False), (f"{r.choice(CITIES)} | {_phone(r)} | {_email(r, name)}", False)]
    if r.random() < 0.6:
        lines.append((r.choice(["Objective", "Professional Summary", "Career Objective"]), True))
        lines.append((f"Motivated {r.choice(JOBS).lower()} with {r.randint(1, 15)} years of experience seeking growth opportunities.", True))
    lines.append(("Work Experience", True))
    for _ in range(r.randint(1, 3)):
        y = r.randint(2010, 2022)
        lines.append((f"{r.choice(JOBS)}, {r.choice(COMPANIES)}, {y} - {y + r.randint(1, 4)}", True))
        lines.append((f"Responsible for {r.choice(['reporting', 'client communication', 'team coordination', 'system maintenance', 'budgeting'])} and {r.choice(['training juniors', 'process improvement', 'delivering projects on time'])}.", False))
    lines.append(("Education", True))
    lines.append((f"{r.choice(DEGREES)}, {r.choice(UNIVERSITIES)}, {r.randint(2005, 2022)}", True))
    if r.random() < 0.25: lines.append((f"Address: {_addr(r)}", False))
    if r.random() < 0.2: lines.append((f"Date of Birth: {_date(r)}", False))
    lines.append(("Skills", True))
    lines.append((", ".join(r.sample(SKILLS, r.randint(3, 7))), False))
    if r.random() < 0.5: lines.append(("References available upon request", True))
    if r.random() < 0.3: lines.append((f"Languages: {', '.join(r.sample(['English', 'Urdu', 'Arabic', 'French', 'German'], 2))}", False))
    return lines


def make_form(r: random.Random) -> list[tuple[str, bool]]:
    kind = r.choice(FORM_TYPES)
    name = _name(r)
    lines = [(f"{kind} Application Form", True), (r.choice(COMPANIES + UNIVERSITIES), False),
             ("Please fill in block letters", True),
             (f"Applicant Name: {name}", True),
             (f"Father's Name: {_name(r)}", True),
             (f"Date of Birth: {_date(r)}", True),
             (f"Gender: {r.choice(['Male', 'Female'])}", False),
             (f"ID Number: {r.randint(10000, 99999)}-{r.randint(1000000, 9999999)}-{r.randint(0, 9)}", True),
             (f"Address: {_addr(r)}", False),
             (f"Phone: {_phone(r)}", False)]
    if r.random() < 0.6: lines.append((f"Email: {_email(r, name)}", False))
    if r.random() < 0.6: lines.append((f"Qualification: {r.choice(DEGREES)}", False))
    if r.random() < 0.5: lines.append(("Please tick the appropriate box: [ ] Yes [ ] No", True))
    lines.append(("Declaration: I hereby declare that the information given above is true and correct.", True))
    lines.append(("Applicant Signature: ____________", True))
    lines.append((f"Date: {_date(r)}", False))
    if r.random() < 0.5: lines.append(("For office use only", True))
    return lines


MAKERS = {"Invoice": make_invoice, "Receipt": make_receipt, "Resume": make_resume, "Application Form": make_form}
MISLEADING = {  # lines borrowed from other types
    "Invoice": ["Thank you for your business", "Cashier: Office", "Signature: ____________", "Name: " ],
    "Receipt": ["Invoice copy", "Total Due: 0.00", "Signature: ____________", "Date of purchase"],
    "Resume": ["Application for the post of Manager", "Date: 2024", "Signature: ____________", "Total experience: 6 years"],
    "Application Form": ["Name: ____________", "Total fee: 5000", "Receipt No: ____", "Resume attached", "Skills: see attached"],
}


def _ocr_noise(text: str, r: random.Random, rate: float) -> str:
    swaps = {"O": "0", "0": "O", "l": "1", "1": "l", "S": "5", "e": "c", "a": "o", "i": "l"}
    return "".join(swaps[c] if c in swaps and r.random() < rate else c for c in text)


_ITEM_ROW = re.compile(r"^(?P<desc>[A-Za-z][A-Za-z0-9 ]+?) \d+ [\d,]+\.\d{2} (?P<amt>[\d,]+\.\d{2})$")


def _flatten(line: str) -> str:
    """Rewrite an invoice item row ('desc qty price amount') as a plain 'desc amount' row."""
    m = _ITEM_ROW.match(line)
    return f"{m.group('desc')} {m.group('amt')}" if m else line


def make_document(label: str, r: random.Random) -> str:
    lines = MAKERS[label](r)
    roll = r.random()
    if roll < 0.28:      # ambiguous document: no telling lines, only generic content survives
        lines = [(_flatten(t), False) for t, c in lines if not c]
        keep = max(3, int(len(lines) * r.uniform(0.4, 0.75)))
        idx = sorted(r.sample(range(len(lines)), min(keep, len(lines))))
        lines = [lines[i] for i in idx]
    elif roll < 0.48:    # misleading lines borrowed from another document type
        for _ in range(r.randint(1, 2)):
            lines.insert(r.randint(0, len(lines)), (r.choice(MISLEADING[label]), False))
    if r.random() < 0.20 and len(lines) > 6:   # cropped scan: only part of the page was captured
        keep = r.randint(len(lines) // 3, 2 * len(lines) // 3)
        start = r.randint(0, len(lines) - keep)
        lines = lines[start:start + keep]
    if r.random() < 0.3:
        lines.append((r.choice(GENERIC_TAILS), False))
    text = "\n".join(t for t, _ in lines)
    if r.random() < 0.35:
        text = _ocr_noise(text, r, rate=r.choice([0.01, 0.03, 0.06]))
    return text


def generate(n_per_class: int, seed: int) -> list[tuple[str, str]]:
    r = random.Random(seed)
    rows = [(make_document(label, r), label) for label in DOC_CATEGORIES for _ in range(n_per_class)]
    r.shuffle(rows)
    return rows


def _write(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows(rows)


def write_dataset(train_per_class: int = 200, test_per_class: int = 50) -> None:
    """Train and test sets use different random seeds, so no document appears in both."""
    _write(TRAIN_CSV, generate(train_per_class, seed=2024))
    _write(TEST_CSV, generate(test_per_class, seed=2025))


if __name__ == "__main__":
    write_dataset()
    print(f"Wrote {TRAIN_CSV} and {TEST_CSV}")
