"""Build the retrieval benchmark: 3 synthetic but realistic PDFs (an HR
handbook, a research paper, a product manual -- 16 pages, 6 raster
figures) and a labelled question set (eval/questions.jsonl).

Synthetic documents are used on purpose: every fact is unique and its
page is known exactly, and no LLM has seen them during pre-training, so
the benchmark measures retrieval rather than memorisation.

Question tags
  keyword       exact tokens: error codes, names, numbers, acronyms
  paraphrase    same meaning, deliberately different wording
  figure        the answer is a chart or diagram (modality = image)
  unanswerable  plausible question whose answer is in no document

    python -m eval.generate_benchmark
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "fixtures", "benchmark")
FIG_DIR = os.path.join(OUT_DIR, "_figures_src")
QUESTIONS_PATH = os.path.join(HERE, "questions.jsonl")

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def fig_headcount():
    fig, ax = plt.subplots(figsize=(5, 3))
    depts = ["Engineering", "Operations", "Sales", "Support", "G&A"]
    ax.bar(depts, [280, 150, 90, 70, 50], color="#4C72B0")
    ax.set_title("Headcount by department (Jan 2026)")
    ax.set_ylabel("Employees")
    return _save(fig, "headcount.png")


def fig_incidents():
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.pie([48, 22, 18, 12], labels=["Phishing", "Lost device", "Malware", "Other"], autopct="%d%%")
    ax.set_title("Security incidents by category, 2025")
    return _save(fig, "incidents.png")


def fig_architecture():
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.axis("off")
    boxes = ["Query\nencoder", "Token\npruning", "Residual\ncompression", "Late\ninteraction", "BM25\nfusion"]
    for i, b in enumerate(boxes):
        ax.add_patch(plt.Rectangle((i * 1.7, 0), 1.4, 1, color="#8172B2"))
        ax.text(i * 1.7 + 0.7, 0.5, b, ha="center", va="center", color="white", fontsize=8)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(i * 1.7 + 1.68, 0.5), xytext=(i * 1.7 + 1.42, 0.5), arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(-0.2, len(boxes) * 1.7)
    ax.set_ylim(-0.3, 1.3)
    ax.set_title("LUMEN architecture")
    return _save(fig, "architecture.png")


def fig_tokens_curve():
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot([8, 16, 32, 64], [44.1, 47.0, 48.9, 49.3], marker="o", color="#C44E52")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Tokens kept per passage")
    ax.set_ylabel("BEIR nDCG@10")
    ax.set_title("Effect of token pruning budget")
    return _save(fig, "tokens_curve.png")


def fig_wiring():
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 2.2, 3, color="#55A868"))
    ax.text(1.1, 2.7, "AquaFlow X2", ha="center", color="white", fontsize=9, weight="bold")
    terms = ["C", "Z1", "Z2", "Z3", "S1", "S2"]
    for i, t in enumerate(terms):
        y = 2.2 - i * 0.4
        ax.text(1.9, y, t, ha="center", va="center", color="white", fontsize=8)
        ax.plot([2.2, 4.2], [y, y], color="black", lw=1)
    labels = ["Common wire", "Valve zone 1", "Valve zone 2", "Valve zone 3", "Rain sensor", "Rain sensor"]
    for i, lab in enumerate(labels):
        ax.text(4.3, 2.2 - i * 0.4, lab, va="center", fontsize=8)
    ax.set_xlim(-0.2, 6.5)
    ax.set_ylim(-0.2, 3.2)
    ax.set_title("Terminal wiring diagram")
    return _save(fig, "wiring.png")


def fig_water():
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(["Fixed schedule", "Smart Weather"], [100, 64], color=["#8C8C8C", "#1F77B4"])
    ax.set_ylabel("Relative water use (%)")
    ax.set_title("Seasonal water use comparison")
    return _save(fig, "water.png")


# ---------------------------------------------------------------------------
# Documents: list of pages; each page = list of ("h"|"p"|"fig", content)
# ---------------------------------------------------------------------------
HANDBOOK = [
    [
        ("t", "Orion Robotics - Employee Handbook 2026"),
        ("h", "1. Welcome and company overview"),
        ("p", "Orion Robotics designs autonomous mobile robots for warehouse picking. The company was founded in 2014 in Tallinn, Estonia, by Dr. Maya Okafor and Lars Vint, and today employs 640 people across offices in Tallinn, Lisbon and Austin. Our flagship product line is the Orion Picker series, deployed in more than 300 fulfilment centres."),
        ("p", "Our mission is to remove repetitive strain from warehouse work. This handbook explains how we work together: hours, leave, expenses, security and how performance is reviewed. Where local employment law is more generous than this handbook, local law always applies."),
        ("fig", "headcount", "Figure 1: Headcount by department as of January 2026. Engineering is the largest team with 280 people."),
    ],
    [
        ("h", "2. Working hours and remote work"),
        ("p", "Core collaboration hours are 10:00 to 15:00 in each office's local time zone; outside these hours, schedules are flexible. Teams follow a hybrid model with a minimum of two days per week in the office. Working fully remotely requires written approval from your VP and is reviewed every twelve months."),
        ("p", "Fridays are Focus Fridays: no internal meetings may be scheduled, so people can do deep work. Overtime is not paid in cash; approved overtime is compensated as time off at a rate of 1.5 hours for every extra hour worked, and must be taken within three months."),
    ],
    [
        ("h", "3. Leave and time off"),
        ("p", "Every employee receives 25 days of paid vacation per calendar year in addition to public holidays. Up to 5 unused vacation days can be carried over, but carried-over days expire on March 31 of the following year."),
        ("p", "Parental leave is 18 weeks at full pay and is available to all parents, including adoptive parents, regardless of gender. It can be split into at most three blocks within the first two years after the birth or adoption."),
        ("p", "Sick leave: you may self-certify absences of up to 3 consecutive days; from the fourth day a doctor's note is required. After 5 years of continuous service, employees qualify for a 6-week paid sabbatical, which must be requested at least four months in advance."),
    ],
    [
        ("h", "4. Expenses and business travel"),
        ("p", "Meal allowance is capped at EUR 45 per day for domestic travel and EUR 60 per day for international travel. All trips must be booked through Navan, our travel platform. Flights shorter than six hours are booked in economy class; longer flights may be booked in premium economy."),
        ("p", "Submit receipts in Expensify within 30 days of the expense, tagged with the correct project code. Any single expense above EUR 500 needs pre-approval from your manager before it is incurred. Use of a private car for business is reimbursed at EUR 0.30 per kilometre."),
    ],
    [
        ("h", "5. Information security"),
        ("p", "Hardware security keys (YubiKey 5 series) are mandatory for single sign-on; SMS codes are not accepted as a second factor. All laptops use full-disk encryption and are managed through Jamf. Passwords are stored in 1Password; sharing credentials over chat or email is prohibited."),
        ("p", "Customer data must never be stored on personal devices. Report any suspected security incident, including a lost laptop or phone, to the security hotline at extension 4411 within 2 hours of discovery. The security team runs simulated phishing tests every quarter."),
        ("fig", "incidents", "Figure 2: Security incidents by category in 2025. Phishing accounted for nearly half of all reported incidents."),
    ],
    [
        ("h", "6. Performance and compensation"),
        ("p", "Performance reviews happen twice a year, in April and October. Ratings use the five-level Calibrated Impact scale, from 1 (Below expectations) to 5 (Exceptional). Calibration sessions across teams ensure ratings are consistent."),
        ("p", "Salary bands are benchmarked and updated every January. Employees rated 4 or 5 receive an equity refresh grant. The promotion committee meets once per quarter; promotion cases are written by the manager and reviewed by two senior peers outside the team."),
    ],
]

PAPER = [
    [
        ("t", "LUMEN: Lightweight Unified Memory for Efficient Neural Retrieval"),
        ("p", "Priya Raman (University of Edinburgh), Tomas Herrera (ETH Zurich), Ayaka Sato (Kyoto University)"),
        ("h", "Abstract"),
        ("p", "Late-interaction retrievers such as ColBERTv2 achieve strong zero-shot quality but require very large indexes. We present LUMEN, which combines learned token pruning, residual compression and a lexical BM25 signal. LUMEN reduces index size by 63% relative to ColBERTv2 while retaining 98.4% of its nDCG@10 on the BEIR benchmark, and answers a query in 38 ms on a single CPU core."),
    ],
    [
        ("h", "1. Introduction"),
        ("p", "Dense retrievers such as DPR encode a passage into a single vector, which is compact but loses fine-grained term matching and generalises poorly to new domains. Late-interaction models keep one embedding per token, which is more accurate but multiplies storage by the passage length."),
        ("p", "Classical lexical retrieval with BM25 remains surprisingly robust out of domain. Our hypothesis is that most token embeddings in a late-interaction index are redundant, and that the remaining errors are largely the exact-match failures that BM25 handles well. LUMEN tests both ideas."),
    ],
    [
        ("h", "2. Method"),
        ("p", "LUMEN keeps only the 32 most important tokens of each passage, where importance is predicted by a small learned scoring head. Each retained token embedding has 128 dimensions and is stored with residual compression at 2 bits per dimension. The final relevance score is a weighted sum: 0.7 times the late-interaction score plus 0.3 times the normalised BM25 score."),
        ("p", "We train on MS MARCO passages using hard negatives mined with BM25, with a batch size of 256 on 8 NVIDIA A100 GPUs for three days. The pruning head is trained jointly with a distillation loss from a cross-encoder teacher."),
        ("fig", "architecture", "Figure 3: The LUMEN architecture: query encoder, token pruning, residual compression, late interaction and BM25 fusion."),
    ],
    [
        ("h", "3. Experiments"),
        ("p", "We evaluate zero-shot on 13 public BEIR datasets. Average nDCG@10 is 42.9 for BM25, 39.8 for DPR, 49.7 for ColBERTv2 and 48.9 for LUMEN. On the MS MARCO passage collection, the ColBERTv2 index occupies 25 GB while the LUMEN index occupies 9.2 GB."),
        ("p", "Median query latency on one CPU core is 38 ms for LUMEN compared with 61 ms for ColBERTv2 with PLAID. Gains are largest on argument retrieval and biomedical datasets where vocabulary mismatch is common."),
        ("fig", "tokens_curve", "Figure 4: nDCG@10 as a function of the number of tokens kept per passage. Quality saturates around 32 tokens."),
    ],
    [
        ("h", "4. Ablations and limitations"),
        ("p", "Removing the BM25 component lowers average nDCG@10 by 2.1 points. Using 1-bit instead of 2-bit residual compression lowers it by 3.4 points while shrinking the index by a further 40%."),
        ("p", "LUMEN has only been evaluated on English. Passages longer than 512 tokens are truncated, so very long documents must be split before indexing. Future work will extend LUMEN to multilingual retrieval. This research was funded by grant EP/X01234 from the Engineering and Physical Sciences Research Council."),
    ],
]

MANUAL = [
    [
        ("t", "AquaFlow X2 Smart Irrigation Controller - User Manual"),
        ("h", "1. Overview and specifications"),
        ("p", "The AquaFlow X2 controls up to 8 irrigation zones and can be expanded to 16 zones with the EXP-8 expansion module. It is powered by an external 24 VAC transformer and connects to home Wi-Fi on the 2.4 GHz band only (802.11 b/g/n)."),
        ("p", "Operating temperature range is -10 to 55 degrees Celsius. When mounted in the supplied enclosure the unit is rated IP54 for outdoor use. The controller weighs 410 g. In the box: controller, enclosure, 24 VAC transformer, wall screws and a quick-start card."),
    ],
    [
        ("h", "2. Installation and wiring"),
        ("p", "Mount the controller on a wall within 1.5 m of a power outlet and out of direct sunlight. Connect the common wire shared by all valves to the C terminal. Connect each valve's zone wire to terminals Z1 to Z8 in order."),
        ("p", "A rain sensor, if used, connects to the S1 and S2 terminals. With 18 AWG wire, the maximum distance between the controller and the farthest valve is 300 m."),
        ("fig", "wiring", "Figure 5: Terminal wiring diagram showing the common terminal, zone terminals and rain sensor terminals."),
    ],
    [
        ("h", "3. App setup and scheduling"),
        ("p", "Install the AquaFlow app and create an account. To pair, hold the Wi-Fi button on the controller for 5 seconds until the LED blinks blue, then follow the in-app steps."),
        ("p", "Smart Weather mode adjusts run times using the local forecast and skips watering automatically when the probability of rain is above 60%. Seasonal adjust scales all run times between 10% and 200%. Each program supports a maximum of 6 start times per day."),
    ],
    [
        ("h", "4. Troubleshooting and error codes"),
        ("p", "E01: No water flow detected. Check that the main water valve is open. E03: Short circuit on a zone wire; inspect the wiring of the zone shown in the app. E07: Rain sensor fault; check the S1 and S2 connections or enable sensor bypass in the app."),
        ("p", "E12: Wi-Fi authentication failed; re-enter the network password and note that 5 GHz networks are not supported. E15: Firmware update failed; keep the controller powered on and retry the update from the app."),
        ("p", "To factory reset, hold the Reset button for 10 seconds until the LED turns solid red. All schedules and the Wi-Fi configuration will be erased."),
    ],
    [
        ("h", "5. Maintenance and warranty"),
        ("p", "Clean the inlet filter every 6 months. The CR2032 backup coin cell keeps the clock running during power cuts and should be replaced every 2 years."),
        ("p", "The AquaFlow X2 has a 3-year limited warranty, extended to 5 years if the product is registered within 30 days of purchase. In field trials, Smart Weather mode reduced seasonal water use by 36% on average compared with a fixed schedule."),
        ("fig", "water", "Figure 6: Relative seasonal water use of a fixed schedule compared with Smart Weather mode."),
    ],
]


# A same-topic distractor: overlapping vocabulary (leave, expenses,
# security, remote work, devices) but different facts. No question is
# answered by it, so it tests precision and document routing.
DISTRACTOR = [
    [
        ("t", "Northwind Logistics - Staff Policies"),
        ("h", "Annual leave"),
        ("p", "Northwind staff receive 20 days of annual leave. Leave requests must be submitted two weeks in advance through the HR portal. Unused leave cannot be carried over to the next year. Bereavement leave of up to 5 days is available for close family members."),
        ("h", "Remote and flexible work"),
        ("p", "Warehouse roles are site-based. Office roles may work from home one day per week with team lead agreement. Flexible start times between 07:00 and 10:00 are allowed."),
    ],
    [
        ("h", "Travel and expenses"),
        ("p", "Hotel bookings are capped at USD 180 per night. Meals during travel are reimbursed up to USD 50 per day with itemised receipts. Expense claims older than 60 days are rejected. Taxis are reimbursed only when public transport is unavailable."),
        ("h", "Company vehicles"),
        ("p", "Drivers must complete a vehicle inspection checklist before each shift. Fuel cards are issued per vehicle, not per driver, and personal use of company vans is not permitted."),
    ],
    [
        ("h", "IT and device security"),
        ("p", "Staff log in with a password and an authenticator app. Lost or stolen devices must be reported to the IT service desk within 24 hours. USB storage devices are blocked on all company computers. Security awareness training is completed once per year."),
        ("h", "Health and safety"),
        ("p", "High-visibility vests and safety boots are mandatory on the warehouse floor. Forklift operators need a valid licence renewed every three years. Accidents are logged in the safety register within one working day."),
    ],
    [
        ("h", "Reviews and pay"),
        ("p", "Northwind runs one annual performance review each December using a three-point scale: needs improvement, meets expectations, exceeds expectations. Pay rises take effect in February. Overtime for warehouse staff is paid at 1.25 times the hourly rate."),
    ],
]

DOCS = {
    "orion_handbook.pdf": HANDBOOK,
    "lumen_paper.pdf": PAPER,
    "aquaflow_manual.pdf": MANUAL,
    "northwind_policies.pdf": DISTRACTOR,
}

# (question, doc, page, modality, tag)
H, P, M = "orion_handbook.pdf", "lumen_paper.pdf", "aquaflow_manual.pdf"
QUESTIONS = [
    # ---- keyword ----
    ("What does error code E07 mean?", M, 4, "text", "keyword"),
    ("What is error E12 on the AquaFlow controller?", M, 4, "text", "keyword"),
    ("What does E03 indicate?", M, 4, "text", "keyword"),
    ("What should I do about E15?", M, 4, "text", "keyword"),
    ("What is the EXP-8 module?", M, 1, "text", "keyword"),
    ("Which terminals does the rain sensor use, S1 and S2?", M, [2, 4], "text", "keyword"),
    ("Is the controller IP54 rated?", M, 1, "text", "keyword"),
    ("Which battery is the CR2032 used for?", M, 5, "text", "keyword"),
    ("What is extension 4411 used for?", H, 5, "text", "keyword"),
    ("Who are Maya Okafor and Lars Vint?", H, 1, "text", "keyword"),
    ("What is Navan used for?", H, 4, "text", "keyword"),
    ("Is YubiKey required?", H, 5, "text", "keyword"),
    ("What is the Calibrated Impact scale?", H, 6, "text", "keyword"),
    ("What are Focus Fridays?", H, 2, "text", "keyword"),
    ("What is the EUR 0.30 per kilometre rate for?", H, 4, "text", "keyword"),
    ("What is the ColBERTv2 index size on MS MARCO?", P, 4, "text", "keyword"),
    ("What grant EP/X01234 funded the work?", P, 5, "text", "keyword"),
    ("How many A100 GPUs were used for training?", P, 3, "text", "keyword"),
    ("What is the nDCG@10 of DPR on BEIR?", P, 4, "text", "keyword"),
    ("Which university is Ayaka Sato from?", P, 1, "text", "keyword"),
    ("What does PLAID latency compare to?", P, 4, "text", "keyword"),
    ("How does Jamf relate to laptops?", H, 5, "text", "keyword"),
    # ---- paraphrase ----
    ("How long can new mothers and fathers stay home with their baby while still being paid?", H, 3, "text", "paraphrase"),
    ("If I don't use all my holidays this year, what happens to them?", H, 3, "text", "paraphrase"),
    ("When do I need a medical certificate for being ill?", H, 3, "text", "paraphrase"),
    ("Can I take an extended break after working here for several years?", H, 3, "text", "paraphrase"),
    ("How much can I spend on food per day when travelling abroad for work?", H, 4, "text", "paraphrase"),
    ("Do I need my boss's permission before a big purchase?", H, 4, "text", "paraphrase"),
    ("What seat class can I fly on a long-haul trip?", H, 4, "text", "paraphrase"),
    ("Am I allowed to work from home permanently?", H, 2, "text", "paraphrase"),
    ("How am I compensated for working extra hours?", H, 2, "text", "paraphrase"),
    ("I lost my company phone, what should I do?", H, 5, "text", "paraphrase"),
    ("How often is my job performance evaluated?", H, 6, "text", "paraphrase"),
    ("Who gets additional stock options?", H, 6, "text", "paraphrase"),
    ("How many people work at the company and where are the offices?", H, 1, "text", "paraphrase"),
    ("How much smaller is the index compared to the previous state of the art?", P, [1, 4], "text", "paraphrase"),
    ("Why are single-vector retrievers weaker than token-level ones?", P, 2, "text", "paraphrase"),
    ("How many words of each passage does the system keep?", P, 3, "text", "paraphrase"),
    ("How are the two relevance signals weighted when combined?", P, 3, "text", "paraphrase"),
    ("What happens to quality if the keyword matching part is taken out?", P, 5, "text", "paraphrase"),
    ("Does the approach work for languages other than English?", P, 5, "text", "paraphrase"),
    ("How fast does it answer a search on a regular processor?", P, [1, 4], "text", "paraphrase"),
    ("How was the model trained?", P, 3, "text", "paraphrase"),
    ("How do I connect the controller to my phone?", M, 3, "text", "paraphrase"),
    ("Will it water the garden if a storm is predicted?", M, 3, "text", "paraphrase"),
    ("How do I wipe all settings and start over?", M, 4, "text", "paraphrase"),
    ("My router only broadcasts 5 GHz, will the device work?", M, [1, 4], "text", "paraphrase"),
    ("How far away can the valves be from the controller?", M, 2, "text", "paraphrase"),
    ("Where should I install the unit on my wall?", M, 2, "text", "paraphrase"),
    ("How long is the device covered if it breaks?", M, 5, "text", "paraphrase"),
    ("Can it handle more than eight areas of my lawn?", M, 1, "text", "paraphrase"),
    ("How often should I clean the device?", M, 5, "text", "paraphrase"),
    ("How cold can it get before the device stops working properly?", M, 1, "text", "paraphrase"),
    ("How much water does the weather-aware mode save?", M, 5, "text", "paraphrase"),
    # ---- figure ----
    ("Show me the chart of headcount by department.", H, 1, "image", "figure"),
    ("Which department has the most employees? Show the graph.", H, 1, "image", "figure"),
    ("Show the pie chart of security incident categories.", H, 5, "image", "figure"),
    ("What share of incidents were phishing? Show the figure.", H, 5, "image", "figure"),
    ("Show the LUMEN architecture diagram.", P, 3, "image", "figure"),
    ("Show the plot of nDCG versus number of tokens kept.", P, 4, "image", "figure"),
    ("Show the wiring diagram for the terminals.", M, 2, "image", "figure"),
    ("Show the chart comparing water use of fixed schedule and Smart Weather.", M, 5, "image", "figure"),
    # ---- unanswerable ----
    ("What is the CEO's annual salary?", None, None, "text", "unanswerable"),
    ("Does the controller support Zigbee or Thread?", None, None, "text", "unanswerable"),
    ("What is the dental insurance provider?", None, None, "text", "unanswerable"),
    ("How does LUMEN perform on Chinese datasets like DuReader?", None, None, "text", "unanswerable"),
    ("What is the recipe for a chocolate cake?", None, None, "text", "unanswerable"),
    ("Who won the 2022 football world cup?", None, None, "text", "unanswerable"),
]


def build_pdf(filename: str, pages: list, figs: dict[str, str]) -> None:
    styles = getSampleStyleSheet()
    story = []
    for i, page in enumerate(pages):
        for kind, *rest in page:
            if kind == "t":
                story += [Paragraph(rest[0], styles["Title"]), Spacer(1, 6)]
            elif kind == "h":
                story += [Paragraph(rest[0], styles["Heading2"]), Spacer(1, 4)]
            elif kind == "p":
                story += [Paragraph(rest[0], styles["BodyText"]), Spacer(1, 6)]
            elif kind == "fig":
                story += [Image(figs[rest[0]], width=12 * cm, height=6.5 * cm, kind="proportional"),
                          Paragraph(f"<i>{rest[1]}</i>", styles["BodyText"]), Spacer(1, 6)]
        if i < len(pages) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(os.path.join(OUT_DIR, filename), pagesize=A4,
                      title=filename, author="benchmark").build(story)


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    figs = {
        "headcount": fig_headcount(), "incidents": fig_incidents(), "architecture": fig_architecture(),
        "tokens_curve": fig_tokens_curve(), "wiring": fig_wiring(), "water": fig_water(),
    }
    for name, pages in DOCS.items():
        build_pdf(name, pages, figs)
        print(f"wrote {os.path.join(OUT_DIR, name)} ({len(pages)} pages)")
    with open(QUESTIONS_PATH, "w", encoding="utf-8") as f:
        for q, doc, page, modality, tag in QUESTIONS:
            f.write(json.dumps({"question": q, "doc": doc, "page": page, "modality": modality, "tag": tag}) + "\n")
    print(f"wrote {QUESTIONS_PATH} ({len(QUESTIONS)} questions)")


if __name__ == "__main__":
    main()
