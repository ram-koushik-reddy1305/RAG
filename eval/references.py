"""Reference answers for the answerable benchmark questions.

Each entry: question -> (reference answer, key facts).

`reference` is what an ideal answer says; the LLM judge compares against it.
`facts` is a list of groups; each group is a regex (alternatives with |).
An answer is counted correct by the deterministic check only if EVERY
group matches. Answers are normalised first (lower case, markdown and
[n] citations removed, unicode dashes/spaces folded), so patterns are
written in lower case against plain text.

All facts come from the documents defined in eval/generate_benchmark.py.
"""
from __future__ import annotations

REFERENCES: dict[str, tuple[str, list[str]]] = {
    # ---- keyword ----
    "What does error code E07 mean?": (
        "E07 is a rain sensor fault: check the S1 and S2 connections or enable sensor bypass in the app.",
        [r"rain[- ]?sensor"]),
    "What is error E12 on the AquaFlow controller?": (
        "E12 means Wi-Fi authentication failed: re-enter the network password; 5 GHz networks are not supported.",
        [r"authenticat"]),
    "What does E03 indicate?": (
        "E03 indicates a short circuit on a zone wire; inspect the wiring of the zone shown in the app.",
        [r"short[- ]?circuit"]),
    "What should I do about E15?": (
        "E15 means a firmware update failed: keep the controller powered on and retry the update from the app.",
        [r"firmware", r"retry|re-try|try (the update )?again|re-?run|restart the update"]),
    "What is the EXP-8 module?": (
        "An expansion module that lets the AquaFlow X2 control 16 zones instead of 8.",
        [r"\b16\b|sixteen"]),
    "Which terminals does the rain sensor use, S1 and S2?": (
        "Yes, the rain sensor connects to the S1 and S2 terminals.",
        [r"\bs1\b", r"\bs2\b"]),
    "Is the controller IP54 rated?": (
        "Yes, it is rated IP54 for outdoor use when mounted in the supplied enclosure.",
        [r"enclosure"]),
    "Which battery is the CR2032 used for?": (
        "The CR2032 backup coin cell keeps the clock running during power cuts; replace it every 2 years.",
        [r"clock"]),
    "What is extension 4411 used for?": (
        "It is the security hotline for reporting suspected security incidents, such as a lost laptop or phone, within 2 hours.",
        [r"security", r"incident|hotline|report"]),
    "Who are Maya Okafor and Lars Vint?": (
        "They founded Orion Robotics in 2014 in Tallinn, Estonia.",
        [r"found"]),
    "What is Navan used for?": (
        "Navan is the travel platform through which all business trips must be booked.",
        [r"travel|trip"]),
    "Is YubiKey required?": (
        "Yes, YubiKey 5 series hardware security keys are mandatory for single sign-on; SMS codes are not accepted.",
        [r"single sign-?on|\bsso\b"]),
    "What is the Calibrated Impact scale?": (
        "The five-level performance rating scale, from 1 (Below expectations) to 5 (Exceptional).",
        [r"five|\b5\b"]),
    "What are Focus Fridays?": (
        "Fridays on which no internal meetings may be scheduled, so people can do deep work.",
        [r"meeting"]),
    "What is the EUR 0.30 per kilometre rate for?": (
        "Reimbursement for using a private car for business.",
        [r"car|vehicle"]),
    "What is the ColBERTv2 index size on MS MARCO?": (
        "25 GB (versus 9.2 GB for LUMEN).",
        [r"25\s*gb"]),
    "What grant EP/X01234 funded the work?": (
        "Grant EP/X01234 is from the Engineering and Physical Sciences Research Council (EPSRC).",
        [r"engineering and physical sciences|epsrc"]),
    "How many A100 GPUs were used for training?": (
        "8 NVIDIA A100 GPUs (for three days).",
        [r"\b8\b|eight"]),
    "What is the nDCG@10 of DPR on BEIR?": (
        "39.8 average nDCG@10.",
        [r"39\.8"]),
    "Which university is Ayaka Sato from?": (
        "Kyoto University.",
        [r"kyoto"]),
    "What does PLAID latency compare to?": (
        "ColBERTv2 with PLAID has a median latency of 61 ms on one CPU core, compared with 38 ms for LUMEN.",
        [r"61\s*ms", r"38\s*ms"]),
    "How does Jamf relate to laptops?": (
        "All laptops are managed through Jamf (and use full-disk encryption).",
        [r"manag"]),
    # ---- paraphrase ----
    "How long can new mothers and fathers stay home with their baby while still being paid?": (
        "18 weeks of parental leave at full pay, for all parents, splittable into up to three blocks.",
        [r"18\s*weeks|eighteen weeks"]),
    "If I don't use all my holidays this year, what happens to them?": (
        "Up to 5 unused vacation days can be carried over; they expire on March 31 of the following year.",
        [r"\b5\b|five", r"march\s*31|31\s*march|end of march"]),
    "When do I need a medical certificate for being ill?": (
        "From the fourth consecutive day of sick leave; up to 3 days can be self-certified.",
        [r"fourth|4th|more than (3|three)|after (3|three)|beyond (3|three)|over (3|three)|(3|three) consecutive|longer than (3|three)"]),
    "Can I take an extended break after working here for several years?": (
        "Yes, after 5 years of continuous service you qualify for a 6-week paid sabbatical, requested at least four months in advance.",
        [r"sabbatical", r"6[- ]?weeks?|six[- ]weeks?", r"5 years|five years|5-year|five-year"]),
    "How much can I spend on food per day when travelling abroad for work?": (
        "EUR 60 per day for international travel.",
        [r"\b60\b"]),
    "Do I need my boss's permission before a big purchase?": (
        "Yes, any single expense above EUR 500 needs pre-approval from your manager.",
        [r"\b500\b"]),
    "What seat class can I fly on a long-haul trip?": (
        "Flights longer than six hours may be booked in premium economy.",
        [r"premium economy"]),
    "Am I allowed to work from home permanently?": (
        "Only with written approval from your VP, reviewed every twelve months; the default is a hybrid model with two office days a week.",
        [r"\bvp\b|vice president", r"approv"]),
    "How am I compensated for working extra hours?": (
        "Not in cash: approved overtime is compensated as time off at 1.5 hours per extra hour, taken within three months.",
        [r"1\.5", r"time off|time-off|\btoil\b|leave"]),
    "I lost my company phone, what should I do?": (
        "Report it to the security hotline at extension 4411 within 2 hours of discovery.",
        [r"4411", r"2 hours|two hours"]),
    "How often is my job performance evaluated?": (
        "Twice a year, in April and October.",
        [r"twice|two times|2 times|april"]),
    "Who gets additional stock options?": (
        "Employees rated 4 or 5 receive an equity refresh grant.",
        [r"\b4\b|four", r"\b5\b|five"]),
    "How many people work at the company and where are the offices?": (
        "640 people, with offices in Tallinn, Lisbon and Austin.",
        [r"\b640\b", r"tallinn", r"lisbon", r"austin"]),
    "How much smaller is the index compared to the previous state of the art?": (
        "63% smaller than ColBERTv2 (9.2 GB vs 25 GB on MS MARCO).",
        [r"63\s*%|63 percent|9\.2"]),
    "Why are single-vector retrievers weaker than token-level ones?": (
        "A single vector per passage is compact but loses fine-grained term matching and generalises poorly to new domains.",
        [r"fine[- ]grained|term[- ]match|generali[sz]"]),
    "How many words of each passage does the system keep?": (
        "LUMEN keeps the 32 most important tokens of each passage.",
        [r"\b32\b"]),
    "How are the two relevance signals weighted when combined?": (
        "0.7 times the late-interaction score plus 0.3 times the normalised BM25 score.",
        [r"0\.7|70\s*%", r"0\.3|30\s*%"]),
    "What happens to quality if the keyword matching part is taken out?": (
        "Removing the BM25 component lowers average nDCG@10 by 2.1 points.",
        [r"2\.1"]),
    "Does the approach work for languages other than English?": (
        "Unknown: LUMEN has only been evaluated on English; multilingual retrieval is future work.",
        [r"english", r"only|not|\bno\b|future"]),
    "How fast does it answer a search on a regular processor?": (
        "38 ms median per query on a single CPU core.",
        [r"38\s*ms|38 milliseconds"]),
    "How was the model trained?": (
        "On MS MARCO passages with BM25-mined hard negatives, batch size 256 on 8 A100 GPUs for three days; the pruning head is trained jointly with distillation from a cross-encoder teacher.",
        [r"ms\s*marco", r"hard negative|distill|a100|\b256\b"]),
    "How do I connect the controller to my phone?": (
        "Install the AquaFlow app, create an account, hold the Wi-Fi button for 5 seconds until the LED blinks blue, then follow the in-app steps.",
        [r"wi-?fi button", r"5 seconds|five seconds|5 s\b"]),
    "Will it water the garden if a storm is predicted?": (
        "No: Smart Weather mode skips watering automatically when the probability of rain is above 60%.",
        [r"\b60\b", r"skip|not water|won.t|will not|doesn.t|does not"]),
    "How do I wipe all settings and start over?": (
        "Factory reset: hold the Reset button for 10 seconds until the LED turns solid red; all schedules and Wi-Fi settings are erased.",
        [r"reset", r"10 seconds|ten seconds|10 s\b"]),
    "My router only broadcasts 5 GHz, will the device work?": (
        "No, the controller only supports 2.4 GHz Wi-Fi; 5 GHz networks are not supported.",
        [r"2\.4"]),
    "How far away can the valves be from the controller?": (
        "Up to 300 m to the farthest valve with 18 AWG wire.",
        [r"300\s*m|300 met"]),
    "Where should I install the unit on my wall?": (
        "Within 1.5 m of a power outlet and out of direct sunlight.",
        [r"1\.5\s*m|1\.5 met", r"sun"]),
    "How long is the device covered if it breaks?": (
        "A 3-year limited warranty, extended to 5 years if registered within 30 days of purchase.",
        [r"\b3\b|three", r"\b5\b|five"]),
    "Can it handle more than eight areas of my lawn?": (
        "Yes, up to 16 zones with the EXP-8 expansion module.",
        [r"\b16\b|sixteen"]),
    "How often should I clean the device?": (
        "Clean the inlet filter every 6 months.",
        [r"6 months|six months|6-month|six-month"]),
    "How cold can it get before the device stops working properly?": (
        "The operating range starts at -10 degrees Celsius (range -10 to 55 °C).",
        [r"-\s*10|minus 10|10 degrees below|below zero"]),
    "How much water does the weather-aware mode save?": (
        "36% on average compared with a fixed schedule, in field trials.",
        [r"\b36\b"]),
    # ---- figure (the answer describes the retrieved figure) ----
    "Show me the chart of headcount by department.": (
        "Figure 1 shows headcount by department (January 2026); Engineering is the largest team with 280 people.",
        [r"engineering|280"]),
    "Which department has the most employees? Show the graph.": (
        "Engineering, with 280 people.",
        [r"engineering"]),
    "Show the pie chart of security incident categories.": (
        "Figure 2 shows security incidents by category in 2025; phishing was nearly half.",
        [r"phishing"]),
    "What share of incidents were phishing? Show the figure.": (
        "Nearly half (48%) of 2025 security incidents were phishing.",
        [r"\b48\b|\b50\s*%|half"]),
    "Show the LUMEN architecture diagram.": (
        "Figure 3: query encoder, token pruning, residual compression, late interaction and BM25 fusion.",
        [r"prun", r"late[- ]interaction|compression|bm25"]),
    "Show the plot of nDCG versus number of tokens kept.": (
        "Figure 4 shows nDCG@10 versus tokens kept per passage; quality saturates around 32 tokens.",
        [r"\b32\b|saturat"]),
    "Show the wiring diagram for the terminals.": (
        "Figure 5: common wire to C, valve zones to Z1-Z8, rain sensor to S1 and S2.",
        [r"common|\bc\b terminal|\bz1\b|zone", r"\bs1\b|rain sensor"]),
    "Show the chart comparing water use of fixed schedule and Smart Weather.": (
        "Figure 6 compares relative seasonal water use; Smart Weather uses about 36% less than a fixed schedule.",
        [r"\b36\b|\b64\b|less|lower|reduc|sav"]),
}

# Phrases that mean the system declined to answer.
REFUSAL = (
    r"couldn.t find|could not find|can.t find|cannot find|not found|no information|"
    r"(do|does|did)(n.t| not) (contain|mention|include|provide|specify|say|state|cover|answer|list|address|report|discuss|give)|"
    r"(is|are)(n.t| not) (mentioned|covered|specified|provided|stated|included|available|listed|addressed)|"
    r"not (mentioned|covered|specified|provided|stated|included|available) in|no (mention|details|data)|"
    r"there is no (information|mention)|unable to (find|answer)"
)
