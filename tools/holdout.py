"""Fresh, fictional test set for scoring the frozen retrieval pipeline."""

import csv
from pathlib import Path
import pymupdf

ROOT = Path("holdout")
PAGES = {
    "River Ferry": [
        "Summer routes. The first ferry for Swan Island departs at 06:40. Bicycles board after pedestrians. There is no overnight service.",
        "Fare guide. A single adult crossing costs 7 tokens. Children under six travel free with a fare-paying guardian. Bicycles cost 3 tokens each.",
        "Lost property. Bags left on board are taken to Pier 9. Staff retain items for 14 days before donation. Phones are kept in a locked safe.",
        "Accessibility. To arrange a boarding ramp, contact the crew 36 hours before departure. Assistance animals are allowed in the cabin.",
        "Delays. After a delay of 50 minutes passengers may claim a meal coupon. For refunds see page 6.",
        "Refunds. Submit a blue ticket within 8 days of the cancelled trip. Replacement tickets are issued at the harbor office.",
    ],
    "Orchard Club": [
        "Joining. An annual family membership costs 42 tokens. A membership card admits two adults and four children. Entry is by the south gate.",
        "Harvest. Picking pears is permitted in September. The northern plot is reserved for volunteers. Children must be accompanied.",
        "Equipment. The shed lends pruning shears for 4 days. Reserve a ladder online and collect it from the old barn. Gloves are provided free.",
        "Workshop. The grafting lesson begins at 10:15 on Saturday. It lasts 85 minutes. Apprentices should arrive ten minutes early.",
        "Volunteers. Report damaged ladders to the amber desk. New volunteers register at the glasshouse. The weekly roster is posted on Tuesday.",
        "Water. The irrigation controller uses sensor K92. Staff read the gauge every 6 hours. Use rainwater on new trees.",
    ],
    "Summit Lodge": [
        "Reception. Visitors collecting a room key after midnight must call extension 312. Early departures can leave keys at the desk.",
        "Breakfast. The breakfast buffet opens at 07:25. Packed lunches must be ordered before 18:00 the previous day. Water is complimentary.",
        "Laundry. A wash costs 5 tokens. Drying adds 2 tokens. Guests supply detergent. Machines are on the third floor.",
        "Storage. The ski locker uses a silver tag. Suitcases may remain at reception for 9 hours after checkout. A receipt is required.",
        "Shuttle. The last bus to the village leaves at 21:35. The morning bus is for staff only. No baggage surcharge applies.",
        "Maintenance. Report broken heaters to extension 818. The maintenance office is opposite the gift shop. Urgent repairs take priority.",
    ],
}
CASES = [
    ("What time is the earliest boat to Swan Island?", 1, "06:40"),
    ("What does a grown-up pay to cross by ferry?", 2, "7 tokens"),
    ("Where should I look for a forgotten bag on the ferry?", 3, "Pier 9"),
    ("How far in advance must a wheelchair ramp be arranged?", 4, "36 hours"),
    ("How late must the ferry be to qualify for food?", 5, "50 minutes"),
    ("Which ticket color is required for a ferry refund?", 6, "blue"),
    ("What does a family pay per year at the orchard?", 7, "42 tokens"),
    ("When may visitors collect pears?", 8, "September"),
    ("How long may I borrow the pruning shears?", 9, "4 days"),
    ("When does the grafting class start?", 10, "10:15"),
    ("Who should be told about a faulty ladder?", 11, "amber desk"),
    ("Which sensor controls irrigation?", 12, "K92"),
    ("Who do I phone to collect a room key after midnight?", 13, "312"),
    ("When does breakfast start at the lodge?", 14, "07:25"),
    ("Which floor has laundry machines?", 15, "third floor"),
    ("What color is the ski locker tag?", 16, "silver"),
    ("When is the final shuttle to the village?", 17, "21:35"),
    ("Which number handles heater repairs?", 18, "818"),
]


def build():
    ROOT.mkdir(exist_ok=True)
    for title, sections in PAGES.items():
        with pymupdf.open() as doc:
            for i, text in enumerate(sections, 1):
                page = doc.new_page()
                page.insert_text((48, 56), title, fontsize=19)
                page.insert_textbox((48, 87, 482, 430), text, fontsize=12)
                page.insert_text((48, 760), f"Visitor handbook   |   {i}")
            doc.save(ROOT / (title + ".pdf"))
    with (ROOT / "questions.csv").open("w", encoding="utf8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["kind", "question", "previous", "pages", "facts"])
        for q, idx, fact in CASES:
            writer.writerow(
                [
                    "single",
                    q,
                    "",
                    f"{list(PAGES)[(idx - 1) // 6]}:{(idx - 1) % 6 + 1}",
                    fact,
                ]
            )
        writer.writerows(
            [
                (
                    "multi",
                    "What is the adult ferry fare and where do lost bags go?",
                    "",
                    "River Ferry:2|River Ferry:3",
                    "7 tokens|Pier 9",
                ),
                (
                    "multi",
                    "When is the last lodge bus and what is the breakfast opening time?",
                    "",
                    "Summit Lodge:5|Summit Lodge:2",
                    "21:35|07:25",
                ),
                (
                    "multi",
                    "Where do I pick up a ladder and who handles damage to it?",
                    "",
                    "Orchard Club:3|Orchard Club:5",
                    "old barn|amber desk",
                ),
                (
                    "follow",
                    "How long does it last?",
                    "What time is the grafting lesson?",
                    "Orchard Club:4",
                    "85 minutes",
                ),
                (
                    "follow",
                    "How long do they keep them?",
                    "Where are bags left on the ferry taken?",
                    "River Ferry:3",
                    "14 days",
                ),
                (
                    "follow",
                    "What is the extra fee to dry them?",
                    "How much is it to wash clothes at the lodge?",
                    "Summit Lodge:3",
                    "2 tokens",
                ),
                ("absent", "How many rooms are in Summit Lodge?", "", "", ""),
                ("absent", "What is the ferry captain's name?", "", "", ""),
                ("absent", "What is the orchard's postal code?", "", "", ""),
            ]
        )


if __name__ == "__main__":
    build()
