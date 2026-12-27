"""Fictional policies and hand-authored questions for reproducible retrieval tests."""

import csv
from pathlib import Path
import pymupdf as pdf

DATA = """
Northbank Library|Membership|Library cards are available to residents aged 16 and above.|How old must a Northbank Library member be?|16|Membership cards expire after two years.|When does a Northbank card expire?|two years
Northbank Library|Borrowing|Each borrower may take home 12 books.|How many books can I check out from Northbank?|12|The standard book loan lasts 21 days.|How long can a Northbank reader keep a book?|21 days
Northbank Library|Equipment|A laptop may be used for four hours inside the library.|How long is Northbank laptop access?|four hours|Printing in color costs 20 cents per page.|How much is a color print at Northbank?|20 cents
Northbank Library|Rooms|Study room bookings are limited to two hours.|How long can I reserve a Northbank study space?|two hours|Each room accommodates six people.|How many people fit in a Northbank study room?|six
Northbank Library|Opening times|Saturday opening hours are 10 am to 4 pm.|When can I visit Northbank on Saturday?|10 am to 4 pm|The building is closed on Sundays.|Can I go to Northbank Library on Sunday?|closed
Cedar Library|Joining|The minimum age for a card is 14 years.|What is the age requirement for Cedar Library?|14|Library membership is renewed every three years.|How often should Cedar members renew?|three years
Cedar Library|Loans|The checkout limit is eight books per person.|How many books may I borrow from Cedar?|eight|All books must be returned within 28 days.|What is the book loan duration at Cedar Library?|28 days
Cedar Library|Technology|Laptops are lent for 90 minutes.|How long can I use a Cedar laptop?|90 minutes|Color printing costs 30 cents per page.|How much does Cedar charge for a color print?|30 cents
Cedar Library|Study spaces|Group study sessions last one hour.|How long can a group study at Cedar?|one hour|The largest study room seats ten people.|What is the maximum capacity of a Cedar study room?|ten
Cedar Library|Visits|On Saturdays the doors open at 8 am.|When does Cedar open on Saturday?|8 am|Sunday hours are noon to 5 pm.|When is Cedar Library open on Sunday?|noon to 5 pm
Orchid Museum|Tickets|Adult admission costs 15 dollars.|What is the adult entry price at Orchid Museum?|15 dollars|Children under seven enter free.|Who gets free admission at Orchid Museum?|under seven
Orchid Museum|Transport|The nearest tram stop is Garden Square.|Where do tram passengers get off for Orchid Museum?|Garden Square|Bicycle racks are at the east gate.|Where can I park a bike at Orchid Museum?|east gate
Orchid Museum|Photography|Flash photography is prohibited in the galleries.|Can I use flash in Orchid Museum?|prohibited|Tripods require a written permit.|What permission do I need for a tripod at Orchid Museum?|written permit
Orchid Museum|Tours|Guided tours depart at 11 am.|When does the Orchid guided tour begin?|11 am|The tour takes 50 minutes.|How long is the Orchid Museum tour?|50 minutes
Orchid Museum|Facilities|Lockers are on the ground floor.|Where can I store bags at Orchid Museum?|ground floor|The cafe closes at 6 pm.|When does the Orchid cafe shut?|6 pm
Harbor Rail|Reservations|Seat reservations open 45 days before departure.|How early can I reserve a seat on Harbor Rail?|45 days|Reservations close 30 minutes before departure.|When does Harbor Rail stop accepting reservations?|30 minutes
Harbor Rail|Luggage|The checked baggage allowance is 25 kg.|How heavy can a checked bag be on Harbor Rail?|25 kg|Each traveler may bring two cabin bags.|How many carry-on bags does Harbor Rail allow?|two
Harbor Rail|Refunds|Full refunds require cancellation at least 48 hours ahead.|When must I cancel for a full Harbor Rail refund?|48 hours|Refunds are issued within five business days.|How fast will Harbor Rail reimburse me?|five business days
Harbor Rail|Boarding|Passengers must present a photo ID.|What identification do Harbor Rail passengers need?|photo ID|Boarding closes ten minutes before departure.|How early does the Harbor Rail boarding gate close?|ten minutes
Harbor Rail|Pets|Small pets must travel in a closed carrier.|How must small animals travel on Harbor Rail?|closed carrier|The pet surcharge is 12 dollars.|What is the pet fee on Harbor Rail?|12 dollars
Summit Studio|Enrollment|New members pay a joining fee of 35 dollars.|How much does it cost to join Summit Studio?|35 dollars|The trial pass lasts seven days.|How long can I try Summit Studio?|seven days
Summit Studio|Yoga|Morning yoga begins at 6 am.|When is early yoga at Summit Studio?|6 am|Each yoga class has 15 places.|How many participants can join a Summit yoga session?|15
Summit Studio|Swimming|The pool has six lanes.|How many swimming lanes does Summit have?|six|The water is maintained at 27 degrees Celsius.|What temperature is the Summit pool?|27 degrees
Summit Studio|Guests|A guest pass costs nine dollars.|How much is a Summit visitor pass?|nine dollars|Guests must be at least 18 years old.|How old must Summit guests be?|18
Summit Studio|Parking|Members receive two hours of free parking.|How long is Summit parking free for members?|two hours|Validate parking tickets at reception.|Where do Summit members validate their parking tickets?|reception
"""


def build():
    rows = []
    docs = {}
    for line in DATA.strip().splitlines():
        name, title, a, q, r, b, q2, r2 = line.split("|")
        doc = docs.setdefault(name, pdf.open())
        page = doc.new_page(width=480, height=360)
        page.draw_rect((0, 0, 480, 95), fill=(0.04, 0.21, 0.26), color=None)
        page.insert_text((28, 34), name, fontsize=12, color=(0.6, 0.9, 0.86))
        page.insert_text((28, 73), title, fontsize=25, fontname="hebo", color=(1, 1, 1))
        for y, text, question, answer in [(125, a, q, r), (205, b, q2, r2)]:
            assert (
                page.insert_textbox(
                    (28, y, 450, y + 65), text, fontsize=15, color=(0.08, 0.2, 0.28)
                )
                > 0
            )
            assert answer in text
            rows.append([name + ".pdf", len(doc), question, answer, text])
        page.insert_text(
            (28, 330), f"FICTIONAL POLICY     /     {len(doc):02}", fontsize=9
        )
    for name, doc in docs.items():
        doc.save(Path("examples") / (name + ".pdf"))
    with open("examples/questions.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["file", "page", "question", "answer", "evidence"])
        w.writerows(rows)


if __name__ == "__main__":
    build()
