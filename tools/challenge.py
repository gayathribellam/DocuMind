"""Fictional challenge set. Gold fields are never passed to the retriever."""
from pathlib import Path
import csv
import pymupdf as pdf

ROOT=Path("benchmark")
items=[
("Fern Camp",[
("Arrival","Cabins become available at 16:30. Late arrivals collect a brass key from the ranger.","When can I first get into my cabin at Fern Camp?","16:30"),
("Meals","The kitchen stops taking dinner orders at 19:15. Breakfast is served at sunrise.","How late can I request an evening meal at Fern Camp?","19:15"),
("Pets","Dogs must stay on the eastern trail. Carriers are required on the shuttle.","Where may I walk my puppy at Fern Camp?","eastern trail"),
("Boats","Canoe rentals require a deposit of 45 credits. The pier closes in high winds.","How much money is held when I hire a canoe at Fern Camp?","45 credits"),
("Weather","In thunderstorms guests meet in the stone lodge. Staff take attendance there.","Where should Fern Camp guests assemble during lightning?","stone lodge"),
("Bookings","Change a reservation at least 72 hours before arrival. No changes by telephone.","How far ahead must a Fern Camp stay be rescheduled?","72 hours")]),
("Rock Camp",[
("Arrival","Cabins become available at 14:00. Late arrivals collect a key from reception.","What is the earliest cabin check-in time at Rock Camp?","14:00"),
("Meals","The kitchen stops taking dinner orders at 20:45. Lunch is served on the terrace.","When is the cutoff for supper orders at Rock Camp?","20:45"),
("Pets","Dogs must stay on the western trail. No pets are allowed by the lake.","Which path allows dogs at Rock Camp?","western trail"),
("Boats","Canoe rentals require a deposit of 60 credits. Life jackets are included.","What deposit is needed to rent a canoe at Rock Camp?","60 credits"),
("Weather","In thunderstorms guests meet in the oak hall. Stay clear of windows.","Where is the storm gathering point at Rock Camp?","oak hall"),
("Bookings","Change a reservation at least 48 hours before arrival. Email the front desk.","How much notice does Rock Camp require for booking changes?","48 hours")]),
("Quartz Lab",[
("Access","Evening visitors must carry a violet badge. Day visitors sign in at the front desk.","Which badge color is required after dark at Quartz Lab?","violet"),
("Storage","Keep reference slides in cabinet R17. Bulk supplies belong downstairs.","Where are the comparison slides kept at Quartz Lab?","R17"),
("Returns","Loaned microscopes must be returned within 11 days. Late notices are sent by email.","How long can I borrow a microscope from Quartz Lab?","11 days"),
("Reporting","Send equipment faults to the cobalt team. Account requests go to reception.","Who handles broken instruments at Quartz Lab?","cobalt team"),
("Training","The induction course takes 95 minutes. Repeat attendance is optional.","How long is orientation at Quartz Lab?","95 minutes"),
("Shipping","Couriers collect outbound parcels on Thursdays. Letters leave every day.","When are packages picked up from Quartz Lab?","Thursdays")])]
def build():
    ROOT.mkdir(exist_ok=True)
    rows=[]
    for title,sections in items:
        with pdf.open() as doc:
            for i,(heading,body,question,gold) in enumerate(sections,1):
                page=doc.new_page()
                page.insert_text((42,60),title+" / "+heading,fontsize=18)
                page.insert_textbox((42,95,490,280),body,fontsize=12)
                rows.append(("single",question,"",f"{title}:{i}",gold))
            doc.save(ROOT/(title+".pdf"))
    with pdf.open() as doc:
        page=doc.new_page()
        page.insert_text((40,60),"Workshop fees",fontsize=18)
        for i,row in enumerate([("Course","Fee","Seats"),("Ink","24 credits","13"),("Clay","38 credits","17"),("Wood","51 credits","9")]):
            for j,val in enumerate(row):
                x,y=40+j*120,90+i*30
                page.draw_rect((x,y,x+120,y+30))
                page.insert_text((x+6,y+20),val)
        doc.save(ROOT/"Workshop.pdf")
    rows.extend([
    ("table","How many seats are there for Clay?","","Workshop:1","17"),
    ("table","What is the price of the Wood course?","","Workshop:1","51 credits"),
    ("table","How much does Ink cost?","","Workshop:1","24 credits"),
    ("multi","Compare the canoe deposits at Fern Camp and Rock Camp.","","Fern Camp:4|Rock Camp:4","45 credits|60 credits"),
    ("multi","At Fern Camp, when do cabins open and when do dinner orders end?","","Fern Camp:1|Fern Camp:2","16:30|19:15"),
    ("multi","Which badge do evening visitors need and who handles equipment faults at Quartz Lab?","","Quartz Lab:1|Quartz Lab:4","violet|cobalt team"),
    ("follow","How long can I keep it?","Can I borrow a microscope from Quartz Lab?","Quartz Lab:3","11 days"),
    ("follow","And at Rock Camp?","What is the canoe rental deposit at Fern Camp?","Rock Camp:4","60 credits"),
    ("follow","What color should it be?","Do evening visitors need a badge at Quartz Lab?","Quartz Lab:1","violet"),
    ("absent","What is the Wi-Fi password at Fern Camp?","","",""),
    ("absent","What is the hourly wage at Quartz Lab?","","",""),
    ("absent","How much is the airport taxi from Rock Camp?","","","")])
    with open(ROOT/"questions.csv","w",newline="",encoding="utf8") as out:
        writer=csv.writer(out)
        writer.writerow(["kind","question","previous","pages","facts"])
        writer.writerows(rows)
if __name__=="__main__":
    build()
