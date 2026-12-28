from examples.retrieval_corpus import Corpus


ALIASES = {
    "boat motor": "vessel engine",
    "fuel pump": "petrol pump",
    "emergency radio": "distress transmitter",
    "cargo lift": "freight elevator",
    "grow lamp": "plant light",
    "bread oven": "loaf baker",
    "luggage cart": "baggage trolley",
    "weather station": "meteorological instruments",
    "exercise bike": "stationary bicycle",
    "cutting blade": "trimming knife",
    "milk tank": "milk reservoir",
    "hauling truck": "dump lorry",
    "boarding bridge": "jetway",
}


def make_split(domains):
    corpora = []
    for i, (domain, prefix, equipment) in enumerate(domains):
        passages = {}
        cases = []
        for j, item in enumerate(equipment.split(", ")):
            keys = []
            action, synonym = (("Inspect", "check"), ("Repair", "fix"))[j % 2]
            attribute = ("warranty expiry", "replacement cost", "manufacturer", "weight")[j % 4]
            alias = ALIASES.get(item, item)
            for side, location in enumerate(("east", "west")):
                number = 42 + 2 * j + side
                code = f"{prefix}-{number}"
                key = f"unit-{number}"
                keys.append(key)
                paraphrase = (f"how do I {synonym} the {alias} on the {location} side"
                              if j % 3 else f"{location} {alias} {synonym} instructions")
                passages[key] = f"{code} {action} {location} {item}"
                cases.extend((
                    ("paraphrase", paraphrase, (key,)),
                    ("near match", f"{item} {location}", (key,)),
                    ("exact code", code, (key,)),
                    ("absent code", f"{prefix}-{number + 30}", ()),
                    ("missing attribute", f"{location} {item} {attribute}", ()),
                ))
            cases.append(("both locations", f"{item} service tasks", tuple(keys)))

        archived = f"{domain} retirement register"
        restricted = f"{domain} access roster"
        foreign = domains[i - 1][1]
        cases.extend((
            ("inactive", archived, ()),
            ("out of scope", restricted, ()),
            ("other collection", f"lookup {foreign}-42", ()),
        ))
        corpora.append(Corpus(domain, passages, archived, restricted, tuple(cases)))
    return tuple(corpora)


CALIBRATION = make_split((
    ("warehouse", "WH", "cargo lift, pallet scale, loading ramp, conveyor belt, packing table, "
     "freight door, barcode reader, storage rack, sorting chute, forklift charger"),
    ("theater", "TH", "stage curtain, spotlight, sound board, ticket booth, orchestra rail, "
     "costume rack, prop cart, projector, lighting console, speaker array"),
))

EVALUATION = make_split((
    ("marina", "BN", "boat motor, fuel pump, mooring post, signal lamp, dock ladder, "
     "launch ramp, rescue boat, anchor chain, sail winch, emergency radio"),
    ("greenhouse", "GH", "misting nozzle, irrigation valve, seed tray, shade screen, grow lamp, "
     "potting bench, humidity sensor, drainage pipe, roof vent, watering hose"),
    ("bakery", "BK", "bread oven, dough mixer, flour bin, cooling rack, pastry cutter, "
     "proofing cabinet, glazing brush, loaf slicer, dough roller, sugar dispenser"),
    ("railway", "RW", "platform clock, ticket machine, track switch, crossing gate, brake lever, "
     "station sign, luggage cart, signal relay, carriage door, engine coupling"),
    ("observatory", "OB", "telescope mount, dome shutter, star tracker, guide camera, lens cover, "
     "mirror cell, focus knob, filter wheel, weather station, solar shield"),
    ("gym", "GY", "rowing machine, exercise bike, balance beam, weight bench, climbing wall, "
     "running mat, squat rack, cable pulley, jump rope, boxing bag"),
    ("printshop", "PS", "ink cartridge, paper feeder, binding press, cutting blade, output tray, "
     "print head, folding machine, stamp pad, drying tunnel, plate cylinder"),
    ("dairy", "DY", "milk tank, cream separator, cheese vat, butter churn, bottle filler, "
     "yogurt cooler, curd knife, whey filter, milking stall, pasteurizer"),
    ("quarry", "QY", "rock crusher, gravel sieve, drill bit, hauling truck, dust collector, "
     "stone saw, hopper gate, loader bucket, weighbridge, crushing jaw"),
    ("airport", "AP", "runway light, radar antenna, boarding bridge, baggage carousel, tow bar, "
     "windsock, cabin stairs, landing beacon, hangar door, deicing rig"),
))
