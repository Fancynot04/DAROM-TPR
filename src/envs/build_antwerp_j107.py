"""Regenerate the versioned Antwerp J2 network from its netconvert fragment."""

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

ORIGINAL_SHA256 = "b246e9af5d2b5d8abec14b91a978de27d5582f29c45683cd169fd06a7d942459"
CANDIDATE_SHA256 = "e99a57a88583f75977e27a2a7b75c16d2953421efdc6547c4f9708ceb0727579"
TAPER = "J107_taper"
EXPANDED = "J107_expanded"
JUNCTIONS = {"J107", "J107_widen", "J107_end"}
CONTINUATIONS = (0, 1, 3, 4, 5)
ORIGINAL_LENGTH = 125.36
LANE_SPEED = "33.3333333333"


def continuation_length(connection_lanes, lanes, incoming, outgoing):
    legs = (
        ("E78", TAPER, incoming, incoming),
        (TAPER, EXPANDED, incoming, outgoing),
        (EXPANDED, "E82", outgoing, outgoing),
    )
    path = [f"{TAPER}_{incoming}", f"{EXPANDED}_{outgoing}"]
    path.extend(connection_lanes[leg] for leg in legs)
    return sum(float(lanes[lane_id].get("length")) for lane_id in path)


def generate(original, output, netconvert):
    if hashlib.sha256(original.read_bytes()).hexdigest() != ORIGINAL_SHA256:
        raise ValueError("J2 is tied to the original Antwerp network fingerprint")
    fragment = output.with_name(output.name + ".fragment")
    for path in (output, fragment):
        if path.exists():
            raise FileExistsError(path)

    source = Path(__file__).resolve().parents[2] / "sumo_new" / "j107_j2"
    version = subprocess.check_output([netconvert, "--version"], text=True).splitlines()[0]
    print(version)
    subprocess.run(
        [netconvert, "-c", str(source / "fragment.netccfg"),
         "--output-file", str(fragment.resolve())],
        check=True,
    )
    original_net = ET.parse(original).getroot()
    local_net = ET.parse(fragment).getroot()
    original_net.remove(original_net.find("./edge[@id=':J107_0']"))
    original_net.remove(original_net.find("./junction[@id='J107']"))
    original_net.find("./edge[@id='E82']").set("from", "J107_end")
    for link in original_net.findall("connection"):
        if link.get("from") == ":J107_0" or (link.get("from"), link.get("to")) == ("E78", "E82"):
            original_net.remove(link)

    internals = tuple(f":{junction}_" for junction in sorted(JUNCTIONS))
    for edge in local_net.findall("edge"):
        edge_id = edge.get("id")
        if edge_id in (TAPER, EXPANDED) or edge_id.startswith(internals):
            for lane in edge.findall("lane"):
                lane.set("speed", LANE_SPEED)
            first_junction = next(i for i, node in enumerate(original_net) if node.tag == "junction")
            original_net.insert(first_junction, deepcopy(edge))
    for junction in local_net.findall("junction"):
        if junction.get("id") in JUNCTIONS:
            first_link = next(i for i, node in enumerate(original_net) if node.tag == "connection")
            original_net.insert(first_link, deepcopy(junction))
    for link in local_net.findall("connection"):
        origin = link.get("from")
        if origin in ("E78", TAPER, EXPANDED) or origin.startswith(internals):
            original_net.append(deepcopy(link))

    lanes = {lane.get("id"): lane for lane in original_net.findall("edge/lane")}
    connection_lanes = {
        (link.get("from"), link.get("to"), int(link.get("fromLane")), int(link.get("toLane"))):
            link.get("via")
        for link in original_net.findall("connection")
    }
    # Match the original longitudinal distance across J107 for each continuing lane.
    distances = []
    for incoming, outgoing in enumerate(CONTINUATIONS):
        distance = continuation_length(connection_lanes, lanes, incoming, outgoing)
        lane = lanes[f"{TAPER}_{incoming}"]
        adjusted = float(lane.get("length")) + ORIGINAL_LENGTH - distance
        lane.set("length", f"{adjusted:.2f}")
        distances.append(round(continuation_length(connection_lanes, lanes, incoming, outgoing), 3))
    if distances != [ORIGINAL_LENGTH] * len(CONTINUATIONS):
        raise ValueError(f"Unexpected J2 continuation lengths: {distances}")

    ET.indent(original_net, space="  ")
    candidate = ET.tostring(original_net, encoding="utf-8", xml_declaration=True)
    candidate_hash = hashlib.sha256(candidate).hexdigest()
    if candidate_hash != CANDIDATE_SHA256:
        raise RuntimeError(f"Generated output differs from verified J2: {candidate_hash}")
    output.write_bytes(candidate)
    print(f"J2 SHA-256 {candidate_hash}; five continuations (m): {distances}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--original", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--netconvert", default="netconvert")
    args = cli.parse_args()
    generate(args.original, args.output, args.netconvert)
