"""Regenerate the versioned Antwerp J2 network from its netconvert fragment."""
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse
import hashlib
import subprocess

ORIGINAL_SHA256 = "b246e9af5d2b5d8abec14b91a978de27d5582f29c45683cd169fd06a7d942459"
CANDIDATE_SHA256 = "e99a57a88583f75977e27a2a7b75c16d2953421efdc6547c4f9708ceb0727579"


def generate(original, out, exe):
    source = Path(__file__).resolve().parents[2] / "sumo_new" / "j107_j2"
    if hashlib.sha256(original.read_bytes()).hexdigest() != ORIGINAL_SHA256:
        raise ValueError("J2 is tied to the original Antwerp network fingerprint")
    if out.resolve() == original.resolve():
        raise ValueError("Write J2 to a separate file")
    if out.exists():
        raise FileExistsError(out)
    version = subprocess.check_output([exe, "--version"], text=True).splitlines()[0]
    print(version)
    old = ET.parse(original).getroot()
    speed = "33.3333333333"
    mapping = (0, 1, 3, 4, 5)
    taper, wide = "J107_taper", "J107_expanded"
    node1, node2, node3 = "J107", "J107_widen", "J107_end"
    fragment = out.with_name(out.name + ".fragment")
    if fragment.exists():
        raise FileExistsError(fragment)
    subprocess.run([exe, "-c", str(source / "fragment.netccfg"),
                    "--output-file", str(fragment.resolve())], check=True)
    part=ET.parse(fragment).getroot()
    jids={node1,node2,node3}
    old.remove(old.find("./edge[@id=':J107_0']"))
    old.remove(old.find("./junction[@id='J107']"))
    old.find("./edge[@id='E82']").set("from",node3)
    for r in old.findall("connection"):
        if r.get("from")==":J107_0" or (r.get("from"),r.get("to"))==("E78","E82"):
            old.remove(r)
    for e in part.findall("edge"):
        id=e.get("id")
        if id in (taper,wide) or any(id.startswith(f":{j}_") for j in jids):
            for l in e.findall("lane"):
                l.set("speed",speed)
            old.insert(next(i for i,x in enumerate(old) if x.tag=="junction"),deepcopy(e))
    for j in part.findall("junction"):
        if j.get("id") in jids:
            old.insert(next(i for i,x in enumerate(old) if x.tag=="connection"),deepcopy(j))
    for c in part.findall("connection"):
        if c.get("from") in ("E78",taper,wide) or any(c.get("from").startswith(f":{j}_") for j in jids):
            old.append(deepcopy(c))
    lane={l.get("id"):l for e in old.findall("edge") for l in e.findall("lane")}
    def via(src,dst,i,k):
        r=next(c for c in old.findall("connection") if (c.get("from"),c.get("to"),c.get("fromLane"),c.get("toLane"))==(src,dst,str(i),str(k)))
        return float(lane[r.get("via")].get("length"))
    def length(i,k):
        return sum(float(lane[x].get("length")) for x in (f"{taper}_{i}",f"{wide}_{k}")) + via("E78",taper,i,i)+via(taper,wide,i,k)+via(wide,"E82",k,k)
    print("Pre-normalization lengths",[length(i,k) for i,k in enumerate(mapping)])
    # Preserve the exact route distance of each existing straight longitudinal continuation.
    for i,k in enumerate(mapping):
        l=lane[f"{taper}_{i}"]; l.set("length", f'{float(l.get("length")) + 125.36 - length(i,k):.2f}')
    actual=[round(length(i,k),3) for i,k in enumerate(mapping)]
    assert all(abs(d-125.36)<.011 for d in actual)
    assert len(old.findall(f"./edge[@id='{taper}']/lane"))==5 and len(old.findall(f"./edge[@id='{wide}']/lane"))==6
    assert all(x.get("type")=="priority" for x in old.findall("junction") if x.get("id") in jids)
    ET.indent(old,space="  ")
    ET.ElementTree(old).write(out, encoding="utf-8", xml_declaration=True)
    candidate_hash = hashlib.sha256(out.read_bytes()).hexdigest()
    if candidate_hash != CANDIDATE_SHA256:
        raise RuntimeError(f"Generated output differs from verified J2: {candidate_hash}")
    print(f"J2 SHA-256 {candidate_hash}; five continuations (m): {actual}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--original", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--netconvert", default="netconvert")
    args = cli.parse_args()
    generate(args.original, args.output, args.netconvert)
