"""Generate independent statistical-background cases using a hash-verified single-Ego template."""
from copy import deepcopy
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

from src.envs.j2_common import FROZEN
from src.envs.statistical_background import generate
from src.experiment_tracking import sha256


def generate_case(folder, seed, tier, template_config, template_route_sha):
    if tier not in ("Easy", "Medium", "Hard"):
        raise ValueError(f"Unknown J2 tier {tier}")
    reference = ET.parse(template_config)
    path = template_config.parent / reference.find("input/route-files").get("value")
    if sha256(path) != template_route_sha:
        raise ValueError("Unexpected template route")
    template = ET.parse(path)
    ego = deepcopy(template.find("trip[@id='ego']"))
    if (ego.get("from"), ego.get("to")) != ("O3", "D3"):
        raise ValueError("Unexpected Ego OD")
    warmup = 200 if tier == "Hard" else 100
    ego.set("depart", str(warmup))
    generate(FROZEN / "statistical-scenarios.yaml", folder, demand_seed=seed, sumo_seed=seed, tiers=(tier,))
    route = ET.parse(folder / tier.lower() / f"Antwerp_J2_{tier.lower()}.rou.xml")
    root = route.getroot()
    root.insert(0, deepcopy(template.find("vType[@id='ego']")))
    index = next(i for i, elem in enumerate(root) if elem.tag == "trip" and float(elem.get("depart")) > warmup)
    root.insert(index, ego)
    target = folder / "ego.rou.xml"
    route.write(target, encoding="utf-8", xml_declaration=True)
    for key in ("net-file", "additional-files"):
        option = reference.find(f"input/{key}")
        option.set("value", str((template_config.parent / option.get("value")).resolve()))
    reference.find("input/route-files").set("value", target.name)
    reference.find("random_number/seed").set("value", str(seed))
    cfg = folder / "episode.sumocfg"
    reference.write(cfg, encoding="utf-8", xml_declaration=True)
    return cfg, sha256(target)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tier", choices=("Easy", "Medium", "Hard"), default="Medium")
    p.add_argument("--template-config", type=Path, required=True)
    p.add_argument("--template-route-sha256", required=True)
    args = p.parse_args()
    print(*generate_case(args.output, args.seed, args.tier, args.template_config, args.template_route_sha256))
