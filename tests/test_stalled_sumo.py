"""Small deterministic SUMO fixtures for Stalled-v1 shadow mode."""

import pytest

from src.envs.route_lane_plan import RouteLaneNetwork
from src.envs.stalled import BLOCK_GRACE_SECONDS, StalledDetector
from src.envs.sumo_world import SumoWorld


EGO_TYPE = '<vType id="ego" length="4.2" minGap="2.5" accel="5" decel="5"/>'
ROUTE = "O3 E75 E76 E77 D3"


def observe_world(tmp_path, route, *, speed, first_pos, leader_speed=None, scheduled=False):
    fixture = tmp_path / "stalled.rou.xml"
    lead = ""
    if leader_speed is not None:
        lead = (f'<vehicle id="leader" type="ego" route="test" depart="0" '
                f'departLane="0" departPos="{first_pos+12}" departSpeed="{leader_speed}"/>')
    fixture.write_text(
        f'<routes>{EGO_TYPE}<route id="test" edges="{route}"/>{lead}'
        f'<vehicle id="ego_1" type="ego" route="test" depart="0" '
        f'departLane="0" departPos="{first_pos}" departSpeed="{speed}"/></routes>'
    )
    world = SumoWorld(route_file=fixture)
    detector = StalledDetector()
    samples = []
    try:
        conn = world.start()
        world.step()
        conn.vehicle.setLaneChangeMode("ego_1", 0)
        if scheduled:
            conn.vehicle.setStop("ego_1", route.split()[0], pos=first_pos+10, duration=20)
        else:
            conn.vehicle.setSpeedMode("ego_1", 0)
            conn.vehicle.setSpeed("ego_1", speed)
        if leader_speed is not None:
            conn.vehicle.setSpeedMode("leader", 0)
            conn.vehicle.setLaneChangeMode("leader", 0)
            conn.vehicle.setSpeed("leader", leader_speed)
        for _ in range(200 if scheduled else 101):
            samples.append(detector.sample(conn, "ego_1", conn.simulation.getTime()))
            world.step()
        return samples
    finally:
        world.close()


@pytest.mark.parametrize("speed, road, expected_progress", [(0, "O3", 0), (.6, "O3", 6), (0, "D3", 0)])
def test_unimpeded_stop_or_creep_in_sumo(tmp_path, speed, road, expected_progress):
    rows = observe_world(tmp_path, ROUTE if road == "O3" else "D3", speed=speed, first_pos=30)
    assert not any(r["would_stall"] for r in rows[:100])
    assert rows[-1]["road"] == road and rows[-1]["would_stall"]
    assert rows[-1]["valid_window_s"] == 10
    assert rows[-1]["window_progress_m"] == pytest.approx(expected_progress, abs=.01)
    assert rows[-1]["leader"] is None


@pytest.mark.parametrize("speed, reason", [(0, "leader_constrained"), (3, "progress_sufficient")])
def test_queue_or_normal_following_in_sumo(tmp_path, speed, reason):
    rows = observe_world(tmp_path, ROUTE, speed=speed, leader_speed=speed, first_pos=30)
    assert not any(r["would_stall"] for r in rows)
    assert rows[-1]["reason"] == reason
    assert rows[-1]["leader"]["id"] == "leader"


def test_sumo_scheduled_wait_resets_window(tmp_path):
    rows = observe_world(tmp_path, ROUTE, speed=2, first_pos=30, scheduled=True)
    assert sum(row["reason"] == "scheduled_stop" for row in rows) > 100
    assert not any(row["would_stall"] for row in rows)
    assert rows[-1]["valid_window_s"] == 0


def test_crossing_real_internal_edge_preserves_progress(tmp_path):
    rows = observe_world(tmp_path, "E76 E77 D3", speed=6, first_pos=860)
    roads = {row["road"] for row in rows}
    assert "E76" in roads and "E77" in roads and any(r.startswith(":J105") for r in roads)
    assert rows[-1]["valid_window_s"] == 10
    assert rows[-1]["window_progress_m"] == pytest.approx(60, abs=.1)
    assert not rows[-1]["would_stall"]


@pytest.mark.parametrize("match_route_links", [False, True])
def test_red_wait_and_clear_passage_on_same_junction(tmp_path, match_route_links):
    import shutil
    import subprocess

    netconvert = shutil.which("netconvert")
    if netconvert is None:
        pytest.skip("SUMO netconvert is required for this junction fixture")

    nodes = tmp_path / "crossing.nod.xml"
    edges = tmp_path / "crossing.edg.xml"
    network = tmp_path / "crossing.net.xml"
    routes = tmp_path / "crossing.rou.xml"
    nodes.write_text(
        '<nodes><node id="W" x="-100" y="0"/><node id="E" x="100" y="0"/>'
        '<node id="N" x="0" y="100"/><node id="S" x="0" y="-100"/>'
        '<node id="center" x="0" y="0" type="traffic_light"/></nodes>'
    )
    edges.write_text(
        '<edges><edge id="west" from="W" to="center"/><edge id="east" from="center" to="E"/>'
        '<edge id="north" from="N" to="center"/><edge id="south" from="center" to="S"/></edges>'
    )
    routes.write_text(
        f'<routes>{EGO_TYPE}<route id="test" edges="west east"/>'
        '<vehicle id="ego_1" type="ego" route="test" depart="0" departPos="90" departSpeed="0"/>'
        '</routes>'
    )
    subprocess.run([netconvert, "--node-files", str(nodes), "--edge-files", str(edges),
                    "--output-file", str(network)], check=True, capture_output=True)

    world = SumoWorld(route_file=routes)
    world.net_file = network
    detector = StalledDetector(BLOCK_GRACE_SECONDS if match_route_links else 0)
    try:
        conn = world.start()
        world.step()
        plan = (RouteLaneNetwork(network).plan(("west", "east"), conn.vehicle.getVehicleClass("ego_1"))
                if match_route_links else None)
        conn.vehicle.setSpeedMode("ego_1", 0)
        conn.vehicle.setSpeed("ego_1", 0)
        count = len(conn.trafficlight.getRedYellowGreenState("center"))
        conn.trafficlight.setRedYellowGreenState("center", "r" * count)
        for _ in range(101):
            row = detector.sample(conn, "ego_1", conn.simulation.getTime(), plan)
            assert not row["would_stall"] and row["reason"] == "traffic_signal"
            world.step()

        conn.trafficlight.setRedYellowGreenState("center", "G" * count)
        for i in range(101):
            row = detector.sample(conn, "ego_1", conn.simulation.getTime(), plan)
            assert row["would_stall"] is (i == 100)
            world.step()
        assert row["valid_window_s"] == 10
    finally:
        world.close()


def test_wrong_d3_lane_with_fallback_link_can_stall_without_external_blocker(tmp_path):
    route = tmp_path / "wrong-d3.rou.xml"
    route.write_text(
        f'<routes>{EGO_TYPE}<route id="d3" edges="E77 D3"/>'
        '<vehicle id="ego_1" type="ego" route="d3" depart="0" departLane="1" departSpeed="0"/>'
        '</routes>'
    )
    world = SumoWorld(route_file=route)
    detector = StalledDetector(BLOCK_GRACE_SECONDS)
    try:
        conn = world.start()
        world.step()
        vehicle = conn.vehicle
        vehicle.setLaneChangeMode("ego_1", 0)
        vehicle.setSpeed("ego_1", 0)
        lane = "E77_1"
        vehicle.moveTo("ego_1", lane, conn.lane.getLength(lane) - 2)
        assert vehicle.getNextLinks("ego_1")[0][0] == "D3_0"
        assert vehicle.getNextLinks("ego_1")[0][4] == ":J106_0_0"
        plan = RouteLaneNetwork(world.net_file).plan(("E77", "D3"), vehicle.getVehicleClass("ego_1"))
        assert not plan.passage_links[0, lane]
        for i in range(101):
            row = detector.sample(conn, "ego_1", conn.simulation.getTime(), plan)
            assert row["lane"] == lane
            assert row["would_stall"] is (i == 100)
            world.step()
        assert row["valid_window_s"] == 10
    finally:
        world.close()
