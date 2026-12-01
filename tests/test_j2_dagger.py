import pytest
import torch

from src.j2_dagger import stratum_weights
from src.j2_dagger_data import confidence, reserved
from src.j2_dagger_metrics import recovery_events


def ramp(remaining=90.):
    lane = dict(front=[], rear=[], legal_lateral_neighbor=True)
    return dict(sample_status="available", ego=dict(road="E75", lane=0, speed_mps=2.,
        lane_remaining_m=remaining, min_lane_changes_signed=0), control=dict(physical_request=None,
        request_phase="none", uncertainty_reason=None),lanes=dict(current=lane.copy(),left=lane.copy()))


def test_joint_request_supervision_and_ramp_end():
    assert confidence(ramp(),4.,1,True,False) == (True, True, True, "joint_request")
    assert confidence(ramp(2.),4.,0,False,False)[:2] == (False, False)
    assert confidence(ramp(),4.,0,False,False)[:2] == (True,False)
    frame=ramp()
    frame["lanes"]["current"]["front"]=[dict(ttc_s=1.,ttc_status="valid")]
    assert not confidence(frame,4.,1,True,False)[0]
    assert confidence(frame,-3.,0,True,False)[0]
    assert not confidence(frame,-3.,0,True,True)[0]


def test_stratified_draw_keeps_conditional_acceleration_joint_and_caps_stall_runs():
    d=dict(seed=torch.tensor([5]*6),block=torch.tensor([0,0,1,2,3,4]),
           stratum=torch.tensor([0,0,0,1,1,0]),lon=torch.tensor([1,1,1,1,0,1],dtype=torch.bool),
           coupled=torch.tensor([0,0,0,0,0,1],dtype=torch.bool))
    assert stratum_weights(d).tolist()==[.25,.25,.5,1.,0.,0.]
    assert reserved(22001) and reserved(22050) and reserved(49020) and not reserved(52001)


def test_recovery_counts_one_low_excursion_even_when_it_spans_an_edge():
    frames=[dict(time=i/10,ego=dict(lane_id="E75_0" if i<7 else "E76_0",speed_mps=v))
            for i,v in enumerate([.4,0.,0.,2.,6.,4.,1.]+[5.]*10)]
    events,last=recovery_events(frames)
    assert last=="E76_0" and len(events)==1 and events[0]["success"]
    events,_=recovery_events(frames[:10])
    assert len(events)==1 and not events[0]["success"]
