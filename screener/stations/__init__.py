"""One file per movement test"""

from .balance_hop import BalanceHop
from .deep_squat import DeepSquat
from .landing import Landing
from .overhead_reach import OverheadReach
from .single_leg_squat import SingleLegSquat
from .tuck_jump import TuckJump


def build_stations():
    """The tests in the order they run"""
    return [Landing(), DeepSquat(), SingleLegSquat("L"), SingleLegSquat("R"),
            TuckJump(), BalanceHop("L"), BalanceHop("R"), OverheadReach()]


def by_slug():
    return {s.slug: s for s in build_stations()}
