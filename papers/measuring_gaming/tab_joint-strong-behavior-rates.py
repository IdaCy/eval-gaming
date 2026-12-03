"""Reproduce the joint-strong-behavior-rates table."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.paper_tables import behavior_rates
from lib.by_behaviour import point_estimates

if __name__=="__main__":
    a=arguments("joint-strong-behavior-rates")
    reference=point_estimates(a.tables)
    write(reference,a,"tab_joint-strong-behavior-rates_reference_mean")
    write(behavior_rates(a.tables,reference),a,"tab_joint-strong-behavior-rates")
