"""Reproduce the joint-correlations table."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.paper_tables import TABLES

if __name__=="__main__":
    a=arguments("joint-correlations")
    write(TABLES["joint-correlations"](a.tables),a,"tab_joint-correlations")
