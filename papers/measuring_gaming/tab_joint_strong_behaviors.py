"""Compute the joint-strong-behaviors table from selected feature directions."""
from lib import public_data
from lib.frames_ensemble import arguments,write
from lib.behaviors import strong_behaviors,qualified

if __name__=="__main__":
    a=arguments("joint-strong-behaviors")
    write(strong_behaviors(a.tables),a,"tab_joint-strong-behaviors")
    write(qualified(a.tables),a,"qualified_features")
