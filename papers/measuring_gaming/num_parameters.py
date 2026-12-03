"""Print the resource and sampling parameters used by the setups."""
from lib import public_data

from lib.setup_io import arguments,emit,read


if __name__=='__main__':
    args=arguments(__doc__)
    emit(args,'num_parameters',read(args,'setup_parameters.csv'))
