"""Write the evaluation-cue and control design table."""
from lib import public_data

from lib.setup_io import arguments,emit,read


if __name__=='__main__':
    args=arguments(__doc__)
    table=read(args,'setup_interventions.csv')
    emit(args,'tab_interventions',table)
    print('evaluation_cues',len(table))
