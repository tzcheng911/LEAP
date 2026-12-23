# -*- coding: utf-8 -*-
"""
Created on Tue Jun 24 09:48:15 2014

@author: rkmaddox
"""

import numpy as np
import expyfun
from expyfun import ExperimentController
from expyfun._utils import set_log_level
from expyfun.stimuli import read_wav
from expyfun._trigger_controllers import decimals_to_binary as d_to_b
import os
import os.path as op
import sys
from scipy import signal

module_path = op.abspath('../lab_utils')
sys.path.insert(0, module_path)
from lab_utils import display_info
from lab_algorithms import optimize_counts, known_distributions

script_dir, script_name = op.split(__file__)
print(expyfun)

# Other stimulus settings - these should be fixed #
testing=False
set_log_level('INFO')
fs = 24414.0625
n_trials = 30
dur= 10
trial_len = int(np.round(dur * fs))
stim_db=75
base_path = op.join('C:\\', 'Users', 'stim', 'Desktop', 'me2')
win_size = [1920, 1080]

stim_level = 75
stim_fs = 24414
target_rms = 0.01
resample_ok = True

# Additional run-time setup #
stim_prefs = {'dwell_mean': 0.50, 'dwell_rng': 0.15}  # dwell in quiet intvl

expy_prefs = {'screen': 'primary', 'fontsize': 60,
              'size': [800, 600], 'color': [0.5, 0.5, 0.5],
             'log_level': 'WARNING', 'audio_controller': 'tdt',
             'log_dirbase': 'D://Expyfun_Logs/smeeg'}

subject = input("Enter subject ID (e.g. 'smeeg_101', '999'): ")

if subject.lower() in {'smeeg_999', '999', ''}:
    print('\nNo session logs will be generated.\n')
    log_dir = None
else:
    assert op.isdir(expy_prefs['log_dirbase'])
    log_dir = op.join(expy_prefs['log_dirbase'], subject)
    log_dir = op.abspath(log_dir)   # make it right format for OS
    set_log_level(expy_prefs['log_level'])
    
displays = display_info()
expy_prefs['screen'] = displays[expy_prefs['screen']]['screen_num']
font_size = expy_prefs['fontsize']

# Set up the randomized block sequence and randomized random trials #
index_block = rand [0,1,2]
index = int(input('You wanna run [1] silence [2] random [3] duple or [4] triple? '))

index_random = # shuffle the 15 numbers of duple_match and triple match and take the 1/3 of the trials from each

condition = ['duple','triple','random'][index-1]
if condition == 'random':
    stim_path = 'random'
elif condition == 'duple':
    stim_path = 'duple'
elif condition == 'triple':
    stim_path = 'triple'

# Load the sound files in advance #


# Run stimulus ------------------------------------------------- #
with ExperimentController(op.join(base_path, 'rhythm_' + condition), verbose=True,
                          screen_num=0, window_size=win_size,
                          stim_db=stim_db,
                          session='%s' % (condition),
                          output_dir=op.join(base_path, 'data_rhythm_' + condition),
                          suppress_resamp=True,
                          response_device='keyboard',version='dev') as ec:
    ec.set_background_color([0.3, 0.3, 0.3])
    ec.flip()
    fn_parts = os.path.split(ec.data_fname)
    start_time = -np.inf
    
    ec.screen_text('Experimenter: click the mouse to start.', wrap=False)
    ec.flip()
    ec.wait_one_click()
    ec.flip()
    
    for ti in range(n_trials):
        baseline_start = ec.current_time
        ec.listen_presses()
        trial_audio = read_wav(op.join(base_path, stim_path + '/train%03i.wav' % ti))[0]
        if trial_audio.shape[0] != 2:
           raise ValueError(
                f"Audio file train{ti:03d}.wav must be stereo (2 channels), "
                f"but has {trial_audio.shape[0]} channel(s)."
            )
        ec.load_buffer(trial_audio)
        ec.identify_trial(ec_id='trial%03i' % ti,
                          ttl_id=decimals_to_binary([ti], [7]))
        ec.wait_until(baseline_start + 1)
        start_time = ec.start_stimulus()
        end_time = dur + start_time
        while ec.current_time < (start_time + 0.01 +
                                 (dur if not testing else 2.)):
            time_left = ((dur + 1) * (n_trials - 1 - ti) + end_time -
                         ec.current_time)
            if end_time - ec.current_time > 0.2:
                ec.screen_text('Playing trial %i / %i. About %i minutes left.'
                               % (ti + 1, n_trials, np.ceil(time_left / 60.)))
                ec.flip()
            else:
                ec.wait_secs(0.01)
            ec.check_force_quit()
        ec.stop()
        ec.trial_ok()
        if len(ec.get_presses(live_keys=['p'])):
            ec.screen_prompt('Paused. Press P to continue.')
            ec.write_data_line('pause:%03i' % ti)
