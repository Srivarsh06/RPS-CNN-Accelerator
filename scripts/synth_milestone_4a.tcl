# vivado -mode batch -source scripts/synth_milestone_4a.tcl [-tclargs -route]
set top full_cnn
set report_dir milestone_4a_synth
source [file join [file dirname [info script]] synth_milestone_3b.tcl]
