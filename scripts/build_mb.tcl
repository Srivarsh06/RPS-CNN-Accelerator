# Build the MicroBlaze board design and export the hardware for Vitis.
#   vivado -mode batch -source scripts/build_mb.tcl
# Writes vivado/rps_cnn.runs/impl_1/mb_cnn_top.bit and vivado/mb_cnn_top.xsa,
# plus timing and utilization reports in docs/.
set root [file normalize [file join [file dirname [info script]] ..]]
open_project [file join $root vivado rps_cnn.xpr]
set_property top mb_cnn_top [get_filesets sources_1]
set_property constrset constrs_1 [get_runs synth_1]
set_property constrset constrs_1 [get_runs impl_1]
reset_run synth_1
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "implementation failed"
}
open_run impl_1
report_timing_summary -max_paths 10 -file [file join $root docs mb_cnn_timing.txt]
report_utilization -file [file join $root docs mb_cnn_utilization.txt]
write_hw_platform -fixed -include_bit -force [file join $root vivado mb_cnn_top.xsa]
puts "XSA: [file join $root vivado mb_cnn_top.xsa]"
