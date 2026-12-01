# vivado -mode batch -source scripts/synth_milestone_3b.tcl [-tclargs -route]
set root [file normalize [file join [file dirname [info script]] ..]]
source [file join $root scripts model_roms.tcl]
if {![info exists top]} { set top two_layer_cnn }
if {![info exists report_dir]} { set report_dir milestone_3b_synth }
set output [file join $root vivado $report_dir]
file mkdir $output
set part xc7s50csga324-1

create_project -in_memory -part $part
set_param general.maxThreads 2
add_files [glob [file join $root rtl *.sv]]
add_files [model_rom_files $root]

set clock_xdc [file join $output clock.xdc]
set fp [open $clock_xdc w]
puts $fp {create_clock -period 10.000 [get_ports clk]}
close $fp
read_xdc $clock_xdc

synth_design -top $top -mode out_of_context -part $part
report_utilization -file [file join $output synth_utilization.rpt]
report_timing_summary -file [file join $output synth_timing.rpt]
write_checkpoint -force [file join $output synth.dcp]

if {$argc == 1 && [lindex $argv 0] eq "-route"} {
    opt_design
    place_design
    route_design
    report_utilization -file [file join $output routed_utilization.rpt]
    report_timing_summary -file [file join $output routed_timing.rpt]
    report_timing -delay_type min_max -max_paths 10 -file [file join $output routed_paths.rpt]
    report_route_status -file [file join $output route_status.rpt]
    write_checkpoint -force [file join $output routed.dcp]
}
