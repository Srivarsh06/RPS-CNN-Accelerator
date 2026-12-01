# vivado -mode batch -source scripts/synth_milestone_2b.tcl
set root [file normalize [file join [file dirname [info script]] ..]]
source [file join $root scripts model_roms.tcl]
set output [file join $root vivado milestone_2b_synth]
file mkdir $output
set clock_xdc [file join $output clock.xdc]

# Synchronous module estimates in isolation. No pin constraints or implementation.
foreach {top clock} {
    requantize clk
    image_roms clk
    cnn_parameters_rom clk
    activation_bram clk
    inference_axi_lite aclk
} {
    create_project -in_memory -part xc7s50csga324-1
    set_param general.maxThreads 2
    add_files [glob [file join $root rtl *.sv]]
    add_files [model_rom_files $root]
    set fp [open $clock_xdc w]
    puts $fp "create_clock -period 10.000 \[get_ports $clock\]"
    close $fp
    read_xdc $clock_xdc
    synth_design -top $top -mode out_of_context -part xc7s50csga324-1
    report_utilization -file [file join $output ${top}_utilization.rpt]
    report_timing_summary -file [file join $output ${top}_timing.rpt]
    set memories [llength [get_cells -quiet -hier -filter {REF_NAME =~ RAMB*}]]
    puts "MILESTONE_2B $top BRAM_PRIMITIVES $memories"
    close_project
}
