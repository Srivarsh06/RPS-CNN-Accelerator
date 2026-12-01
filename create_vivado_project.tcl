# In the Vivado Tcl console: cd <repo>; source create_vivado_project.tcl
# From a shell: vivado -mode batch -source create_vivado_project.tcl
set root [file normalize [file dirname [info script]]]
source [file join $root scripts model_roms.tcl]
set project_dir [file join $root vivado]
if {[info exists ::env(RPS_VIVADO_PROJECT_DIR)]} {
    set project_dir [file normalize $::env(RPS_VIVADO_PROJECT_DIR)]
}

create_project rps_cnn $project_dir -part xc7s50csga324-1 -force

add_files -fileset sources_1 [glob [file join $root rtl *.sv]]
add_files -fileset sources_1 [glob [file join $root mem selftest_*.mem]]
add_files -fileset sources_1 [model_rom_files $root]
add_files -fileset constrs_1 [file join $root constraints urbana_selftest.xdc]
set_property top selftest_top [get_filesets sources_1]
update_compile_order -fileset sources_1

# Select a simulation set with right-click -> Make Active in the Sources panel.
foreach {simset top} {
    sim_1 tb_mac_engine
    sim_selftest tb_selftest_top
    sim_requantize tb_requantize
    sim_memory tb_model_memories
    sim_activation tb_activation_bram
    sim_axi tb_inference_axi_lite
} {
    if {$simset ne "sim_1"} {
        create_fileset -simset $simset
    }
    add_files -fileset $simset [file join $root tb ${top}.sv]
    if {$simset eq "sim_requantize"} {
        add_files -fileset $simset [file join $root tb fixtures requant_vectors.mem]
    }
    set_property top $top [get_filesets $simset]
    set_property top_lib xil_defaultlib [get_filesets $simset]
    set_property xsim.simulate.runtime all [get_filesets $simset]
    update_compile_order -fileset $simset
}
puts "Created [file join $project_dir rps_cnn.xpr]"
