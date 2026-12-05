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
add_files -fileset sources_1 [glob [file join $root rtl board *.sv]]
add_files -fileset sources_1 [glob [file join $root third_party realdigital_hdmi_tx *.v]]
add_files -fileset sources_1 [glob [file join $root mem selftest_*.mem]]
add_files -fileset sources_1 [model_rom_files $root]

# Lab 7 clocking: 100 MHz in, 25 MHz pixel clock and 125 MHz TMDS serializer clock,
# plus a 100 MHz output for the CNN so every clock comes from (and is constrained by) the MMCM.
create_ip -name clk_wiz -vendor xilinx.com -library ip -version 6.0 -module_name clk_wiz_0
set_property -dict [list \
    CONFIG.PRIM_IN_FREQ {100.000} \
    CONFIG.CLKOUT2_USED {true} \
    CONFIG.CLKOUT3_USED {true} \
    CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {25.000} \
    CONFIG.CLKOUT2_REQUESTED_OUT_FREQ {125.000} \
    CONFIG.CLKOUT3_REQUESTED_OUT_FREQ {100.000} \
    CONFIG.RESET_TYPE {ACTIVE_HIGH} \
    CONFIG.RESET_PORT {reset} \
] [get_ips clk_wiz_0]

# MicroBlaze block design (UART, timer, game GPIO, AXI master port for the CNN)
source [file join $root scripts mb_block.tcl]
make_wrapper -files [get_files mb_block.bd] -top
add_files -norecurse [file join $project_dir rps_cnn.gen sources_1 bd mb_block hdl mb_block_wrapper.v]

# Default board top: MicroBlaze + CNN + HDMI (constrs_1). The other two board tops keep
# their own pin files; to build one, set it as top and make its constraint set active:
#   hdmi_demo_top  constrs_hdmi_demo   (switch-driven CNN demo, no processor)
#   selftest_top   constrs_selftest    (MAC self-test)
add_files -fileset constrs_1 [file join $root constraints urbana_mb_cnn.xdc]
create_fileset -constrset constrs_hdmi_demo
add_files -fileset constrs_hdmi_demo [file join $root constraints urbana_hdmi_demo.xdc]
create_fileset -constrset constrs_selftest
add_files -fileset constrs_selftest [file join $root constraints urbana_selftest.xdc]
set_property top mb_cnn_top [get_filesets sources_1]
update_compile_order -fileset sources_1

# Select a simulation set with right-click -> Make Active in the Sources panel.
foreach {simset top} {
    sim_1 tb_mac_engine
    sim_selftest tb_selftest_top
    sim_requantize tb_requantize
    sim_memory tb_model_memories
    sim_activation tb_activation_bram
    sim_axi tb_inference_axi_lite
    sim_conv1_pool1 tb_conv1_pool1
    sim_two_layer_cnn tb_two_layer_cnn
    sim_cnn_argmax tb_cnn_argmax
    sim_full_cnn tb_full_cnn
    sim_video tb_video_overlay
    sim_demo_control tb_demo_control
    sim_hdmi_top tb_hdmi_demo_top
    sim_upload tb_cnn_upload_system
} {
    if {$simset ne "sim_1"} {
        create_fileset -simset $simset
    }
    add_files -fileset $simset [file join $root tb ${top}.sv]
    if {$simset eq "sim_requantize"} {
        add_files -fileset $simset [file join $root tb fixtures requant_vectors.mem]
    }
    set golden_layers {}
    if {$simset eq "sim_conv1_pool1"} { set golden_layers {1} }
    if {$simset in {sim_two_layer_cnn sim_full_cnn}} { set golden_layers {1 2} }
    if {$simset in {sim_demo_control sim_hdmi_top}} {
        set fixture [file join $root mem milestone_2a expected_prediction.mem]
        add_files -fileset $simset $fixture
        set_property used_in simulation [get_files -of_objects [get_filesets $simset] $fixture]
    }
    if {$simset eq "sim_full_cnn"} {
        add_files -fileset $simset [file join $root tb tb_two_layer_cnn.sv]
    }
    if {$simset in {sim_full_cnn sim_upload}} {
        foreach tensor {logits prediction} {
            set fixture [file join $root mem milestone_2a expected_${tensor}.mem]
            add_files -fileset $simset $fixture
            set_property used_in simulation [get_files -of_objects [get_filesets $simset] $fixture]
        }
    }
    foreach layer $golden_layers {
        foreach tensor {acc q relu pool} {
            set fixture [file join $root mem milestone_2a expected_conv${layer}_${tensor}.mem]
            add_files -fileset $simset $fixture
            set_property used_in simulation [get_files -of_objects [get_filesets $simset] $fixture]
        }
    }
    set_property top $top [get_filesets $simset]
    set_property top_lib xil_defaultlib [get_filesets $simset]
    set_property xsim.simulate.runtime all [get_filesets $simset]
    update_compile_order -fileset $simset
}
puts "Created [file join $project_dir rps_cnn.xpr]"
