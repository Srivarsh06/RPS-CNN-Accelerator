# Urbana board pins for hdmi_demo_top. Pin numbers from the ECE 385 Lab 5 and Lab 7 constraints.
# No create_clock here: clk_wiz_0's own constraints already define the 100 MHz clock on Clk
# (a second definition overrides it and raises a critical warning).
set_property -dict {PACKAGE_PIN N15 IOSTANDARD LVCMOS33} [get_ports Clk]

# Buttons (BTN0 reset, BTN1 run) and switches SW2-SW0
set_property -dict {PACKAGE_PIN J2 IOSTANDARD LVCMOS25} [get_ports reset_rtl_0]
set_property -dict {PACKAGE_PIN J1 IOSTANDARD LVCMOS25} [get_ports run_btn]
set_property -dict {PACKAGE_PIN G1 IOSTANDARD LVCMOS25} [get_ports {sw[0]}]
set_property -dict {PACKAGE_PIN F2 IOSTANDARD LVCMOS25} [get_ports {sw[1]}]
set_property -dict {PACKAGE_PIN F1 IOSTANDARD LVCMOS25} [get_ports {sw[2]}]

# LEDs
set_property IOSTANDARD LVCMOS33 [get_ports {led[*]}]
set_property PACKAGE_PIN C13 [get_ports {led[0]}]
set_property PACKAGE_PIN C14 [get_ports {led[1]}]
set_property PACKAGE_PIN D14 [get_ports {led[2]}]
set_property PACKAGE_PIN D15 [get_ports {led[3]}]
set_property PACKAGE_PIN D16 [get_ports {led[4]}]
set_property PACKAGE_PIN F18 [get_ports {led[5]}]
set_property PACKAGE_PIN E17 [get_ports {led[6]}]
set_property PACKAGE_PIN D17 [get_ports {led[7]}]
set_property PACKAGE_PIN C17 [get_ports {led[8]}]
set_property PACKAGE_PIN B18 [get_ports {led[9]}]
set_property PACKAGE_PIN A17 [get_ports {led[10]}]
set_property PACKAGE_PIN B17 [get_ports {led[11]}]
set_property PACKAGE_PIN C18 [get_ports {led[12]}]
set_property PACKAGE_PIN D18 [get_ports {led[13]}]
set_property PACKAGE_PIN E18 [get_ports {led[14]}]
set_property PACKAGE_PIN G17 [get_ports {led[15]}]

# HEX displays
set_property IOSTANDARD LVCMOS25 [get_ports {hex_gridA[*] hex_segA[*] hex_gridB[*] hex_segB[*]}]
set_property PACKAGE_PIN G6 [get_ports {hex_gridA[0]}]
set_property PACKAGE_PIN H6 [get_ports {hex_gridA[1]}]
set_property PACKAGE_PIN C3 [get_ports {hex_gridA[2]}]
set_property PACKAGE_PIN B3 [get_ports {hex_gridA[3]}]
set_property PACKAGE_PIN E6 [get_ports {hex_segA[0]}]
set_property PACKAGE_PIN B4 [get_ports {hex_segA[1]}]
set_property PACKAGE_PIN D5 [get_ports {hex_segA[2]}]
set_property PACKAGE_PIN C5 [get_ports {hex_segA[3]}]
set_property PACKAGE_PIN D7 [get_ports {hex_segA[4]}]
set_property PACKAGE_PIN D6 [get_ports {hex_segA[5]}]
set_property PACKAGE_PIN C4 [get_ports {hex_segA[6]}]
set_property PACKAGE_PIN B5 [get_ports {hex_segA[7]}]
set_property PACKAGE_PIN F3 [get_ports {hex_segB[0]}]
set_property PACKAGE_PIN G5 [get_ports {hex_segB[1]}]
set_property PACKAGE_PIN J3 [get_ports {hex_segB[2]}]
set_property PACKAGE_PIN H4 [get_ports {hex_segB[3]}]
set_property PACKAGE_PIN F4 [get_ports {hex_segB[4]}]
set_property PACKAGE_PIN H3 [get_ports {hex_segB[5]}]
set_property PACKAGE_PIN E5 [get_ports {hex_segB[6]}]
set_property PACKAGE_PIN J4 [get_ports {hex_segB[7]}]
set_property PACKAGE_PIN E4 [get_ports {hex_gridB[0]}]
set_property PACKAGE_PIN E3 [get_ports {hex_gridB[1]}]
set_property PACKAGE_PIN F5 [get_ports {hex_gridB[2]}]
set_property PACKAGE_PIN H5 [get_ports {hex_gridB[3]}]

# HDMI
set_property -dict {PACKAGE_PIN V17 IOSTANDARD TMDS_33} [get_ports hdmi_tmds_clk_n]
set_property -dict {PACKAGE_PIN U16 IOSTANDARD TMDS_33} [get_ports hdmi_tmds_clk_p]
set_property -dict {PACKAGE_PIN U18 IOSTANDARD TMDS_33} [get_ports {hdmi_tmds_data_n[0]}]
set_property -dict {PACKAGE_PIN R17 IOSTANDARD TMDS_33} [get_ports {hdmi_tmds_data_n[1]}]
set_property -dict {PACKAGE_PIN T14 IOSTANDARD TMDS_33} [get_ports {hdmi_tmds_data_n[2]}]
set_property -dict {PACKAGE_PIN U17 IOSTANDARD TMDS_33} [get_ports {hdmi_tmds_data_p[0]}]
set_property -dict {PACKAGE_PIN R16 IOSTANDARD TMDS_33} [get_ports {hdmi_tmds_data_p[1]}]
set_property -dict {PACKAGE_PIN R14 IOSTANDARD TMDS_33} [get_ports {hdmi_tmds_data_p[2]}]

# Buttons, switches, LEDs and displays are asynchronous to the design; don't time them.
set_false_path -from [get_ports {reset_rtl_0 run_btn sw[*]}]
set_false_path -to [get_ports {led[*] hex_segA[*] hex_gridA[*] hex_segB[*] hex_gridB[*]}]
# Quasi-static CNN result crossing into the pixel clock (two-flop synchronizer).
set_false_path -to [get_cells -hierarchical -filter {NAME =~ *cdc_meta_reg*}]
